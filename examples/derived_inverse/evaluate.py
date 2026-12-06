"""Derive a scene's inverse field from its forward field alone, chunk by chunk,
and compare it with Newton's method, the stored inverse field, and the round
trip; count the stored chunks each derived chunk needs, as bounded by the
pyramid.

    uv run --with scipy python examples/derived_inverse/evaluate.py SCENE.zarr \
        [--chunks 40] [--seed 0] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import zarr
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from simplex_inverse import candidate_region, chunks_of, coarse_boxes, splat  # noqa: E402

CHUNK = 64


class Field:
    """A warpsz multiscale field, decoded; displacements in s0 index units."""

    def __init__(self, path: Path):
        meta = json.loads((path / "zarr.json").read_text())["attributes"]
        ms = meta["ome"]["multiscales"][0]["datasets"]
        wf = meta.get("warpsz") or meta.get("warpfield", {})
        lv = {d["path"]: d for d in wf.get("levels", [])}
        s0 = ms[0]["coordinateTransformations"][0]["transformations"][0]["scale"][1:]
        self.h = np.asarray(s0, float)
        self.levels = []
        for d in ms:
            a = zarr.open_array(path / d["path"], mode="r")
            t0 = time.perf_counter()
            u = np.moveaxis(a[:], 0, -1) / self.h  # (k, j, i, 3), s0 index units
            info = lv.get(d["path"], {})
            err_mm = info.get("interpolation_error", {}).get("max")
            bound_mm = info.get("error_bound", wf.get("error_bound", 0.0))
            self.levels.append(
                {
                    "path": d["path"],
                    "u": u,
                    "err": None if err_mm is None else (err_mm + bound_mm) / self.h.min(),
                    "decode_s": time.perf_counter() - t0,
                }
            )
        self.u0 = self.levels[0]["u"]
        self.shape = np.array(self.u0.shape[:3])

    def sample(self, X: np.ndarray) -> np.ndarray:
        """Trilinear u at s0 index points X (N, 3), nearest outside."""
        return np.stack(
            [
                ndimage.map_coordinates(self.u0[..., c], X.T, order=1, mode="nearest")
                for c in range(3)
            ],
            1,
        )


def newton(field: Field, t: np.ndarray, X: np.ndarray, iters: int = 30) -> np.ndarray:
    """Solve X + u(X) = t for the trilinear field, from X."""
    eps = 1e-3
    for _ in range(iters):
        r = X + field.sample(X) - t
        J = np.empty((len(X), 3, 3))
        for c in range(3):
            dX = np.zeros(3)
            dX[c] = eps
            J[:, :, c] = (field.sample(X + dX) - field.sample(X - dX)) / (2 * eps)
        J += np.eye(3)
        X = X - np.linalg.solve(J, r[..., None])[..., 0]
        if np.abs(r).max() < 1e-7:
            break
    return X


class StoredInverse:
    """The scene's own inverse direction, mapping the forward field's output
    (its intrinsic system, after displacement) back to the forward field's
    s0 index space."""

    def __init__(self, scene: Path, fwd: Field):
        (t,) = json.loads((scene / "zarr.json").read_text())["attributes"]["ome"]["scene"][
            "coordinateTransformations"
        ]
        f, i = t["forward"]["transformations"], t["inverse"]["transformations"]
        self.f_into, self.f_back = np.asarray(f[0]["affine"]), np.asarray(f[2]["affine"])
        self.i_into, self.i_back = np.asarray(i[0]["affine"]), np.asarray(i[2]["affine"])
        self.inv = Field(scene / i[1]["path"])
        self.fwd = fwd

    @staticmethod
    def _apply(a, p):
        return p @ a[:, :3].T + a[:, 3]

    def __call__(self, t: np.ndarray) -> np.ndarray:
        q = self._apply(self.f_back, t * self.fwd.h)  # scene output system
        p = self._apply(self.i_into, q) / self.inv.h  # inverse field's s0 index
        x = self._apply(self.i_back, (p + self.inv.sample(p)) * self.inv.h)  # scene input
        return self._apply(self.f_into, x) / self.fwd.h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", type=int, default=3000, help="accuracy points per chunk")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    (t,) = json.loads((a.scene / "zarr.json").read_text())["attributes"]["ome"]["scene"][
        "coordinateTransformations"
    ]
    fwd = Field(a.scene / t["forward"]["transformations"][1]["path"])
    stored = StoredInverse(a.scene, fwd)
    U0 = fwd.u0
    unit = float(fwd.h.min())
    print(
        f"forward s0 {tuple(fwd.shape)}, spacing {fwd.h}, levels {[lv['path'] for lv in fwd.levels]}"
    )
    print(
        "level errors (s0 voxels):",
        [None if lv["err"] is None else round(lv["err"], 3) for lv in fwd.levels],
    )

    boxes = {
        L: coarse_boxes(lv["u"], L, fwd.shape, lv["err"])
        for L, lv in enumerate(fwd.levels)
        if L > 0 and lv["err"] is not None
    }
    # boxes with no error allowance: what the bound would be without the metadata
    boxes_noerr = {
        L: coarse_boxes(lv["u"], L, fwd.shape, 0.0) for L, lv in enumerate(fwd.levels) if L > 0
    }
    Lmax = max(boxes)
    (_, _), (dlo, dhi) = boxes[Lmax]
    dom_lo = np.floor(dlo.min(0)).astype(int)
    dom_hi = np.ceil(dhi.max(0)).astype(int)
    grid = (dom_hi - dom_lo) // CHUNK + 1
    print(
        f"derived domain (s0 index) {dom_lo} .. {dom_hi}, {np.prod(grid)} chunks of {CHUNK}^3"
    )

    rng = np.random.default_rng(a.seed)
    all_chunks = np.stack(
        np.meshgrid(*[np.arange(g) for g in grid], indexing="ij"), -1
    ).reshape(-1, 3)
    picks = all_chunks[
        rng.choice(len(all_chunks), min(a.chunks, len(all_chunks)), replace=False)
    ]

    rows = []
    for ci in picks:
        tlo = dom_lo + ci * CHUNK
        thi = tlo + CHUNK - 1
        row = {"chunk": ci.tolist()}
        # stored chunks each level's bound asks for
        for L in sorted(boxes):
            slo, shi = candidate_region(boxes[L], tlo, thi)
            row[f"chunks_L{L}"] = len(chunks_of(slo, shi, CHUNK))
            slo2, shi2 = candidate_region(boxes_noerr[L], tlo, thi)
            row[f"chunks_L{L}_noerr"] = len(chunks_of(slo2, shi2, CHUNK))
        # the s0 region the finest coarse level allows, for the splat
        slo, shi = candidate_region(boxes[min(boxes)], tlo, thi)
        if not len(slo):
            row.update(covered=0, truth_chunks=0)
            rows.append(row)
            continue
        r0 = np.maximum(np.floor(slo.min(0)).astype(int), 0)
        r1 = np.minimum(np.ceil(shi.max(0)).astype(int) + 1, fwd.shape)
        t0 = time.perf_counter()
        w, cov, folds = splat(
            r0, U0[r0[0] : r1[0], r0[1] : r1[1], r0[2] : r1[2]], tlo, (CHUNK,) * 3
        )
        row["splat_s"] = time.perf_counter() - t0
        row["source_box"] = (r1 - r0).tolist()
        row["covered"] = int(cov.sum())
        row["folds"] = folds

        # ground truth: s0 cells whose warped corners reach the chunk, over the whole field
        # (checked inside the candidate box plus a margin to catch misses)
        m0 = np.maximum(r0 - 16, 0)
        m1 = np.minimum(r1 + 16, fwd.shape)
        sub = U0[m0[0] : m1[0], m0[1] : m1[1], m0[2] : m1[2]]
        Xg = np.stack(
            np.meshgrid(*[np.arange(m0[d], m1[d]) for d in range(3)], indexing="ij"), -1
        )
        Yg = Xg + sub
        mn = Yg[:-1, :-1, :-1].copy()
        mx = Yg[:-1, :-1, :-1].copy()
        for c in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
            v = Yg[
                c[0] : Yg.shape[0] - 1 + c[0],
                c[1] : Yg.shape[1] - 1 + c[1],
                c[2] : Yg.shape[2] - 1 + c[2],
            ]
            mn, mx = np.minimum(mn, v), np.maximum(mx, v)
        hit = (mx >= tlo).all(-1) & (mn <= thi).all(-1)
        cells = np.argwhere(hit) + m0
        truth = chunks_of(cells, cells + 1, CHUNK) if len(cells) else set()
        row["truth_chunks"] = len(truth)
        allowed = chunks_of(slo, shi, CHUNK)
        row["missed_chunks"] = len(truth - allowed)

        if row["covered"]:
            pts = np.argwhere(cov)
            if len(pts) > a.points:
                pts = pts[rng.choice(len(pts), a.points, replace=False)]
            tt = (pts + tlo).astype(float)
            Xs = tt + w[pts[:, 0], pts[:, 1], pts[:, 2]]
            rt = np.linalg.norm(Xs + fwd.sample(Xs) - tt, axis=1)
            Xn = newton(fwd, tt, Xs.copy())
            rn = np.linalg.norm(Xn + fwd.sample(Xn) - tt, axis=1)
            dn = np.linalg.norm(Xs - Xn, axis=1)
            Xst = stored(tt)
            ds = np.linalg.norm(Xs - Xst, axis=1)
            dsn = np.linalg.norm(Xn - Xst, axis=1)
            for k, v in (
                ("vs_newton", dn),
                ("roundtrip", rt),
                ("newton_residual", rn),
                ("vs_stored", ds),
                ("newton_vs_stored", dsn),
            ):
                row[k] = {
                    "p50": float(np.median(v)),
                    "p99": float(np.percentile(v, 99)),
                    "max": float(v.max()),
                }
        rows.append(row)
        print(
            json.dumps(
                {
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in row.items()
                    if not isinstance(v, dict)
                }
            ),
            flush=True,
        )

    hit = [r for r in rows if r.get("covered")]

    def agg(key):
        vals = [r[key] for r in hit if key in r]
        return {
            "p50": float(np.median([v["p50"] for v in vals])),
            "p99_max": float(max(v["p99"] for v in vals)),
            "max": float(max(v["max"] for v in vals)),
        }

    summary = {
        "scene": str(a.scene),
        "voxel": unit,
        "chunks_tested": len(rows),
        "chunks_covered": len(hit),
        "level_err_voxels": [lv["err"] for lv in fwd.levels],
        "stored_chunks_per_derived_chunk": {
            k: {
                "median": float(np.median([r[k] for r in hit])),
                "max": int(max(r[k] for r in hit)),
            }
            for k in sorted(hit[0])
            if k.startswith("chunks_L") or k == "truth_chunks"
        },
        "missed_chunks_total": int(sum(r["missed_chunks"] for r in hit)),
        "folds_total": int(sum(r["folds"] for r in hit)),
        "splat_seconds": {
            "median": float(np.median([r["splat_s"] for r in hit])),
            "max": float(max(r["splat_s"] for r in hit)),
        },
        "voxels": {
            k: agg(k)
            for k in (
                "vs_newton",
                "roundtrip",
                "newton_residual",
                "vs_stored",
                "newton_vs_stored",
            )
        },
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
