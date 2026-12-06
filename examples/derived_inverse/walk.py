"""Simulate how a viewer that has only the forward field finds the stored chunks
a visible destination chunk needs, by walking the field's pyramid from the
coarsest level down.

    uv run --with scipy python examples/derived_inverse/walk.py FIELD_OR_SCENE.zarr \
        [--dest 64] [--samples 30] [--views 8] [--stop 0 2] [--out walk.json]

The viewer holds the coarsest level whole (read once, when the field is
opened). For a destination chunk it then:

1. keeps the coarsest-level cells whose image box meets the chunk (the cell's
   source extent, plus the range of its corner displacements, grown by the
   level's interpolation_error.max and codec error bounds);
2. at each finer level, fetches only the chunks holding the corners of the
   cells inside the kept cells' source extents, and keeps those whose image box
   meets the chunk;
3. at the level the view draws (s0 for full resolution), the kept cells are the
   ones to invert, with no error allowance.

Counted per destination chunk: chunks fetched at each level, and the chunks a
perfect oracle would need at the final level. A "view" is a square of
destination chunks in one cross section; its count is the union over its
chunks, as a chunk cache would make it.

Axes the field does not displace (a stack of 2-D fields) are passed through:
a destination chunk is one sample thick along them, and cells there are
single samples.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import zarr

# Decoded chunks kept per level (simulation speed only; counts are unaffected).
CACHE_BYTES_PER_LEVEL = 512 * 2**20


def field_path(p: Path) -> Path:
    attrs = json.loads((p / "zarr.json").read_text())["attributes"]
    if "scene" in attrs.get("ome", {}):
        (t,) = attrs["ome"]["scene"]["coordinateTransformations"]
        return p / t["forward"]["transformations"][1]["path"]
    return p


class Level:
    def __init__(self, path: Path, d: dict, s0: tuple, info: dict, eb0: float, h: np.ndarray):
        self.path = d["path"]
        self.arr = zarr.open_array(path / d["path"], mode="r")
        seq = d["coordinateTransformations"][0]
        tr = seq.get("transformations", d["coordinateTransformations"])
        scale = np.asarray(tr[0]["scale"][1:], float)
        trans = np.asarray(tr[1]["translation"][1:], float) if len(tr) > 1 else np.zeros(3)
        self.f = scale / s0[0]
        self.o = (trans - s0[1]) / s0[0]
        self.shape = np.array(self.arr.shape[1:])
        shards = getattr(self.arr, "shards", None)
        self.chunk = np.array(self.arr.chunks[1:])  # inner chunk (what a reader fetches)
        self.shard = None if shards is None else np.array(shards[1:])
        err = info.get("interpolation_error", {}).get("max", 0.0)
        eb = info.get("error_bound", eb0)
        self.err = (err + eb + eb0) / h  # per axis, s0 index units
        # decoded inner chunks, least recently used first, within a byte budget
        self.cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.cache_bytes = 0

    def cached(self, ci: np.ndarray) -> np.ndarray:
        key = tuple(ci)
        blk = self.cache.get(key)
        if blk is not None:
            self.cache.move_to_end(key)
            return blk
        a0 = ci * self.chunk
        a1 = np.minimum(a0 + self.chunk, self.shape)
        blk = self.arr[:, a0[0] : a1[0], a0[1] : a1[1], a0[2] : a1[2]]
        blk = np.moveaxis(np.asarray(blk), 0, -1)
        self.cache[key] = blk
        self.cache_bytes += blk.nbytes
        while self.cache_bytes > CACHE_BYTES_PER_LEVEL and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= old.nbytes
        return blk

    def read_box(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Displacements for samples lo..hi inclusive, (n0, n1, n2, 3), in the
        array's units. Decoded inner chunks are cached (simulation speed only;
        fetch counts come from chunk_ids)."""
        out = np.empty(tuple(hi - lo + 1) + (3,), np.float32)
        c = self.chunk
        for ci in itertools.product(
            *[range(lo[d] // c[d], hi[d] // c[d] + 1) for d in range(3)]
        ):
            ci = np.array(ci)
            blk = self.cached(ci)
            a0 = ci * c
            s0 = np.maximum(lo, a0)
            s1 = np.minimum(hi + 1, a0 + np.array(blk.shape[:3]))
            out[
                s0[0] - lo[0] : s1[0] - lo[0],
                s0[1] - lo[1] : s1[1] - lo[1],
                s0[2] - lo[2] : s1[2] - lo[2],
            ] = blk[
                s0[0] - a0[0] : s1[0] - a0[0],
                s0[1] - a0[1] : s1[1] - a0[1],
                s0[2] - a0[2] : s1[2] - a0[2],
            ]
        return out


class Walker:
    def __init__(self, p: Path, zero_error: bool = False):
        self.root = field_path(p)
        meta = json.loads((self.root / "zarr.json").read_text())["attributes"]
        ms = meta["ome"]["multiscales"][0]["datasets"]
        wf = meta.get("warpsz") or meta.get("warpfield", {})
        info = {d["path"]: d for d in wf.get("levels", [])}
        tr0 = ms[0]["coordinateTransformations"][0]
        tr0 = tr0.get("transformations", ms[0]["coordinateTransformations"])
        s0 = (
            np.asarray(tr0[0]["scale"][1:], float),
            np.asarray(tr0[1]["translation"][1:], float) if len(tr0) > 1 else np.zeros(3),
        )
        self.h = s0[0]
        eb0 = info.get("s0", {}).get("error_bound", wf.get("error_bound", 0.0))
        self.levels = [
            Level(self.root, d, s0, info.get(d["path"], {}), eb0, self.h) for d in ms
        ]
        top = self.levels[-1]
        t0 = time.perf_counter()
        self.U_top = top.read_box(np.zeros(3, int), top.shape - 1) / self.h
        self.open_s = time.perf_counter() - t0
        # passed-through axes: never displaced, never downsampled
        self.disp = np.array(
            [
                not (
                    np.all(self.U_top[..., c] == 0) and all(lv.f[c] == 1 for lv in self.levels)
                )
                for c in range(3)
            ]
        )
        self.levels[0].err = np.zeros(3)
        if zero_error:  # as if the coarse levels were exact (no metadata)
            for lv in self.levels:
                lv.err = np.zeros(3)
        for lv in self.levels:  # no allowance along passed-through axes
            lv.err = np.where(self.disp, lv.err, 0.0)
        self.top_chunks = int(np.prod(np.ceil(top.shape / top.chunk)))

    # -- cells of a level -------------------------------------------------------
    def ncells(self, L: int) -> np.ndarray:
        m = self.levels[L].shape
        return np.where(self.disp, np.maximum(m - 1, 1), m)

    def extent(self, L: int, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """s0 index extent (inclusive) of level-L cells j (K, 3)."""
        lv = self.levels[L]
        fine = self.levels[0].shape
        m = lv.shape
        lo = lv.o + lv.f * j
        hi = np.where(self.disp, lv.o + lv.f * np.minimum(j + 1, m - 1), lo)
        lo = np.where(self.disp & (j == 0), 0, lo)
        hi = np.where(self.disp & (j + 1 >= m - 1), fine - 1, hi)
        return lo, hi

    def corners(self) -> np.ndarray:
        offs = [[0, 1] if d else [0] for d in self.disp]
        return np.array(list(itertools.product(*offs)))

    def image_boxes(self, L: int, j: np.ndarray, U: np.ndarray, Ulo: np.ndarray, err):
        """Image boxes of cells j, from displacements U holding samples from Ulo."""
        lo, hi = self.extent(L, j)
        m = self.levels[L].shape
        c = np.minimum(j[:, None, :] + self.corners()[None], m - 1) - Ulo
        u = U[c[..., 0], c[..., 1], c[..., 2]]
        return lo + u.min(1) - err, hi + u.max(1) + err

    def cells_under(self, L: int, plo: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Level-L cells whose s0 extent meets any of the boxes [plo, phi]."""
        lv = self.levels[L]
        n = self.ncells(L)
        out = []
        for a, b in zip(plo, phi, strict=True):
            j0 = np.where(self.disp, np.ceil((a - lv.o) / lv.f - 1), np.ceil(a - lv.o))
            j1 = np.floor((b - lv.o) / lv.f)
            j0 = np.clip(j0, 0, n - 1).astype(int)
            j1 = np.clip(j1, 0, n - 1).astype(int)
            # edge cells reach the border
            j1 = np.where(self.disp & (b >= lv.o + lv.f * (n - 1)), n - 1, j1)
            j0 = np.where(self.disp & (a <= lv.o + lv.f), 0, j0)
            g = np.meshgrid(*[np.arange(j0[d], j1[d] + 1) for d in range(3)], indexing="ij")
            out.append(np.stack(g, -1).reshape(-1, 3))
        if not out:
            return np.zeros((0, 3), int)
        return np.unique(np.concatenate(out), axis=0)

    def chunk_ids(self, L: int, j: np.ndarray) -> set:
        lv = self.levels[L]
        s = np.minimum(j[:, None, :] + self.corners()[None], lv.shape - 1).reshape(-1, 3)
        return set(map(tuple, np.unique(s // lv.chunk, axis=0)))

    # -- the walk ---------------------------------------------------------------
    def walk(self, tlo: np.ndarray, thi: np.ndarray, stop: int = 0):
        N = len(self.levels) - 1
        fetched: dict[int, set] = {}
        if stop == N:
            j = np.stack(
                np.meshgrid(*[np.arange(n) for n in self.ncells(N)], indexing="ij"), -1
            )
            j = j.reshape(-1, 3)
            blo, bhi = self.image_boxes(N, j, self.U_top, np.zeros(3, int), 0.0)
            keep = (bhi >= tlo).all(1) & (blo <= thi).all(1)
            return fetched, self.chunk_ids(N, j[keep]), int(keep.sum())
        j = np.stack(np.meshgrid(*[np.arange(n) for n in self.ncells(N)], indexing="ij"), -1)
        j = j.reshape(-1, 3)
        blo, bhi = self.image_boxes(N, j, self.U_top, np.zeros(3, int), self.levels[N].err)
        keep = (bhi >= tlo).all(1) & (blo <= thi).all(1)
        j = j[keep]
        for L in range(N - 1, stop - 1, -1):
            if not len(j):
                return fetched, set(), 0
            plo, phi = self.extent(L + 1, j)
            j = self.cells_under(L, plo, phi)
            fetched[L] = self.chunk_ids(L, j)
            if not len(j):
                return fetched, set(), 0
            lv = self.levels[L]
            slo = j.min(0)
            shi = np.minimum(j.max(0) + self.corners().max(0), lv.shape - 1)
            U = lv.read_box(slo, shi) / self.h
            err = 0.0 if L == stop else lv.err
            blo, bhi = self.image_boxes(L, j, U, slo, err)
            keep = (bhi >= tlo).all(1) & (blo <= thi).all(1)
            j = j[keep]
        self.last_cells = j
        return fetched, self.chunk_ids(stop, j), len(j)

    def brute(self, tlo, thi, stop: int, around: np.ndarray, margin: int = 48) -> set:
        """Oracle check near the walk's answer: cells of level `stop` within a
        margin whose image meets the chunk."""
        lv = self.levels[stop]
        if not len(around):
            return set()
        n = self.ncells(stop)
        a = np.maximum(around.min(0) - np.where(self.disp, margin, 0), 0)
        b = np.minimum(around.max(0) + np.where(self.disp, margin, 0), n - 1)
        g = np.stack(
            np.meshgrid(*[np.arange(a[d], b[d] + 1) for d in range(3)], indexing="ij"), -1
        )
        j = g.reshape(-1, 3)
        shi = np.minimum(b + self.corners().max(0), lv.shape - 1)
        U = lv.read_box(a, shi) / self.h
        blo, bhi = self.image_boxes(stop, j, U, a, 0.0)
        keep = (bhi >= tlo).all(1) & (blo <= thi).all(1)
        self.last_oracle_cells = j[keep]
        return self.chunk_ids(stop, j[keep])


def point_difference(w: Walker, tlo, edge, cells, oracle_cells) -> dict:
    """Invert the destination chunk from the walk's cells and from the oracle's,
    and count the points that differ (s0 voxels)."""
    from simplex_inverse import splat

    lv = w.levels[0]

    def invert(c):
        lo = c.min(0)
        hi = np.minimum(c.max(0) + w.corners().max(0), lv.shape - 1)
        U = lv.read_box(lo, hi) / w.h
        return splat(lo, U, tlo, tuple(int(e) for e in edge))

    wa, ca, _ = invert(cells)
    wb, cb, _ = invert(oracle_cells)
    lost = int((cb & ~ca).sum())
    both = ca & cb
    diff = np.abs(wa[both] - wb[both]).max(-1) if both.any() else np.zeros(0)
    return {
        "points": int(cb.sum()),
        "points_lost": lost,
        "points_changed": int((diff > 1e-3).sum()),
        "max_change": float(diff.max()) if len(diff) else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument(
        "--dest", type=int, default=64, help="destination chunk edge (displaced axes)"
    )
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--view-edge", type=int, default=4, help="view = edge x edge chunks")
    ap.add_argument("--stop", type=int, nargs="+", default=[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--zero-error", action="store_true", help="ignore interpolation_error metadata"
    )
    ap.add_argument(
        "--points", action="store_true", help="compare inverted points where chunks were missed"
    )
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    w = Walker(a.store, zero_error=a.zero_error)
    N = len(w.levels) - 1
    print(
        f"{w.root}: s0 {tuple(w.levels[0].shape)}, levels {N + 1}, displaced axes {w.disp.tolist()}, "
        f"inner chunks {[lv.chunk.tolist() for lv in w.levels]}"
    )
    print(
        "level error allowance (s0 voxels, per axis):",
        [lv.err.round(2).tolist() for lv in w.levels],
    )
    print(f"open: coarsest level {w.levels[-1].path} = {w.top_chunks} chunks, {w.open_s:.1f} s")

    rng = np.random.default_rng(a.seed)
    # destination chunks that something maps into: centred on images of random top cells
    jt = np.stack(np.meshgrid(*[np.arange(n) for n in w.ncells(N)], indexing="ij"), -1).reshape(
        -1, 3
    )
    blo, bhi = w.image_boxes(N, jt, w.U_top, np.zeros(3, int), 0.0)
    centres = (blo + bhi) / 2
    report = {"store": str(w.root), "levels": N + 1, "displaced": w.disp.tolist(), "runs": []}
    for stop in a.stop:
        f = w.levels[stop].f
        edge = np.where(w.disp, a.dest * f, 1).astype(int)  # destination chunk, s0 index units
        rows = []
        picks = centres[rng.choice(len(centres), a.samples, replace=False)]
        for c in picks:
            tlo = np.floor(c / edge).astype(int) * edge
            thi = tlo + edge - 1
            t0 = time.perf_counter()
            fetched, needed, ncells = w.walk(tlo, thi, stop)
            dt = time.perf_counter() - t0
            if not ncells:
                continue
            row = {
                "fetched": {f"s{L}": len(s) for L, s in sorted(fetched.items(), reverse=True)},
                "fetched_total": sum(len(s) for s in fetched.values()),
                "needed_final": len(needed),
                "walk_s": dt,
            }
            # oracle near the answer (finite margin: catches misses at the edges of the answer)
            if needed:
                ids = np.array(sorted(needed))
                ch = w.levels[stop].chunk
                around = np.stack([ids.min(0) * ch, (ids.max(0) + 1) * ch - 1])
                around = np.minimum(around, w.ncells(stop) - 1)
                oracle = w.brute(tlo, thi, stop, around)
                row["missed"] = len(oracle - needed)
                if a.points and stop == 0 and row["missed"]:
                    row.update(
                        point_difference(w, tlo, edge, w.last_cells, w.last_oracle_cells)
                    )
            rows.append(row)
            print(json.dumps(row), flush=True)
        # views: squares of adjacent destination chunks in one cross section
        disp_axes = [d for d in range(3) if w.disp[d]]
        plane = disp_axes[-2:] if len(disp_axes) >= 2 else disp_axes
        views = []
        for c in centres[rng.choice(len(centres), a.views, replace=False)]:
            base = np.floor(c / edge).astype(int) * edge
            union: dict[int, set] = {}
            single_sum = 0
            for di in range(a.view_edge):
                for dj in range(a.view_edge):
                    tlo = base.copy()
                    tlo[plane[0]] += (di - a.view_edge // 2) * edge[plane[0]]
                    tlo[plane[1]] += (dj - a.view_edge // 2) * edge[plane[1]]
                    fetched, needed, _ = w.walk(tlo, tlo + edge - 1, stop)
                    for L, s in fetched.items():
                        union.setdefault(L, set()).update(s)
                        single_sum += len(s)
            views.append(
                {
                    "chunks": a.view_edge**2,
                    "fetched_union": {
                        f"s{L}": len(s) for L, s in sorted(union.items(), reverse=True)
                    },
                    "fetched_union_total": sum(len(s) for s in union.values()),
                    "fetched_without_cache": single_sum,
                }
            )
            print("view", json.dumps(views[-1]), flush=True)

        def stat(key, rows=rows):
            v = [r[key] for r in rows]
            return {"median": float(np.median(v)), "max": float(np.max(v))}

        lvl = sorted({k for r in rows for k in r["fetched"]}, key=lambda s: -int(s[1:]))
        run = {
            "stop_level": stop,
            "dest_chunk_s0": edge.tolist(),
            "n": len(rows),
            "round_trips": N - stop,
            "fetched_per_level": {
                k: {
                    "median": float(np.median([r["fetched"].get(k, 0) for r in rows])),
                    "max": int(max(r["fetched"].get(k, 0) for r in rows)),
                }
                for k in lvl
            },
            "fetched_total": stat("fetched_total"),
            "needed_final": stat("needed_final"),
            "missed": int(sum(r.get("missed", 0) for r in rows)),
            "chunks_with_misses": int(sum(1 for r in rows if r.get("missed", 0))),
            "points": int(sum(r.get("points", 0) for r in rows)),
            "points_lost": int(sum(r.get("points_lost", 0) for r in rows)),
            "points_changed": int(sum(r.get("points_changed", 0) for r in rows)),
            "max_change": float(max([r.get("max_change", 0.0) for r in rows] or [0.0])),
            "walk_s": stat("walk_s"),
            "views": {
                "chunks_per_view": a.view_edge**2,
                "fetched_union_total": {
                    "median": float(np.median([v["fetched_union_total"] for v in views])),
                    "max": int(max(v["fetched_union_total"] for v in views)),
                },
                "fetched_without_cache": float(
                    np.median([v["fetched_without_cache"] for v in views])
                ),
            },
        }
        report["runs"].append(run)
        print(json.dumps(run, indent=1), flush=True)
    report["open"] = {"coarsest_level": w.levels[-1].path, "chunks": w.top_chunks}
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
