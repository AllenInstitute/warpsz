"""The inverse of a displacement field, derived chunk by chunk without
iteration, and the stored-field chunks each derived chunk needs, found from the
field's own multiscale pyramid.

Everything here works in the index space of the stored field's finest level
(s0). A sample X (integer index) maps to Y = X + u(X), where u is the stored
displacement divided by the grid spacing. The derived field lives on the same
integer lattice, placed over the Y side: at an integer target t it holds
w(t) = X - t, where X + u(X) = t.

Method (Ashburner, Andersson & Friston, NeuroImage 1999; Human Brain Mapping
2000, appendix; suggested by Yael Balbastre): each grid cell is split into five
tetrahedra, alternating between two splits on a checkerboard so that the faces
of neighbouring cells match. On a tetrahedron the map X -> Y is affine, so it is
inverted exactly: every target point inside a warped tetrahedron gets its
barycentric coordinates there, and these weight the tetrahedron's source
vertices. This is a splat over the stored field's cells, not a point query.

Candidate cells come from the pyramid. A coarse level L holds block averages,
sample i at fine index 2^L i + (2^L - 1) / 2. Over a coarse cell the
interpolated map X + u_L(X) stays within the box of the cell's X extent plus the
box of its corner displacements, and the stored metadata gives
|u0 - u_L| <= interpolation_error.max at every s0 sample. Edge cells are
extended to the field's border, which covers the clamping ("nearest") the
interpolation uses there. So a coarse cell whose grown box misses a derived
chunk cannot hold any s0 sample that lands in it.
"""

from __future__ import annotations

import numpy as np

# Corner offsets (a, b, c) of a cell's 8 corners, by index a*4 + b*2 + c.
CORNERS = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])


def _tets(tips: list[str], centre: list[str]) -> np.ndarray:
    def ix(s: str) -> int:
        return int(s, 2)

    out = []
    for tip in tips:
        t = ix(tip)
        out.append([t, t ^ 4, t ^ 2, t ^ 1])  # the tip and its three neighbours
    out.append([ix(s) for s in centre])
    return np.array(out)


# Two splits of the cube into 5 tetrahedra; used on cells of even and odd
# (i + j + k), so that the diagonals on shared faces agree.
TETS = (
    _tets(["000", "011", "101", "110"], ["111", "001", "010", "100"]),
    _tets(["111", "100", "010", "001"], ["000", "011", "101", "110"]),
)


def splat(
    X0: np.ndarray, U: np.ndarray, target_lo: np.ndarray, target_shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Invert the field over a block of cells into a block of target points.

    X0: index (3,) of the block's first sample. U: (n0, n1, n2, 3) displacements
    in index units at the block's samples (cells are between them).
    target_lo, target_shape: the target block (integer points).

    Returns (w, covered, folds): w (target_shape + (3,)) = X - t at covered
    points, NaN elsewhere; folds = target points reached by more than one
    distinct solution (the one with the smallest |w| is kept).
    """
    n = np.array(U.shape[:3])
    cells = n - 1
    w = np.full(tuple(target_shape) + (3,), np.nan, np.float32)
    if (cells <= 0).any():
        return w, ~np.isnan(w[..., 0]), 0
    idx = np.stack(np.meshgrid(*[np.arange(c) for c in cells], indexing="ij"), -1).reshape(
        -1, 3
    )
    parity = (idx + X0).sum(1) % 2
    # corners' source (X) and warped (Y) positions, (cells, 8, 3)
    cX = X0 + idx[:, None, :] + CORNERS[None]
    ci = idx[:, None, :] + CORNERS[None]
    cY = cX + U[ci[..., 0], ci[..., 1], ci[..., 2]]
    tl = np.asarray(target_lo)
    th = tl + np.asarray(target_shape) - 1
    # cells whose warped corners can reach the target block
    keep = (cY.max(1) >= tl).all(1) & (cY.min(1) <= th).all(1)
    cX, cY, parity = cX[keep], cY[keep], parity[keep]
    if not len(cX):
        return w, ~np.isnan(w[..., 0]), 0
    tets = np.stack([TETS[0], TETS[1]])[parity]  # (cells, 5, 4)
    rows = np.arange(len(cX))[:, None, None]
    tX = cX[rows, tets].reshape(-1, 4, 3)
    tY = cY[rows, tets].reshape(-1, 4, 3)

    E = np.transpose(tY[:, 1:] - tY[:, :1], (0, 2, 1))  # columns Y1-Y0, Y2-Y0, Y3-Y0
    det = np.linalg.det(E)
    ok = np.abs(det) > 1e-12
    tX, tY, E = tX[ok], tY[ok], E[ok]
    Einv = np.linalg.inv(E)
    lo = np.maximum(np.ceil(tY.min(1) - 1e-9).astype(np.int64), tl)
    hi = np.minimum(np.floor(tY.max(1) + 1e-9).astype(np.int64), th)
    ext = np.maximum(hi - lo + 1, 0)
    count = ext.prod(1)
    tet = np.repeat(np.arange(len(tX)), count)
    if not len(tet):
        return w, ~np.isnan(w[..., 0]), 0
    # the k-th lattice point of each tetrahedron's box
    k = np.arange(len(tet)) - np.repeat(np.cumsum(count) - count, count)
    e = ext[tet]
    off = np.stack([k // (e[:, 1] * e[:, 2]), (k // e[:, 2]) % e[:, 1], k % e[:, 2]], 1)
    t = lo[tet] + off
    b123 = np.einsum("nij,nj->ni", Einv[tet], t - tY[tet, 0])
    b = np.concatenate([1 - b123.sum(1, keepdims=True), b123], 1)
    inside = (b >= -1e-9).all(1)
    tet, t, b = tet[inside], t[inside], b[inside]
    X = np.einsum("ni,nij->nj", b, tX[tet])
    d = X - t
    # one solution per target point: the smallest displacement
    flat = np.ravel_multi_index((t - tl).T, target_shape)
    order = np.lexsort(((d * d).sum(1), flat))
    flat, d = flat[order], d[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    # folds: a later solution at the same point that differs from the kept one
    keep_d = d[np.maximum.accumulate(np.where(first, np.arange(len(flat)), 0))]
    folds = len(np.unique(flat[(~first) & (np.abs(d - keep_d).max(1) > 1e-4)]))
    wf = w.reshape(-1, 3)
    wf[flat[first]] = d[first]
    return w, ~np.isnan(w[..., 0]), folds


def coarse_boxes(
    Ul: np.ndarray, level: int, fine_shape, err: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each cell of coarse level `level` (displacements Ul, index units of
    s0, shape (m0, m1, m2, 3)): the s0 sample box it stands for, and the box
    its s0 samples can map into (grown by `err`, in s0 index units).

    Returns ((src_lo, src_hi), (dst_lo, dst_hi)), each (cells, 3), inclusive.
    """
    f = 2**level
    c = (f - 1) / 2
    m = np.array(Ul.shape[:3])
    fine = np.array(fine_shape)
    cells = np.maximum(m - 1, 1)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in cells], indexing="ij"), -1).reshape(
        -1, 3
    )
    # cell's fine-index extent; edge cells reach the border
    lo = idx * f + c
    hi = np.minimum(idx + 1, m - 1) * f + c
    lo = np.where(idx == 0, 0, lo)
    hi = np.where(idx + 1 >= m - 1, fine - 1, hi)
    ci = np.minimum(idx[:, None, :] + CORNERS[None], m - 1)
    u = Ul[ci[..., 0], ci[..., 1], ci[..., 2]]  # (cells, 8, 3)
    dlo = lo + u.min(1) - err
    dhi = hi + u.max(1) + err
    return (lo, hi), (dlo, dhi)


def candidate_region(boxes, target_lo, target_hi) -> list[tuple[np.ndarray, np.ndarray]]:
    """The s0 boxes of the coarse cells whose image box meets [target_lo, target_hi]."""
    (slo, shi), (dlo, dhi) = boxes
    hit = (dhi >= target_lo).all(1) & (dlo <= target_hi).all(1)
    return slo[hit], shi[hit]


def chunks_of(slo: np.ndarray, shi: np.ndarray, chunk: int) -> set[tuple[int, int, int]]:
    """The s0 chunks that s0 boxes (inclusive, fractional) touch."""
    out: set[tuple[int, int, int]] = set()
    a = np.floor(slo).astype(int) // chunk
    b = np.ceil(shi).astype(int) // chunk
    for lo, hi in zip(a, b, strict=True):
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    out.add((i, j, k))
    return out
