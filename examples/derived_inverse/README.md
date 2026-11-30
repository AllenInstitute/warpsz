# Deriving the inverse field from the forward field

This prototype tests whether a viewer can work from **one** displacement field
by deriving the other direction itself.

The question comes from storing a forward field and its inverse side by side:
one can be updated and the other forgotten. If the inverse can be derived when
it is needed, a scene only has to store one field.

The derivation has to be fast, local to a chunk, and it must not need metadata
outside OME-Zarr RFC-5.

## Method

- **Inverting the field** (`simplex_inverse.splat`):
  - Each cell of the stored field is split into five tetrahedra. The two
    possible splits alternate in a checkerboard, so neighbouring cells share
    the same face diagonals.
  - On each tetrahedron the map `X -> X + u(X)` is affine, so it can be
    inverted exactly. Barycentric coordinates of a target point inside the
    warped tetrahedron weight the tetrahedron's source vertices.
  - This follows Ashburner, Andersson & Friston (NeuroImage 1999; Human Brain
    Mapping 2000, appendix). Yael Balbastre suggested it. This code was written
    from the published method.
  - When a target point is reached more than once (a fold), the solution with
    the smallest displacement is kept. Target points that no cell reaches are
    left empty; they are not filled by smoothing.
- **Which stored chunks a derived chunk needs** (`coarse_boxes`,
  `candidate_region`), using only the field's own multiscale pyramid:
  - On a coarse level, the interpolated map over one cell stays inside a box:
    the cell's source extent plus the box of its corner displacements.
  - That box is grown by the level's `interpolation_error.max` and
    `error_bound` from `attributes.warpfield`.
  - Edge cells are extended to the field's border, because the field clamps
    (nearest) beyond its last samples.
  - No `bounds/` array is read.

## Running

```sh
uv run --with scipy python examples/derived_inverse/evaluate.py SCENE.zarr \
    --chunks 40 --out report.json
```

It derives 40 random 64³ chunks of the inverse from the scene's forward field
alone. For each chunk it reports:

- how many stored 64³ chunks each pyramid level asks for, compared with the
  ground truth;
- splat time;
- accuracy against Newton's method on the trilinear field, against the stored
  inverse, and on the round trip.

## Results (40 chunks per scene, numpy)

Distances are in voxels of the stored field.

| | exaSPIM 794495 → CCF v1.5 (25 µm) | SmartSPIM 894847 ↔ STPT (25 µm) |
|---|---|---|
| Derived chunks with any coverage | 32 | 35 |
| Stored chunks needed, ground truth (median / max) | 4.5 / 8 | 8 / 10 |
| … bounded with level s1 | 6 / 8 | 8 / 12 |
| … bounded with the coarsest level only | 8.5 / 14 (s3) | 18 / 27 (s4) |
| Chunks the bound missed | 0 | 0 |
| Derived vs Newton: median / worst max | 0.003 / 0.82 | 0.00007 / 0.05 |
| Round trip `X + u(X) - t`: median / worst max | 0.003 / 0.28 | 0.00007 / 0.07 |
| Derived vs stored inverse: median / worst max | 0.33 / 1.45 | 0.03 / 12.0 |
| Newton vs stored inverse: median / worst max | 0.33 / 1.45 | 0.03 / 12.0 |
| Fold points | 7 | 0 |
| Splat time per 64³ chunk (numpy): median / max | 0.69 s / 1.39 s | 0.86 s / 1.40 s |

- **The derived inverse and Newton agree** wherever the field is smooth.
  - The median difference is a few thousandths of a voxel.
  - The larger maxima on exaSPIM (up to 0.8 voxels) sit beside folds. There
    the piecewise-linear and trilinear maps can resolve to different
    solutions.
- **The stored inverse is the outlier, not the derived one.** Newton and the
  derived field agree with each other, and both differ from the stored inverse
  by the same amount.
  - **exaSPIM:** the stored inverse was composed independently from the two
    registrations' inverse fields, so the stored pair is not mutually
    consistent. The median difference is 8 µm.
  - **SmartSPIM:** every chunk with a large difference maps beyond the stored
    inverse field's grid. There the stored inverse is only clamped, while the
    derived field is still exact.
- **The pyramid bound is tight and never missed a chunk.** Walking the pyramid
  down to s1 asks for the ground-truth set or close to it. Even the coarsest
  level alone costs at most about 3× the ground truth.
- **Speed.** These timings are vectorised numpy, which enumerates every
  candidate lattice point. A compiled loop (TypeScript or WebAssembly) visits
  each of the about 1.3 M tetrahedra once per chunk. That should bring a chunk
  to tens of milliseconds, but this is an estimate, not a measurement.

## The walk: what a viewer fetches, starting from the destination view

`walk.py` simulates a viewer that has only the forward field:

- **When the field is opened**, it holds the coarsest level.
- **When a destination chunk is visible**, it walks the pyramid down. At each
  level it fetches only the chunks holding cells that can still reach the
  destination chunk, and narrows the set with that level's image boxes.
- **Fetch counts** are the stored inner chunks the walk touches.
- **A view** is a square of neighbouring destination chunks in one cross
  section. Its count is the union of its chunks' fetches, as a chunk cache would
  make it.

```sh
uv run --with scipy python examples/derived_inverse/walk.py SCENE_OR_FIELD.zarr \
    --stop 0 2 --samples 30 --views 4 --view-edge 4 --out walk.json
```

Results: 30 destination chunks and 4 views per field and level, with medians
and the maximum in brackets. "Needed" is what the inversion strictly uses at the
final level.

| Field (inner chunk) | Draw at | Destination chunk | Round trips | Fetched | Needed | View (cached / uncached) |
|---|---|---|---|---|---|---|
| exaSPIM 794495 → CCF (64³) | s0 | 64³ | 3 | 24.5 (37) | 10 (20) | 119 / 493 for 16 chunks |
| | s2 | 64³ at s2 | 1 | 4 (8) | 4 (8) | 10 / 24 |
| SmartSPIM 894847 (64³) | s0 | 64³ | 4 | 23 (40) | 9.5 (18) | 80 / 334 for 16 chunks |
| | s2 | 64³ at s2 | 2 | 14 (22) | 12 (16) | 22 / 133 |
| FAFB v14 → v14.1, 2048², 2-D sections (1×256²) | s0 | 1×64² | 3 | 3 (7) | 1 (2) | 10 / 155 for 64 chunks |
| | s2 | 1×64² at s2 | 1 | 1 (3) | 1 (3) | 4 / 52 |
| FAFB, 6144² "wide", error bound 8 nm (1×256²) | s0 | 1×64² | 4 | 6 (11) | 1 (4) | 15.5 / 361 for 64 chunks |
| | s2 | 1×64² at s2 | 2 | 3 (4) | 1 (2) | 8 / 153 |

- **No needed chunk was ever missed.** All 240 walks were checked against an
  exact search around the answer.
- **Overhead.**
  - The walk fetches about 2.5× what the inversion needs.
  - A cache shared by neighbouring chunks cuts a view's fetches by 4× (3-D
    fields) to 15–30× (FAFB).
  - At full resolution, the coarse levels add only a few chunks.
- **Rough fields stay cheap when chunks are large compared with the coarse
  error.**
  - The wide FAFB field's coarse levels allow up to 41 s0 pixels of error.
  - Its 256² chunks absorb that, so it costs 6 fetches per destination chunk.
- **Latency.** Each level below the coarsest is one more sequential round trip
  for the first chunk of a region. After that, the coarse chunks are cached.
- **The coarsest level.** For a 2-D stack it is one chunk per section (100 or
  400 here). A viewer should load only the visible sections' coarse chunks, not
  the whole level as this simulation does.
- **Metadata.**
  - The bound uses `attributes.warpfield.levels[].interpolation_error.max`,
    which is not part of RFC-5.
  - Without it, the walk can only grow boxes by a guessed margin.
  - In these fields a zero margin gave the same counts (`evaluate.py`, the
    `_noerr` columns), but misses were not checked for that case.
