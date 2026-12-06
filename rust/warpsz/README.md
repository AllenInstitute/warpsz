# warpsz

Error-bounded, seam-free lossy compression of **registration displacement
fields**: the Rust implementation of the zarr v3 `warpsz` codec, from the SZ
family of interpolation-predictor compressors.

Per chunk, without reading any neighbouring chunk, it guarantees:

- **Absolute error bound.** Every sample is within `error_bound`, including
  samples on tears, folds and misaligned sections.
- **No chunk seams.** Chunk-face samples are coded at `face_error_bound`
  (default `error_bound / 4`), so the error jump across a chunk boundary is at
  most 2 × the face bound.
- **Jacobian guarantee** (optional). No cell inside a chunk newly falls below
  `min_det` or changes the sign of det J.

Output is bit-identical to the Python reference implementation (`warpsz` on
PyPI): the same quantization codes, the same class lists and the same decoded
values.

```rust
use warpsz::{Config, EncodeOptions, JacobianConfig, Role, decode, encode};

let shape = [64, 64, 64, 3]; // one chunk, C order
let mut cfg = Config::new(
    vec![Role::Spatial, Role::Spatial, Role::Spatial, Role::Component],
    0.25,
);
cfg.jacobian = Some(JacobianConfig {
    grid_spacing: vec![16.0; 3],
    min_det: 0.1,
    tight_error_bounds: vec![],
});
// or from the zarr codec metadata:
// let cfg = Config::from_json(r#"{"axis_roles": [...], "error_bound": 0.25}"#)?;
let enc = encode(&field, &shape, &cfg, &EncodeOptions::default())?; // f32 or f64
let out: Vec<f32> = decode(&enc.bytes, &shape, &cfg)?;
```

## Features

- `zstd-native` (default): libzstd through the `zstd` crate.
- `zstd-pure`: pure-Rust `ruzstd`, for targets without a C toolchain such as
  wasm32. Chunks come out a little larger, and it decodes any frame.
- `json` (default): `Config::from_json`, which reads the codec's zarr metadata.

## More

The [repository](https://github.com/AllenInstitute/warpsz) has the Python
package and zarr plugin, the WebAssembly/TypeScript package
(`@alleninstitute/warpsz` on npm), Java bindings, the format description and
benchmarks.

License: Apache-2.0
