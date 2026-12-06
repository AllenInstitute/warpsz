"""Choose between the Rust extension (`warpsz_rs`) and the numpy reference.

Both produce identical code streams and bit-identical decoded values. The Rust
backend is used automatically when the extension is installed
(`pip install warpsz-rs`, or `warpsz[fast]`); set
`WARPSZ_BACKEND=python` to force the reference, or pass `backend=` to
`encode` / `decode`. (`WARPFIELD_BACKEND` and `ZARR_WARPFIELD_BACKEND` are still
read, for older setups.)
"""

from __future__ import annotations

import os

try:  # pragma: no cover - depends on the environment
    import warpsz_rs as rs
except ImportError:  # pragma: no cover
    rs = None

BACKENDS = ("auto", "rust", "python")


def available() -> bool:
    return rs is not None


def resolve(backend: str | None) -> str:
    b = (
        backend
        or os.environ.get("WARPSZ_BACKEND")
        or os.environ.get("WARPFIELD_BACKEND")
        or os.environ.get("ZARR_WARPFIELD_BACKEND", "auto")
    )
    if b not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {b!r}")
    if b == "auto":
        return "rust" if rs is not None else "python"
    if b == "rust" and rs is None:
        raise ImportError("the Rust backend needs the warpsz-rs package")
    return b
