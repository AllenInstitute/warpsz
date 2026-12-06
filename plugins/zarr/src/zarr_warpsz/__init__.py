"""The `warpsz` codec for zarr v3 (zarr-python 3).

Installing this package registers the codec through the `zarr.codecs` entry
point. The format itself lives in the `warpsz` package, which does not need
zarr; its API is re-exported here for code written against earlier versions.
"""

import importlib

from warpsz import *  # noqa: F403
from warpsz import __all__ as _core_all
from zarr_warpsz.codec import CODEC_NAME, WarpSZCodec, register

__all__ = [*_core_all, "CODEC_NAME", "WarpSZCodec", "register"]


def __getattr__(name):
    # `zarr_warpsz.synth`, `.jacobian`, ...: the core modules.
    try:
        return importlib.import_module(f"warpsz.{name}")
    except ModuleNotFoundError:
        raise AttributeError(name) from None
