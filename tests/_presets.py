"""Synthetic presets generated once per test process.

Generating a small preset takes 0.1-0.4 s, and many parametrized tests use the same ones.
The cached arrays are read-only so that a test can't change them for later tests.
"""

import functools

from warpsz import synth


@functools.cache
def small(name: str):
    p = synth.preset(name, "small")
    u, lab = p.full()
    u.setflags(write=False)
    lab.setflags(write=False)
    return p, u, lab
