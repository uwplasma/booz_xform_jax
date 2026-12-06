#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
example_li383_wireframe.py
==========================

3D wireframe example for the LI383 configuration.

This script:
  * reads a VMEC wout file,
  * computes Boozer harmonics on a chosen surface,
  * uses wireplot to display curves of constant Boozer angles on that
    flux surface, optionally overlaying VMEC-angle curves.

The resulting figure is similar to the classic Boozer-coordinate
wireframe plots in the original booz_xform package.

Usage
-----

From the repository top-level:

    python -m examples.example_li383_wireframe

or

    python examples/example_li383_wireframe.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from booz_xform_jax.core import Booz_xform
from booz_xform_jax import plots


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
S = 0.8
NTHETA = 20
NPHI = 40
REFINE = 3
OVERLAY_VMEC = True
SHOW = True

if not WOUT.is_file():
    raise FileNotFoundError(f"Could not find wout file: {WOUT}")

print(f"[example_li383_wireframe] Using wout file: {WOUT}", flush=True)

# Compute Boozer harmonics on the requested surface.
bx = Booz_xform()
bx.read_wout(str(WOUT), flux=False)
bx.register_surfaces(S)
bx.verbose = 0
print("Running the NumPy Boozer transform on CPU", flush=True)
bx.run()
print("Transform complete", flush=True)

# The registered surface will be the last one in s_b / compute_surfs,
# so js = ns_b - 1 selects it.
js = bx.ns_b - 1
print(
    f"[example_li383_wireframe] Plotting surface js={js} with s={float(bx.s_b[js]):.4f}",
    flush=True,
)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
plots.wireplot(
    bx,
    js=js,
    ntheta=NTHETA,
    nphi=NPHI,
    refine=REFINE,
    surf=True,
    orig=OVERLAY_VMEC,
    ax=ax,
    show=False,   # we will handle plt.show() ourselves
)

fig.tight_layout()
if SHOW:
    plt.show()
