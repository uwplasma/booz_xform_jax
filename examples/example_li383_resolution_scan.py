#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
example_li383_resolution_scan.py
================================

Resolution scan in (mboz, nboz) for the LI383 configuration.

This script:
  * reads a VMEC wout file,
  * runs the Boozer transform several times with increasing (mboz, nboz),
  * plots the |B| Fourier spectrum using symplot at each resolution.

The goal is to provide intuition for:
  * how many Boozer modes are needed for convergence,
  * how the various symmetry groups (m=0, n=0, helical, etc.)
    are represented in the Boozer spectrum.

Usage
-----

From the repository top-level:

    python examples/example_li383_resolution_scan.py

Edit MBOZ_LIST and NBOZ_LIST below to change the scan.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from booz_xform_jax.core import Booz_xform
from booz_xform_jax import plots


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
S = 0.5
MBOZ_LIST = (8, 12)
NBOZ_LIST = (8, 12)
SHOW = True

if not WOUT.is_file():
    raise FileNotFoundError(f"Could not find wout file: {WOUT}")

if len(MBOZ_LIST) != len(NBOZ_LIST):
    raise ValueError("MBOZ_LIST and NBOZ_LIST must have the same length.")

print(f"[example_li383_resolution_scan] Using wout file: {WOUT}", flush=True)
print(f"[example_li383_resolution_scan] MBOZ_LIST = {MBOZ_LIST}", flush=True)
print(f"[example_li383_resolution_scan] NBOZ_LIST = {NBOZ_LIST}", flush=True)

# We will reuse the *same* VMEC data for each resolution, so we read
# the wout file just once and reconfigure (mboz, nboz) in-place.
bx = Booz_xform()
bx.read_wout(str(WOUT), flux=False)
bx.register_surfaces(S)

fig, axes = plt.subplots(
    1, len(MBOZ_LIST), figsize=(5 * len(MBOZ_LIST), 4), squeeze=False
)
axes = axes[0]

for i, (mboz, nboz) in enumerate(zip(MBOZ_LIST, NBOZ_LIST, strict=False)):
    print(f"Running the NumPy transform on CPU with mboz={mboz}, nboz={nboz}", flush=True)
    bx.mboz = mboz
    bx.nboz = nboz
    bx.mnboz = None  # force recomputation of mode lists/grids
    bx.xm_b = None
    bx.xn_b = None
    bx._prepared = False

    bx.verbose = 0
    bx.run()
    print(f"Transform complete for mboz={mboz}, nboz={nboz}", flush=True)

    ax = axes[i]
    plots.symplot(
        bx,
        max_m=mboz,
        max_n=nboz,
        sqrts=True,
        log=True,
        B0=True,
        helical_detail=False,
        legend_args={"fontsize": "x-small"},
        ax=ax,
        show=False,
    )
    ax.set_title(f"mboz={mboz}, nboz={nboz}")

fig.tight_layout()
fig.suptitle("|B| Fourier spectrum vs resolution", y=1.02)
fig.tight_layout()

if SHOW:
    plt.show()
