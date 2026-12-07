#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
example_li383_basic.py
======================

Basic end-to-end example using booz_xform_jax:

  * read a VMEC wout file for the LI383 configuration,
  * compute Boozer harmonics on a single flux surface,
  * generate:
       - a |B|(theta_B, phi_B) surfplot,
       - a modeplot of the largest Boozer Fourier modes.

This script is intentionally pedagogical and small. It is a good place
to start if you are new to the JAX version of booz_xform.

Usage
-----

From the repository top-level:

    python -m examples.example_li383_basic

or

    python examples/example_li383_basic.py
"""

from __future__ import annotations

from pathlib import Path

from booz_xform_jax.core import Booz_xform
from booz_xform_jax import plots


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
S = 0.5
MBOZ = None  # Use the VMEC resolution by default.
NBOZ = None
SHOW = True
SURFPLOT_FILE = None
MODEPLOT_FILE = None

if not WOUT.is_file():
    raise FileNotFoundError(f"Could not find wout file: {WOUT}")

print(f"[example_li383_basic] Using wout file: {WOUT}", flush=True)

# ------------------------------------------------------------------
# 1) Read VMEC data and initialise the Booz_xform instance
# ------------------------------------------------------------------
bx = Booz_xform()
# The 'flux=True' flag also reads the flux profiles (phi, phip, etc.)
bx.read_wout(str(WOUT), flux=True)

# Optionally override Boozer resolution:
if MBOZ is not None:
    bx.mboz = MBOZ
if NBOZ is not None:
    bx.nboz = NBOZ

# ------------------------------------------------------------------
# 2) Register a single surface in normalized toroidal flux s
# ------------------------------------------------------------------
# register_surfaces accepts either indices or s values in [0,1].
bx.register_surfaces(S)

# ------------------------------------------------------------------
# 3) Run the Boozer transform
# ------------------------------------------------------------------
bx.verbose = 1
print("Running the NumPy Boozer transform on CPU", flush=True)
bx.run()

print("[example_li383_basic] Transform complete.", flush=True)
print(f"  nfp     = {bx.nfp}", flush=True)
print(f"  ns_in   = {bx.ns_in}", flush=True)
print(f"  ns_b    = {bx.ns_b}", flush=True)
print(f"  mnboz   = {bx.mnboz}", flush=True)
print(f"  s_b[0]  = {float(bx.s_b[0]):.4f}", flush=True)
print(f"  Boozer I= {float(bx.Boozer_I[0]):.6e}", flush=True)
print(f"  Boozer G= {float(bx.Boozer_G[0]):.6e}", flush=True)

# ------------------------------------------------------------------
# 4) Make a |B|(theta_B, phi_B) surfplot for this surface
# ------------------------------------------------------------------
print("[example_li383_basic] Generating surfplot...", flush=True)
plots.surfplot(
    bx,
    js=0,
    ntheta=80,
    nphi=160,
    ncontours=40,
    cmap="viridis",
    show=SHOW,
    savefig=SURFPLOT_FILE,
)

# ------------------------------------------------------------------
# 5) Make a modeplot of the largest harmonics at all transformed radii
# ------------------------------------------------------------------
print("[example_li383_basic] Generating modeplot...", flush=True)
plots.modeplot(
    bx,
    nmodes=10,
    sqrts=True,
    log=True,
    B0=True,
    legend_args={"loc": "best", "fontsize": "small"},
    show=SHOW,
    savefig=MODEPLOT_FILE,
)

print("[example_li383_basic] Done.", flush=True)
