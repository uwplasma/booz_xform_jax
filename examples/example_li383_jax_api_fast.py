"""Fast JAX-native Boozer transform example (no Python surface loop)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from booz_xform_jax import Booz_xform
from booz_xform_jax.jax_api import prepare_booz_xform_constants, booz_xform_jax_impl


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
MBOZ = 8
NBOZ = 8
SURFACE_INDICES = [0, 5, 10]

bx = Booz_xform()
bx.read_wout(str(WOUT))

# Smaller resolution for speed
bx.mboz = MBOZ
bx.nboz = NBOZ
bx.compute_surfs = SURFACE_INDICES

constants, grids = prepare_booz_xform_constants(
    nfp=bx.nfp,
    mboz=bx.mboz,
    nboz=bx.nboz,
    asym=bool(bx.asym),
    xm=bx.xm,
    xn=bx.xn,
    xm_nyq=bx.xm_nyq,
    xn_nyq=bx.xn_nyq,
)

# JAX arrays (surface dimension first)
rmnc = jnp.asarray(bx.rmnc).T
zmns = jnp.asarray(bx.zmns).T
lmns = jnp.asarray(bx.lmns).T
bmnc = jnp.asarray(bx.bmnc).T
bsubumnc = jnp.asarray(bx.bsubumnc).T
bsubvmnc = jnp.asarray(bx.bsubvmnc).T
iota = jnp.asarray(bx.iota)

booz_fn = jax.jit(booz_xform_jax_impl, static_argnames=("constants",))
print(f"Compiling and running the Boozer transform on {jax.default_backend()}", flush=True)
out = booz_fn(
    rmnc=rmnc,
    zmns=zmns,
    lmns=lmns,
    bmnc=bmnc,
    bsubumnc=bsubumnc,
    bsubvmnc=bsubvmnc,
    iota=iota,
    xm=jnp.asarray(bx.xm),
    xn=jnp.asarray(bx.xn),
    xm_nyq=jnp.asarray(bx.xm_nyq),
    xn_nyq=jnp.asarray(bx.xn_nyq),
    constants=constants,
    grids=grids,
    surface_indices=jnp.asarray(bx.compute_surfs),
)

out["bmnc_b"].block_until_ready()
print("Transform complete", flush=True)
print("Computed bmnc_b shape:", out["bmnc_b"].shape, flush=True)
print("First surface |B| coefficients (first 5):", out["bmnc_b"][0, :5], flush=True)
