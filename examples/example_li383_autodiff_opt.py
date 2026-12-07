"""Autodiff optimization demo using the JAX-native Boozer transform.

Scale the magnetic-field spectrum (bmnc) to reduce the L2 norm of the
nonconstant |B| harmonics on a single surface.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from booz_xform_jax import Booz_xform
from booz_xform_jax.jax_api import prepare_booz_xform_constants, booz_xform_jax_impl


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
MBOZ = 8
NBOZ = 8
SURFACE_INDICES = [0]
STEPS = 5
TARGET_FRACTION = 0.8

bx = Booz_xform()
bx.read_wout(str(WOUT))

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

rmnc = jnp.asarray(bx.rmnc).T
zmns = jnp.asarray(bx.zmns).T
lmns = jnp.asarray(bx.lmns).T
bmnc = jnp.asarray(bx.bmnc).T
bsubumnc = jnp.asarray(bx.bsubumnc).T
bsubvmnc = jnp.asarray(bx.bsubvmnc).T
iota = jnp.asarray(bx.iota)

booz_fn = jax.jit(booz_xform_jax_impl, static_argnames=("constants",))

def value_fn(scale: jnp.ndarray) -> jnp.ndarray:
    out = booz_fn(
        rmnc=rmnc,
        zmns=zmns,
        lmns=lmns,
        bmnc=bmnc * scale,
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
    bmnc_b = out["bmnc_b"][0]
    # Exclude the (m=0,n=0) mode from the objective.
    return jnp.sum(bmnc_b[1:] ** 2)

scale = jnp.array(1.0)
print(f"Compiling and evaluating the objective on {jax.default_backend()}", flush=True)
base_val = float(value_fn(scale))
target = TARGET_FRACTION * base_val
print("baseline value:", base_val, flush=True)
print("target value:", target, flush=True)

grad_fn = jax.grad(value_fn)
print("Compiling the objective gradient on the first step", flush=True)
for step in range(STEPS):
    val = value_fn(scale)
    grad = grad_fn(scale)
    # Newton-like update toward target.
    scale = scale - (val - target) / (grad + 1.0e-12)
    print(f"step={step} scale={float(scale):.6f} value={float(val):.6e}", flush=True)

print("final scale:", float(scale), flush=True)
