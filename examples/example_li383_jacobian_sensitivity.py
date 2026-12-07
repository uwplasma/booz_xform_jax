"""Jacobian-harmonic sensitivity demo using the JAX-native transform.

This example shows three matrix-free autodiff access patterns that downstream
codes can use without forming a dense geometry Jacobian:

- scalar objective gradients with ``jax.value_and_grad``,
- Jacobian-vector products with ``jax.jvp``,
- vector-Jacobian products with ``jax.vjp``.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from booz_xform_jax import Booz_xform
from booz_xform_jax.jax_api import booz_xform_jax_impl, prepare_booz_xform_constants


WOUT = Path(__file__).resolve().parents[1] / "tests/test_files/wout_li383_1.4m.nc"
MBOZ = 6
NBOZ = 6
SURFACE_INDICES = [0]
PERTURBATION = 1.0e-3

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
xm = jnp.asarray(bx.xm)
xn = jnp.asarray(bx.xn)
xm_nyq = jnp.asarray(bx.xm_nyq)
xn_nyq = jnp.asarray(bx.xn_nyq)
surfaces = jnp.asarray(bx.compute_surfs)

booz_fn = jax.jit(booz_xform_jax_impl, static_argnames=("constants",))

def run_with_bmnc(bmnc_in: jnp.ndarray) -> dict:
    return booz_fn(
        rmnc=rmnc,
        zmns=zmns,
        lmns=lmns,
        bmnc=bmnc_in,
        bsubumnc=bsubumnc,
        bsubvmnc=bsubvmnc,
        iota=iota,
        xm=xm,
        xn=xn,
        xm_nyq=xm_nyq,
        xn_nyq=xn_nyq,
        constants=constants,
        grids=grids,
        surface_indices=surfaces,
    )

def jacobian_energy(bmnc_in: jnp.ndarray) -> jnp.ndarray:
    gmnc_b = run_with_bmnc(bmnc_in)["gmnc_b"][0]
    return jnp.sum(gmnc_b[1:] ** 2)

print(f"Compiling and evaluating the objective gradient on {jax.default_backend()}", flush=True)
value, grad_bmnc = jax.value_and_grad(jacobian_energy)(bmnc)
grad_bmnc.block_until_ready()
print("Finished the objective gradient", flush=True)

def gmnc_flat(bmnc_in: jnp.ndarray) -> jnp.ndarray:
    return run_with_bmnc(bmnc_in)["gmnc_b"].ravel()

tangent = jnp.zeros_like(bmnc).at[:, 1].set(PERTURBATION)
print(f"Compiling and evaluating the Jacobian-vector product on {jax.default_backend()}", flush=True)
gmnc_value, gmnc_jvp = jax.jvp(gmnc_flat, (bmnc,), (tangent,))
gmnc_jvp.block_until_ready()
print("Finished the Jacobian-vector product", flush=True)

print(f"Compiling and evaluating the vector-Jacobian product on {jax.default_backend()}", flush=True)
_, pullback = jax.vjp(gmnc_flat, bmnc)
mode_seed = jnp.zeros_like(gmnc_value).at[1].set(1.0)
(adjoint_bmnc,) = pullback(mode_seed)
adjoint_bmnc.block_until_ready()
print("Finished the vector-Jacobian product", flush=True)

print("gmnc_b shape:", run_with_bmnc(bmnc)["gmnc_b"].shape, flush=True)
print("Jacobian-harmonic energy:", float(value), flush=True)
print("Gradient norm wrt VMEC bmnc:", float(jnp.linalg.norm(grad_bmnc)), flush=True)
print("JVP norm for a small bmnc perturbation:", float(jnp.linalg.norm(gmnc_jvp)), flush=True)
print("VJP norm for one selected gmnc_b harmonic:", float(jnp.linalg.norm(adjoint_bmnc)), flush=True)
