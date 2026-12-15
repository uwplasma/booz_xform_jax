"""Reverse-mode derivatives of the Boozer transform against central finite differences."""

import copy
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from netCDF4 import Dataset

from booz_xform_jax import Booz_xform, booz_xform_jax, vmec_half_mesh

jax.config.update("jax_enable_x64", True)

WOUT = os.path.join(os.path.dirname(__file__), "test_files", "wout_li383_1.4m.nc")
MBOZ = NBOZ = 4
SURFACE = 5  # half-mesh index
STEP = 1e-2  # scale factors near 1; smaller steps lose digits to rounding (the harmonics are ~1e-4)


@pytest.fixture(scope="module")
def bx():
    b = Booz_xform()
    b.verbose = 0
    b.read_wout(WOUT)
    b.mboz, b.nboz = MBOZ, NBOZ
    b.register_surfaces([SURFACE])
    return b


@pytest.fixture(scope="module")
def wout():
    with Dataset(WOUT) as ds:
        arrays = {k: np.asarray(ds.variables[k][:]) for k in (
            "xm", "xn", "xm_nyq", "xn_nyq", "iotas", "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")}
        arrays["nfp"] = int(ds.variables["nfp"][...].item())
    return arrays


def _mode(xm, xn, m):
    """Index of the first mode with poloidal number ``m`` and a nonzero toroidal number."""
    return int(np.flatnonzero((np.asarray(xm) == m) & (np.asarray(xn) != 0))[0])


def _central(f, p):
    p = np.asarray(p, dtype=float)
    return np.array([(f(p + STEP * e) - f(p - STEP * e)) / (2 * STEP) for e in np.eye(p.size)])


def _check(f, p, rtol=1e-7):
    grad = np.asarray(jax.grad(f)(jnp.asarray(p, dtype=float)))
    fd = _central(f, p)
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    np.testing.assert_allclose(grad, fd, rtol=rtol)
    return grad


def _half_mesh_scaled(b, p):
    """Surface-first inputs with one lmns, one bmnc and the iota entry of SURFACE scaled by p."""
    k, j = _mode(b.xm, b.xn, 1), _mode(b.xm_nyq, b.xn_nyq, 1)
    lmns = jnp.asarray(b.lmns).at[k, SURFACE].multiply(p[0])
    bmnc = jnp.asarray(b.bmnc).at[j, SURFACE].multiply(p[1])
    iota = jnp.asarray(b.iota).at[SURFACE].multiply(p[2])
    return lmns, bmnc, iota


def _boozer_harmonic(out, m=1):
    i = _mode(out["ixm_b"], out["ixn_b"], m)
    return out["bmnc_b"][0, i]


def test_functional_api_gradient_matches_finite_differences(bx):
    def f(p):
        lmns, bmnc, iota = _half_mesh_scaled(bx, p)
        out = booz_xform_jax(
            rmnc=jnp.asarray(bx.rmnc).T, zmns=jnp.asarray(bx.zmns).T, lmns=lmns.T, bmnc=bmnc.T,
            bsubumnc=jnp.asarray(bx.bsubumnc).T, bsubvmnc=jnp.asarray(bx.bsubvmnc).T, iota=iota,
            xm=bx.xm, xn=bx.xn, xm_nyq=bx.xm_nyq, xn_nyq=bx.xn_nyq, nfp=bx.nfp, mboz=MBOZ, nboz=NBOZ,
            surface_indices=[SURFACE])
        return _boozer_harmonic(out)

    _check(f, [1.0, 1.0, 1.0])


@pytest.mark.parametrize("jit", [True, False])
def test_run_jax_gradient_matches_finite_differences(bx, jit):
    def f(p):
        b = copy.copy(bx)
        b.lmns, b.bmnc, b.iota = _half_mesh_scaled(bx, p)
        return _boozer_harmonic(b.run_jax(jit=jit))

    reference = np.asarray(bx.run_jax()["bmnc_b"])
    _check(f, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(np.asarray(bx.run_jax()["bmnc_b"]), reference)


def test_in_memory_half_mesh_matches_read_wout(bx, wout):
    half = vmec_half_mesh(wout["xm"], wout["iotas"], *(wout[k] for k in (
        "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")))
    for name in ("rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc"):
        # XLA may fuse the interpolation differently from NumPy: last-bit differences only
        np.testing.assert_allclose(np.asarray(half[name]), np.asarray(getattr(bx, name)).T, rtol=1e-14, atol=1e-300)
    np.testing.assert_array_equal(np.asarray(half["iota"]), np.asarray(bx.iota))


def test_gradient_through_the_in_memory_half_mesh_matches_finite_differences(wout):
    k = _mode(wout["xm"], wout["xn"], 1)  # odd m: rmnc goes through the sqrt(s) interpolation
    j = _mode(wout["xm_nyq"], wout["xn_nyq"], 1)
    full = SURFACE + 1  # full-mesh surface on the outer side of half-mesh SURFACE

    def transform(r=1.0, lam=1.0, b=1.0):
        rmnc = jnp.asarray(wout["rmnc"]).at[full, k].multiply(r)
        lmns = jnp.asarray(wout["lmns"]).at[full, k].multiply(lam)
        bmnc = jnp.asarray(wout["bmnc"]).at[full, j].multiply(b)
        half = vmec_half_mesh(wout["xm"], wout["iotas"], rmnc, wout["zmns"], lmns, bmnc,
                              wout["bsubumnc"], wout["bsubvmnc"])
        return booz_xform_jax(**half, xm=wout["xm"], xn=wout["xn"], xm_nyq=wout["xm_nyq"], xn_nyq=wout["xn_nyq"],
                              nfp=wout["nfp"], mboz=MBOZ, nboz=NBOZ, surface_indices=[SURFACE])

    # |B| in Boozer angles: lambda and |B| enter, R does not
    _check(lambda p: _boozer_harmonic(transform(lam=p[0], b=p[1])), [1.0, 1.0])

    def r_harmonic(p):
        out = transform(r=p[0], lam=p[1])
        return out["rmnc_b"][0, _mode(out["ixm_b"], out["ixn_b"], 1)]

    _check(r_harmonic, [1.0, 1.0])


ASYM_WOUT = os.path.join(os.path.dirname(__file__), "test_files", "wout_up_down_asymmetric_tokamak.nc")
ASYM = ("rmns", "zmnc", "lmnc", "bmns", "bsubumns", "bsubvmns")


def test_up_down_asymmetric_gradient_matches_finite_differences_at_two_steps():
    with Dataset(ASYM_WOUT) as ds:
        w = {k: np.asarray(ds.variables[k][:]) for k in (
            "xm", "xn", "xm_nyq", "xn_nyq", "iotas", "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc") + ASYM}
        nfp = int(ds.variables["nfp"][...].item())
    k, j = int(np.flatnonzero(w["xm"] == 1)[0]), int(np.flatnonzero(w["xm_nyq"] == 1)[0])  # a tokamak: n = 0 only
    full = SURFACE + 1

    def f(p):  # zmnc, lmnc and bmns enter only when asym=True
        a = {name: w[name] for name in ASYM}
        a["zmnc"] = jnp.asarray(w["zmnc"]).at[full, k].multiply(p[0])
        a["lmnc"] = jnp.asarray(w["lmnc"]).at[full, k].multiply(p[1])
        a["bmns"] = jnp.asarray(w["bmns"]).at[full, j].multiply(p[2])
        half = vmec_half_mesh(w["xm"], w["iotas"], *(w[n] for n in (
            "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")), **a)
        out = booz_xform_jax(**half, asym=True, xm=w["xm"], xn=w["xn"], xm_nyq=w["xm_nyq"], xn_nyq=w["xn_nyq"],
                             nfp=nfp, mboz=8, nboz=0, surface_indices=[SURFACE])
        i = int(np.flatnonzero(np.asarray(out["ixm_b"]) == 1)[0])
        return out["bmns_b"][0, i] + out["zmnc_b"][0, i]

    p = np.ones(3)
    grad = np.asarray(jax.grad(f)(jnp.asarray(p)))
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    for step in (1e-2, 1e-3):
        fd = np.array([(f(p + step * e) - f(p - step * e)) / (2 * step) for e in np.eye(3)])
        np.testing.assert_allclose(grad, fd, rtol=1e-7)


def test_float32_inputs_are_cast_to_float64(bx, wout):
    single = {k: np.asarray(v, dtype=np.float32) for k, v in wout.items() if k not in ("xm", "xn", "xm_nyq", "xn_nyq", "nfp")}
    half = vmec_half_mesh(wout["xm"], single["iotas"], *(single[k] for k in (
        "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")))
    assert {str(v.dtype) for v in half.values()} == {"float64"}
    out = booz_xform_jax(**half, xm=wout["xm"], xn=wout["xn"], xm_nyq=wout["xm_nyq"], xn_nyq=wout["xn_nyq"],
                         nfp=wout["nfp"], mboz=MBOZ, nboz=NBOZ, surface_indices=[SURFACE])
    b = copy.copy(bx)
    for name in ("rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc", "iota"):
        setattr(b, name, jnp.asarray(getattr(bx, name), dtype=jnp.float32))
    for result in (out, b.run_jax()):
        for name in ("iota_b", "buco_b", "bvco_b", "bmnc_b", "rmnc_b"):
            assert result[name].dtype == jnp.float64, name
