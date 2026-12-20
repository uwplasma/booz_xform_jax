"""Boozer Jacobian identity, checked against the surface geometry.

In Boozer angles B = B^zeta (e_zeta + iota e_theta) with B^zeta = 1/sqrt(g), so
|sqrt(g)| = |e_zeta + iota e_theta| / |B|, while the transform stores
sqrt(g) = (G + iota I) / B^2. The output |B|, R, Z, nu and Jacobian spectra must
therefore satisfy gmn * |B| / |e_zeta + iota e_theta| = sign(G + iota I) on every
surface, with the cylindrical angle phi = zeta_B - nu.

The input itself satisfies the same identity only to finite precision (VMEC
radial and spectral resolution, R and Z interpolated to the half mesh). The
VMEC-angle form |B| |t| = B_u (iota - lambda_v) + B_v (1 + lambda_u), with
t = (iota - lambda_v) e_u + (1 + lambda_u) e_v, measures that floor from the
same wout data, and the transform must not add to it.
"""

from pathlib import Path

import numpy as np
import pytest

from booz_xform_jax import Booz_xform

TEST_DIR = Path(__file__).parent / "test_files"


def _series(b, cos_name, sin_name, xm, xn, js, theta, zeta):
    """Value and theta, zeta derivatives of sum c cos(m theta - n zeta) + s sin(...)."""
    m, n = np.asarray(xm, float)[:, None, None], np.asarray(xn, float)[:, None, None]
    coef = [np.zeros_like(m) if getattr(b, k) is None else np.asarray(getattr(b, k))[:, js][:, None, None]
            for k in (cos_name, sin_name)]
    c, s = coef
    angle = m * theta - n * zeta
    ca, sa = np.cos(angle), np.sin(angle)
    return (c * ca + s * sa).sum(0), (m * (s * ca - c * sa)).sum(0), (n * (c * sa - s * ca)).sum(0)


@pytest.mark.parametrize(
    "case, mboz, nboz",
    [
        ("circular_tokamak", 24, 0),
        ("up_down_asymmetric_tokamak", 24, 0),  # lasym
        ("li383_1.4m", 24, 12),
        ("LandremanSenguptaPlunk_section5p3", 24, 12),  # lasym, non-axisymmetric
    ],
)
def test_jacobian_matches_surface_geometry(case, mboz, nboz):
    b = Booz_xform()
    b.verbose = 0
    b.read_wout(str(TEST_DIR / f"wout_{case}.nc"))
    b.compute_surfs = list(range(0, b.ns_in, max(1, b.ns_in // 8))) + [b.ns_in - 1]
    b.mboz, b.nboz = mboz, nboz
    b.run()
    grid = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    theta, zeta = np.meshgrid(grid, grid / b.nfp, indexing="ij")
    for js_b, js in enumerate(b.compute_surfs):
        iota = float(np.asarray(b.iota)[js])
        boozer = lambda c, s: _series(b, c, s, b.xm_b, b.xn_b, js_b, theta, zeta)
        vmec = lambda c, s, nyq=False: _series(
            b, c, s, b.xm_nyq if nyq else b.xm, b.xn_nyq if nyq else b.xn, js, theta, zeta
        )

        modb, _, _ = boozer("bmnc_b", "bmns_b")
        r, r_t, r_z = boozer("rmnc_b", "rmns_b")
        _, z_t, z_z = boozer("zmnc_b", "zmns_b")
        _, nu_t, nu_z = boozer("numnc_b", "numns_b")
        jac, _, _ = boozer("gmnc_b", "gmns_b")
        tangent = np.sqrt((r_z + iota * r_t) ** 2 + (z_z + iota * z_t) ** 2 + (r * (1 - nu_z - iota * nu_t)) ** 2)
        sign = np.sign(b.Boozer_G[js_b] + iota * b.Boozer_I[js_b])
        residual = np.max(np.abs(jac * modb / tangent - sign))

        r, r_u, r_v = vmec("rmnc", "rmns")
        _, z_u, z_v = vmec("zmnc", "zmns")
        _, lam_u, lam_v = vmec("lmnc", "lmns")
        modb, _, _ = vmec("bmnc", "bmns", nyq=True)
        b_u, _, _ = vmec("bsubumnc", "bsubumns", nyq=True)
        b_v, _, _ = vmec("bsubvmnc", "bsubvmns", nyq=True)
        a, c = iota - lam_v, 1 + lam_u
        tangent = np.sqrt((a * r_u + c * r_v) ** 2 + (a * z_u + c * z_v) ** 2 + (c * r) ** 2)
        floor = np.max(np.abs(modb * tangent / np.abs(a * b_u + c * b_v) - 1))

        assert residual <= 1.1 * floor + 1e-5, (js, residual, floor)
