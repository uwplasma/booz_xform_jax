"""VMEC input loading, quadrature resolution, half-mesh interpolation and mode-list caching."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from booz_xform_jax import Booz_xform, vmec_half_mesh
from booz_xform_jax.jax_api import booz_xform_jax

TEST_DIR = Path(__file__).resolve().parent / "test_files"


def _copy_wout(src: Path, dst: Path, *, drop: set[str] = frozenset(), overrides: dict | None = None) -> None:
    overrides = overrides or {}
    with Dataset(str(src), "r") as ds_in, Dataset(str(dst), "w") as ds_out:
        for name, dim in ds_in.dimensions.items():
            ds_out.createDimension(name, len(dim) if not dim.isunlimited() else None)
        for name, var in ds_in.variables.items():
            if name in drop:
                continue
            out_var = ds_out.createVariable(name, var.datatype, var.dimensions)
            for attr in var.ncattrs():
                out_var.setncattr(attr, var.getncattr(attr))
            if name in overrides:
                out_var[...] = overrides[name]
            else:
                out_var[...] = var[...]


def _wout_namespace(path: Path, *, include_flux: bool = True) -> types.SimpleNamespace:
    with Dataset(str(path), "r") as ds:
        lasym = bool(ds.variables["lasym__logical__"][...].item())
        rmnc = np.asarray(ds.variables["rmnc"][:])
        bmnc = np.asarray(ds.variables["bmnc"][:])
        zeros_non = np.zeros_like(rmnc)
        zeros_nyq = np.zeros_like(bmnc)

        def _get(name: str, fallback: np.ndarray) -> np.ndarray:
            return np.asarray(ds.variables[name][:]) if name in ds.variables else fallback

        data = {
            "lasym": lasym,
            "nfp": int(ds.variables["nfp"][...].item()),
            "mpol": int(ds.variables["mpol"][...].item()),
            "ntor": int(ds.variables["ntor"][...].item()),
            "xm": np.asarray(ds.variables["xm"][:], dtype=int),
            "xn": np.asarray(ds.variables["xn"][:], dtype=int),
            "xm_nyq": np.asarray(ds.variables["xm_nyq"][:], dtype=int),
            "xn_nyq": np.asarray(ds.variables["xn_nyq"][:], dtype=int),
            "ns": int(ds.variables["ns"][...].item()),
            "aspect": float(ds.variables["aspect"][...].item()),
            "signgs": int(ds.variables["signgs"][...].item()),
            "rmnc": rmnc,
            "rmns": _get("rmns", zeros_non) if lasym else zeros_non,
            "zmnc": _get("zmnc", zeros_non) if lasym else zeros_non,
            "zmns": _get("zmns", zeros_non),
            "lmnc": _get("lmnc", zeros_non) if lasym else zeros_non,
            "lmns": _get("lmns", zeros_non),
            "bmnc": bmnc,
            "bmns": _get("bmns", zeros_nyq) if lasym else zeros_nyq,
            "bsubumnc": _get("bsubumnc", zeros_nyq),
            "bsubumns": _get("bsubumns", zeros_nyq) if lasym else zeros_nyq,
            "bsubvmnc": _get("bsubvmnc", zeros_nyq),
            "bsubvmns": _get("bsubvmns", zeros_nyq) if lasym else zeros_nyq,
            "iotas": np.asarray(ds.variables["iotas"][:]),
        }
        if include_flux:
            for key in ("phipf", "phips", "chi", "chipf", "pres", "presf", "phi"):
                if key in ds.variables:
                    data[key] = np.asarray(ds.variables[key][:])
    return types.SimpleNamespace(**data)


def test_read_wout_phips_fallback_matches_phipf_and_boozmn(tmp_path):
    wout_src = TEST_DIR / "wout_li383_1.4m.nc"
    booz_ref = TEST_DIR / "boozmn_li383_1.4m.nc"
    wout_no_phipf = tmp_path / "wout_no_phipf.nc"
    _copy_wout(wout_src, wout_no_phipf, drop={"phipf"})

    b_ref = Booz_xform()
    b_ref.read_wout(str(wout_src), flux=True)

    b_fallback = Booz_xform()
    b_fallback.read_wout(str(wout_no_phipf), flux=True)

    with Dataset(str(booz_ref), "r") as ds:
        phip_boozmn = np.asarray(ds.variables["phip_b"][1:], dtype=float)

    np.testing.assert_allclose(np.asarray(b_fallback.phip), np.asarray(b_ref.phip), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(b_fallback.phip), phip_boozmn, rtol=1e-13, atol=1e-14)


def test_read_wout_data_phips_fallback_and_phi_integration():
    wout_path = TEST_DIR / "wout_li383_1.4m.nc"
    b_ref = Booz_xform()
    b_ref.read_wout(str(wout_path), flux=True)

    wout = _wout_namespace(wout_path, include_flux=True)
    del wout.phipf
    del wout.phi

    b_obj = Booz_xform()
    b_obj.read_wout_data(wout, flux=True)

    np.testing.assert_allclose(np.asarray(b_obj.phip), np.asarray(b_ref.phip), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(b_obj.phi), np.asarray(b_ref.phi), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(b_obj.toroidal_flux, b_ref.toroidal_flux, rtol=1e-12, atol=1e-14)


def test_signgs_positive_controls_phip_sign(tmp_path):
    wout_src = TEST_DIR / "wout_li383_1.4m.nc"
    with Dataset(str(wout_src), "r") as ds:
        phipf = np.asarray(ds.variables["phipf"][:], dtype=float)
        phips_pos = (1.0 / (2.0 * np.pi)) * phipf
        phips_pos[0] = 0.0
    expected_phip = phipf[1:] / (2.0 * np.pi)

    wout_pos = tmp_path / "wout_signgs_pos.nc"
    _copy_wout(wout_src, wout_pos, overrides={"signgs": 1, "phips": phips_pos})
    b_file = Booz_xform()
    b_file.read_wout(str(wout_pos), flux=True)
    assert b_file.signgs == 1
    np.testing.assert_allclose(np.asarray(b_file.phip), expected_phip, rtol=1e-13, atol=1e-14)

    wout_pos_phips = tmp_path / "wout_signgs_pos_phips.nc"
    _copy_wout(wout_src, wout_pos_phips, drop={"phipf"}, overrides={"signgs": 1, "phips": phips_pos})
    b_file_phips = Booz_xform()
    b_file_phips.read_wout(str(wout_pos_phips), flux=True)
    np.testing.assert_allclose(np.asarray(b_file_phips.phip), expected_phip, rtol=1e-13, atol=1e-14)

    wout_ns = _wout_namespace(wout_src, include_flux=True)
    wout_ns.signgs = 1
    wout_ns.phips = phips_pos
    b_data = Booz_xform()
    b_data.read_wout_data(wout_ns, flux=True)
    np.testing.assert_allclose(np.asarray(b_data.phip), expected_phip, rtol=1e-13, atol=1e-14)

    del wout_ns.phipf
    b_data_phips = Booz_xform()
    b_data_phips.read_wout_data(wout_ns, flux=True)
    np.testing.assert_allclose(np.asarray(b_data_phips.phip), expected_phip, rtol=1e-13, atol=1e-14)


def test_phip_is_half_mesh_phips_for_nonlinear_flux(tmp_path):
    # phi = s/2 + s^2/2: phipf = 1/2 + s on the full mesh differs from phips on the half mesh.
    wout_src = TEST_DIR / "wout_li383_1.4m.nc"
    with Dataset(str(wout_src), "r") as ds:
        s = np.linspace(0.0, 1.0, len(ds.variables["phipf"][:]))
    s_half = 0.5 * (s[1:] + s[:-1])
    phips = np.r_[0.0, -(0.5 + s_half) / (2.0 * np.pi)]
    flux = {"phipf": 0.5 + s, "phips": phips, "phi": 0.5 * s + 0.5 * s**2}
    wout_nl = tmp_path / "wout_nonlinear_flux.nc"
    _copy_wout(wout_src, wout_nl, overrides=flux)
    b_file = Booz_xform()
    b_file.read_wout(str(wout_nl), flux=True)
    wout_ns = _wout_namespace(wout_nl, include_flux=True)
    b_data = Booz_xform()
    b_data.read_wout_data(wout_ns, flux=True)
    del wout_ns.phi
    b_int = Booz_xform()
    b_int.read_wout_data(wout_ns, flux=True)
    for b in (b_file, b_data, b_int):
        np.testing.assert_allclose(np.asarray(b.phip), phips[1:], rtol=1e-14, atol=0)
    np.testing.assert_allclose(np.asarray(b_int.phi), flux["phi"][1:], rtol=1e-13, atol=0)


@pytest.mark.parametrize("edge", [1.0, -2.5])
def test_surfaces_are_selected_by_toroidal_flux(tmp_path, edge):
    # phi = x/2 + x^2/2 on the uniform VMEC mesh x: the surface at flux s sits at x = sqrt(1/4 + 2 s) - 1/2.
    wout_src = TEST_DIR / "wout_li383_1.4m.nc"
    native = Booz_xform()
    native.read_wout(str(wout_src))
    x_half = native.s_in
    x = np.linspace(0.0, 1.0, x_half.size + 1)
    np.testing.assert_array_equal(x_half, (1.0 / x_half.size) * (np.arange(x_half.size) + 0.5))
    wout_nl = tmp_path / "wout_nonlinear_flux.nc"
    _copy_wout(wout_src, wout_nl, overrides={"phi": edge * (x + x**2) / 2})
    b = Booz_xform()
    b.read_wout(str(wout_nl))
    b_data = Booz_xform()
    b_data.read_wout_data(_wout_namespace(wout_nl))
    for obj in (b, b_data):
        np.testing.assert_allclose(obj.s_in, (x_half + x_half**2) / 2, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(np.asarray(obj.rmnc), np.asarray(native.rmnc))  # same mesh, new labels
    b.register_surfaces(0.3)
    assert b.compute_surfs == [int(np.argmin(np.abs(x_half - (np.sqrt(0.85) - 0.5))))]
    b.mboz, b.nboz = 4, 2
    b.run()
    b.write_boozmn(str(tmp_path / "boozmn.nc"))
    native.read_boozmn(str(tmp_path / "boozmn.nc"))
    np.testing.assert_allclose(native.s_b, b.s_b, rtol=1e-14)
    # A reused object drops the flux of the previous file when the next one has none.
    b.phi = None
    b.write_boozmn(str(tmp_path / "boozmn_no_phi.nc"))
    native.read_boozmn(str(tmp_path / "boozmn_no_phi.nc"))
    assert native.phi is None
    np.testing.assert_allclose(native.s_b, x_half[b.compute_surfs], rtol=1e-14)


def test_read_wout_data_prefers_half_grid_pres_over_presf():
    wout_path = TEST_DIR / "wout_li383_1.4m.nc"
    booz_ref = TEST_DIR / "boozmn_li383_1.4m.nc"

    b_file = Booz_xform()
    b_file.read_wout(str(wout_path), flux=True)

    wout = _wout_namespace(wout_path, include_flux=True)
    assert float(wout.presf[-1]) < 0.0
    assert float(wout.pres[-1]) > 0.0

    b_obj = Booz_xform()
    b_obj.read_wout_data(wout, flux=True)

    with Dataset(str(booz_ref), "r") as ds:
        pres_boozmn = np.asarray(ds.variables["pres_b"][1:], dtype=float)

    np.testing.assert_allclose(np.asarray(b_obj.pres), np.asarray(b_file.pres), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(b_obj.pres), pres_boozmn, rtol=1e-13, atol=1e-14)
    assert float(b_obj.pres[-1]) > 0.0


def test_nboz_zero_on_3d_equilibrium_matches_full_toroidal_quadrature():
    wout_path = TEST_DIR / "wout_li383_1.4m.nc"

    b_ref = Booz_xform()
    b_ref.read_wout(str(wout_path))
    b_ref.mboz = 12
    b_ref.nboz = 12
    b_ref.compute_surfs = [10]
    b_ref.run()

    b_n0 = Booz_xform()
    b_n0.read_wout(str(wout_path))
    b_n0.mboz = 12
    b_n0.nboz = 0
    b_n0.compute_surfs = [10]
    b_n0.run()
    assert b_n0._nzeta > 1

    jax_n0 = b_n0.run_jax(jit=False)
    direct_n0 = booz_xform_jax(
        rmnc=np.asarray(b_n0.rmnc).T,
        zmns=np.asarray(b_n0.zmns).T,
        lmns=np.asarray(b_n0.lmns).T,
        bmnc=np.asarray(b_n0.bmnc).T,
        bsubumnc=np.asarray(b_n0.bsubumnc).T,
        bsubvmnc=np.asarray(b_n0.bsubvmnc).T,
        iota=np.asarray(b_n0.iota),
        xm=b_n0.xm,
        xn=b_n0.xn,
        xm_nyq=b_n0.xm_nyq,
        xn_nyq=b_n0.xn_nyq,
        nfp=b_n0.nfp,
        mboz=12,
        nboz=0,
        asym=False,
        surface_indices=[10],
    )

    for m in (0, 1, 2):
        idx_ref = int(np.where((b_ref.xm_b == m) & (b_ref.xn_b == 0))[0][0])
        idx_n0 = int(np.where((b_n0.xm_b == m) & (b_n0.xn_b == 0))[0][0])
        np.testing.assert_allclose(b_n0.bmnc_b[idx_n0, 0], b_ref.bmnc_b[idx_ref, 0], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(b_n0.rmnc_b[idx_n0, 0], b_ref.rmnc_b[idx_ref, 0], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.asarray(jax_n0["bmnc_b"])[0, idx_n0], b_ref.bmnc_b[idx_ref, 0], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.asarray(direct_n0["bmnc_b"])[0, idx_n0], b_ref.bmnc_b[idx_ref, 0], rtol=1e-10, atol=1e-12)

    b_axi = Booz_xform()
    b_axi.read_wout(str(TEST_DIR / "wout_circular_tokamak.nc"))
    b_axi.mboz = 8
    b_axi.nboz = 0
    b_axi.compute_surfs = [2]
    b_axi.run()
    assert b_axi._nzeta == 1


@pytest.mark.parametrize("lmnc_input", [None, np.empty((0, 0), dtype=float)])
def test_init_from_vmec_asym_rejects_missing_lmnc(lmnc_input):
    wout = _wout_namespace(TEST_DIR / "wout_up_down_asymmetric_tokamak.nc", include_flux=False)
    b = Booz_xform()
    b.asym = True
    b.nfp = wout.nfp
    b.xm, b.xn, b.xm_nyq, b.xn_nyq = wout.xm, wout.xn, wout.xm_nyq, wout.xn_nyq
    with pytest.raises(ValueError, match="lmnc0"):
        b.init_from_vmec(
            wout.ns, wout.iotas, wout.rmnc, wout.rmns, wout.zmnc, wout.zmns, lmnc_input, wout.lmns,
            wout.bmnc, wout.bmns, wout.bsubumnc, wout.bsubumns, wout.bsubvmnc, wout.bsubvmns,
        )


def test_read_boozmn_then_read_wout_then_run_rebuilds_mode_lists():
    booz_path = TEST_DIR / "boozmn_circular_tokamak.nc"
    wout_path = TEST_DIR / "wout_li383_1.4m.nc"

    b_fresh = Booz_xform()
    b_fresh.read_wout(str(wout_path))
    b_fresh.mboz = 4
    b_fresh.nboz = 4
    b_fresh.compute_surfs = [5]
    b_fresh.run()

    b = Booz_xform()
    b.read_boozmn(str(booz_path))
    assert b.mnboz is not None and b.mnboz > 20
    b.read_wout(str(wout_path))
    assert b.compute_surfs is None
    b.mboz = 4
    b.nboz = 4
    b.compute_surfs = [5]
    b.run()

    assert b.mnboz == b_fresh.mnboz
    np.testing.assert_array_equal(b.xm_b, b_fresh.xm_b)
    np.testing.assert_array_equal(b.xn_b, b_fresh.xn_b)
    np.testing.assert_allclose(b.bmnc_b, b_fresh.bmnc_b, rtol=1e-13, atol=1e-14)

    out_jax = b.run_jax(jit=False)
    np.testing.assert_allclose(np.asarray(out_jax["bmnc_b"])[0], b_fresh.bmnc_b[:, 0], rtol=1e-12, atol=1e-13)


def test_nonuniform_s_full_extrapolation_for_m1_is_exact():
    s_full = np.array([0.0, 0.1, 0.4, 0.75, 1.0], dtype=float)
    s_half = 0.5 * (s_full[:-1] + s_full[1:])
    xm = np.array([0, 1, 2], dtype=int)
    xn = np.array([0, 0, 0], dtype=int)

    # For m=1, f(s) = sqrt(s) * (a + b * s) has linear f/sqrt(s).
    a_r, b_r = 1.25, 2.5
    rmnc = np.column_stack([
        np.full_like(s_full, 3.0),
        np.sqrt(s_full) * (a_r + b_r * s_full),
        0.2 * s_full,
    ])
    zmns = np.column_stack([
        np.zeros_like(s_full),
        np.sqrt(s_full) * (0.8 - 1.4 * s_full),
        -0.1 * s_full,
    ])
    zeros = np.zeros_like(rmnc)
    iotas = np.full_like(s_full, 0.4)

    half = vmec_half_mesh(
        xm,
        iotas,
        rmnc,
        zmns,
        zeros,
        zeros,
        zeros,
        zeros,
        s_full=s_full,
    )
    expected_r_m1_0 = np.sqrt(s_half[0]) * (a_r + b_r * s_half[0])
    expected_z_m1_0 = np.sqrt(s_half[0]) * (0.8 - 1.4 * s_half[0])
    np.testing.assert_allclose(float(half["rmnc"][0, 1]), expected_r_m1_0, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(float(half["zmns"][0, 1]), expected_z_m1_0, rtol=1e-14, atol=1e-15)

    b = Booz_xform()
    b.nfp = 1
    b.asym = False
    b.xm = xm
    b.xn = xn
    b.xm_nyq = xm
    b.xn_nyq = xn
    b.init_from_vmec(
        s_full.size,
        iotas,
        rmnc,
        zeros,
        zeros,
        zmns,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        s_in=s_full,
    )
    np.testing.assert_allclose(float(b.rmnc[1, 0]), expected_r_m1_0, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(float(b.zmns[1, 0]), expected_z_m1_0, rtol=1e-14, atol=1e-15)


def test_init_from_vmec_rejects_fewer_than_three_surfaces():
    # Three modes on two surfaces: the array layout is unambiguous and m=1 needs a third surface.
    xm = np.array([0, 1, 2], dtype=int)
    xn = np.zeros(3, dtype=int)
    iotas = np.array([0.0, 0.4], dtype=float)
    arr = np.ones((2, 3), dtype=float)

    b = Booz_xform()
    b.nfp = 1
    b.asym = False
    b.xm, b.xn, b.xm_nyq, b.xn_nyq = xm, xn, xm, xn
    with pytest.raises(ValueError, match="at least 3"):
        b.init_from_vmec(2, iotas, *([arr] * 12))


@pytest.mark.parametrize(
    "name, low, high, atol",
    [("li383_1.4m", (4, 4), (20, 12), 1e-7), ("LandremanSenguptaPlunk_section5p3", (6, 3), (16, 12), 1e-12)],
)
def test_low_order_spectra_match_resolved_run(name, low, high, atol):
    # Boozer orders below the VMEC orders keep the quadrature at the VMEC orders, so the
    # low-order modes equal those of a resolved run (C++ booz_xform: 3e-4 and 3e-6 off).
    out = {}
    for mboz, nboz in (low, high):
        b = Booz_xform()
        b.read_wout(str(TEST_DIR / f"wout_{name}.nc"))
        b.mboz, b.nboz, b.compute_surfs = mboz, nboz, [5, 20]
        b.run()
        out[mboz, nboz] = b
    lo, hi = out[low], out[high]
    idx = [int(np.flatnonzero((hi.xm_b == m) & (hi.xn_b == n))[0]) for m, n in zip(lo.xm_b, lo.xn_b)]
    keys = ("bmnc_b", "rmnc_b", "zmns_b", "numns_b") + (("bmns_b", "rmns_b", "zmnc_b", "numnc_b") if lo.asym else ())
    for key in keys:
        np.testing.assert_allclose(getattr(lo, key), getattr(hi, key)[idx], rtol=0, atol=atol, err_msg=key)
    jax_lo = lo.run_jax(jit=False)
    np.testing.assert_allclose(np.asarray(jax_lo["bmnc_b"]).T, hi.bmnc_b[idx], rtol=0, atol=atol)


@pytest.mark.parametrize(("mboz", "nboz"), [(32, 5), (6, 24)])
def test_unequal_mode_numbers_do_not_alias(mboz, nboz):
    """Unequal ``mboz`` and ``nboz`` give the modes of a run with both large."""

    def transform(m, n):
        b = Booz_xform(verbose=0)
        b.read_wout(str(TEST_DIR / "wout_li383_1.4m.nc"))
        b.mboz, b.nboz, b.compute_surfs = m, n, [31]
        b.run()
        return b, b.run_jax(jit=False)

    ref, _ = transform(40, 40)
    got, got_jax = transform(mboz, nboz)
    index = {mode: i for i, mode in enumerate(zip(ref.xm_b, ref.xn_b))}
    common = [index[mode] for mode in zip(got.xm_b, got.xn_b)]
    for name in ("bmnc_b", "rmnc_b", "zmns_b", "numns_b"):
        want = np.asarray(getattr(ref, name))[common, 0]
        np.testing.assert_allclose(np.asarray(getattr(got, name))[:, 0], want, rtol=0, atol=1e-11)
        np.testing.assert_allclose(np.asarray(got_jax[name])[0], want, rtol=0, atol=1e-11)
