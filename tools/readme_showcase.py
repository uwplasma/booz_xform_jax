"""Draw the README showcase figures: Boozer profiles and |B| against BOOZ_XFORM.

Runs the reference ``xbooz_xform`` and the ``booz_xform_jax`` CLI on the
ITERModel and LandremanPaul2021_QA_lowres equilibria in ``README_assets/data``
and writes the profile and outer-surface comparisons to ``README_assets``. It
also draws the top-of-README figure from the JAX result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import readme_compare as rc  # noqa: E402
from readme_compare import plt, np  # noqa: E402

DATA = rc.ROOT / "README_assets" / "data"
CASES = (
    ("iter", rc.Case("ITERModel", DATA / "wout_ITERModel.nc", mboz=16, nboz=16)),
    ("qa", rc.Case("LandremanPaul2021_QA_lowres", DATA / "wout_LandremanPaul2021_QA_lowres.nc", mboz=16, nboz=16)),
)
DISPLAY = {"ITERModel": "ITER model", "LandremanPaul2021_QA_lowres": "Landreman-Paul QA"}


def _save(fig, outpath: Path) -> None:
    fig.savefig(outpath, dpi=130, pil_kwargs={"quality": 85, "method": 6})
    plt.close(fig)


def plot_profiles(*, ref, jax, name: str, outpath: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    curves = (
        (rc._normalized_radius, lambda d: np.asarray(d["iota_b"])[1:], r"$\iota$"),
        (rc._selected_surface_radius, lambda d: np.asarray(d["bmnc_b"])[0], r"$B_{00}$ [T]"),
    )
    for ax, (radius, value, ylabel) in zip(axes, curves, strict=True):
        ax.plot(radius(ref), value(ref), color=rc._C_REF, lw=2.4, label="BOOZ_XFORM (Fortran)")
        ax.plot(radius(jax), value(jax), color=rc._C_JAX, lw=1.8, ls="--", label="booz_xform_jax")
        ax.set_xlabel(r"$\sqrt{s}$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{DISPLAY[name]}: rotational transform and mean |B|")
    _save(fig, outpath)


def plot_surface(*, ref, jax, name: str, outpath: Path) -> None:
    js = int(ref["ns_b"]) - 1
    theta, phi, b_ref = rc._surface_modb(ref, js=js)
    _, _, b_jax = rc._surface_modb(jax, js=js)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), constrained_layout=True)
    levels = np.linspace(min(b_ref.min(), b_jax.min()), max(b_ref.max(), b_jax.max()), 25)
    for ax, data, label in ((axes[0], b_ref, "BOOZ_XFORM"), (axes[1], b_jax, "booz_xform_jax")):
        im = ax.contourf(phi, theta, data, levels=levels, cmap="viridis")
        ax.set_title(f"|B|, {label}")
    fig.colorbar(im, ax=axes[:2], shrink=0.9, label="T")
    diff = axes[2].contourf(phi, theta, b_jax - b_ref, levels=24, cmap="coolwarm")
    axes[2].set_title("difference")
    fig.colorbar(diff, ax=axes[2], shrink=0.9, label="T")
    for ax in axes:
        ax.set_xlabel(r"$\varphi_B$")
        ax.set_ylabel(r"$\theta_B$")
    fig.suptitle(f"{DISPLAY[name]}: outer surface in Boozer angles")
    _save(fig, outpath)


def plot_hero(wout: Path, outpath: Path) -> None:
    """Outer surface coloured by |B| in 3D and in Boozer angles."""
    from booz_xform_jax import Booz_xform

    bx = Booz_xform()
    bx.read_wout(str(wout))
    bx.mboz, bx.nboz = 16, 16
    bx.register_surfaces([bx.ns_in - 1])
    bx.run()
    nfp = int(bx.nfp)
    theta = np.linspace(0, 2 * np.pi, 120)
    phi = np.linspace(0, 2 * np.pi, 240)
    ph, th = np.meshgrid(phi, theta)
    R = np.zeros_like(th)
    Z = np.zeros_like(th)
    B = np.zeros_like(th)
    xm, xn = np.asarray(bx.xm_b), np.asarray(bx.xn_b)
    rmnc, zmns, bmnc = (np.asarray(a)[:, 0] for a in (bx.rmnc_b, bx.zmns_b, bx.bmnc_b))
    for j in range(xm.size):
        ang = xm[j] * th - xn[j] * ph
        R += rmnc[j] * np.cos(ang)
        Z += zmns[j] * np.sin(ang)
        B += bmnc[j] * np.cos(ang)
    X, Y = R * np.cos(ph), R * np.sin(ph)
    iota = float(np.asarray(bx.iota)[-1])
    norm = plt.Normalize(B.min(), B.max())
    fig = plt.figure(figsize=(11, 3.9))
    ax = fig.add_axes([-0.06, -0.12, 0.6, 1.24], projection="3d")
    ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(norm(B)), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((np.ptp(X), np.ptp(Y), np.ptp(Z)))
    ax.view_init(elev=38, azim=-60)
    ax.set_axis_off()
    ax.set_title("outer flux surface, coloured by |B|", y=0.9)
    # In Boozer angles |B| is a short Fourier series and field lines are straight.
    ax2 = fig.add_axes([0.58, 0.16, 0.3, 0.7])
    nper = 2 * np.pi / bx.nfp
    sel = phi <= nper + 1e-12
    ax2.contourf(ph[:, sel], th[:, sel], B[:, sel], levels=24, cmap="viridis", norm=norm)
    for t0 in np.linspace(0, 2 * np.pi, 9):
        ax2.plot(phi[sel], (t0 + iota * phi[sel]) % (2 * np.pi), ".", color="white", ms=2.2)
    ax2.set_xlim(0, nper)
    ax2.set_ylim(0, 2 * np.pi)
    ax2.set_xlabel(r"Boozer toroidal angle $\varphi_B$")
    ax2.set_ylabel(r"Boozer poloidal angle $\theta_B$")
    ax2.set_title("same |B| in Boozer angles; field lines are straight", fontsize=10)
    cax = fig.add_axes([0.9, 0.16, 0.012, 0.7])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax, label="|B| [T]")
    fig.savefig(outpath, dpi=130, pil_kwargs={"quality": 85, "method": 6})
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-bin", type=Path, default=rc._default_reference_bin())
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--workdir", type=Path, default=rc.ROOT / "outputs" / "readme_showcase")
    p.add_argument("--outdir", type=Path, default=rc.ROOT / "README_assets")
    args = p.parse_args()
    if args.reference_bin is None:
        raise SystemExit(f"No reference xbooz_xform: pass --reference-bin or set {rc.REFERENCE_BIN_ENV}.")
    ref_bin = args.reference_bin.expanduser().resolve()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    dialect = rc._probe_reference(ref_bin, python=args.python, workdir=workdir)
    for prefix, case in CASES:
        case_dir, in_jax, in_ref = rc._materialize_case(case, workdir=workdir, dialect=dialect)
        ref_path, _ = rc._run_reference(case, case_dir=case_dir, input_file=in_ref, ref_bin=ref_bin,
                                        python=args.python, repeats=1, dialect=dialect)
        jax_path, _ = rc._run_jax(case, case_dir=case_dir, input_file=in_jax, python=args.python, repeats=1)
        ref, jax = rc._read_boozmn(ref_path), rc._read_boozmn(jax_path)
        rc._assert_comparable(case, ref, jax)
        print(case.case_id, {k: f"{v:.2e}" for k, v in rc._profile_metrics(ref, jax).items()})
        plot_profiles(ref=ref, jax=jax, name=case.case_id, outpath=args.outdir / f"{prefix}_profiles_compare.webp")
        plot_surface(ref=ref, jax=jax, name=case.case_id, outpath=args.outdir / f"{prefix}_surface_compare.webp")
    plot_hero(CASES[1][1].wout_path, args.outdir / "readme_hero.webp")


if __name__ == "__main__":
    main()
