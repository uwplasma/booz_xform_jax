"""Draw every README figure from matched runs of BOOZ_XFORM and booz_xform_jax.

Runs the reference ``xbooz_xform`` and the ``booz_xform_jax`` CLI on the four
equilibria in ``tests/test_files``, checks that both computed the same surfaces
and modes, and writes the runtime and memory charts to ``docs`` and the top
figure to ``README_assets``. It prints the README
table. A full run with three repeats takes about a minute.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_BIN_ENV = "BOOZ_XFORM_REFERENCE_BIN"


def _default_reference_bin() -> Path | None:
    """Locate the reference ``xbooz_xform`` without assuming any machine layout."""
    from_env = os.environ.get(REFERENCE_BIN_ENV)
    if from_env:
        return Path(from_env)
    on_path = shutil.which("xbooz_xform")
    return Path(on_path) if on_path else None



_C_REF = "#3b6ea8"
_C_JAX = "#e07b39"
_REF_LABEL = "BOOZ_XFORM (Fortran)"
_JAX_LABEL = "booz_xform_jax"
_DISPLAY = {
    "circular_tokamak": "Circular tokamak",
    "up_down_asymmetric_tokamak": "Up/down asymmetric tokamak",
    "li383_1.4m": "li383",
    "LandremanSenguptaPlunk_section5p3": "Landreman\u2013Sengupta\u2013Plunk",
}
_HERO_CASE = "LandremanSenguptaPlunk_section5p3"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 130,
    "savefig.dpi": 130,
})


def _save(fig, outpath: Path) -> None:
    fig.savefig(outpath, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


@dataclass(frozen=True)
class Case:
    case_id: str
    wout_path: Path
    mboz: int = 32
    nboz: int = 32


_MEASURE_LAUNCHER = textwrap.dedent(
    """
    import json, resource, subprocess, sys, time

    argv, cwd, env_overrides = json.loads(sys.argv[1])
    import os
    env = dict(os.environ)
    env.update(env_overrides)
    t0 = time.perf_counter()
    proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    # ru_maxrss is bytes on macOS and kibibytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    sys.stdout.write(
        json.dumps(
            {
                "returncode": proc.returncode,
                "wall_s": wall,
                "peak_rss_bytes": int(usage.ru_maxrss) * scale,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        )
    )
    """
)


@dataclass(frozen=True)
class Measurement:
    """Best-of-N wall time and peak RSS for one command."""

    wall_s: float
    peak_rss_bytes: int
    stdout: str
    stderr: str


def _measure(
    argv: list[str],
    *,
    cwd: Path,
    python: Path,
    repeats: int,
    env_overrides: dict[str, str] | None = None,
) -> Measurement:
    """Run ``argv`` ``repeats`` times and keep the fastest run.

    Each repeat is launched from a freshly started helper process so that the
    helper's ``RUSAGE_CHILDREN`` high-water mark describes that run alone.
    """
    payload = json.dumps([argv, str(cwd), dict(env_overrides or {})])
    best: Measurement | None = None
    for _ in range(max(1, repeats)):
        proc = subprocess.run(
            [str(python), "-c", _MEASURE_LAUNCHER, payload],
            check=True,
            capture_output=True,
            text=True,
        )
        result = json.loads(proc.stdout)
        if int(result["returncode"]) != 0:
            raise RuntimeError(
                f"{argv[0]} failed:\n{result['stderr'] or result['stdout']}"
            )
        candidate = Measurement(
            wall_s=float(result["wall_s"]),
            peak_rss_bytes=int(result["peak_rss_bytes"]),
            stdout=str(result["stdout"]),
            stderr=str(result["stderr"]),
        )
        if best is None or candidate.wall_s < best.wall_s:
            best = candidate
    assert best is not None
    return best


def _measure_import_overhead(*, python: Path, repeats: int) -> Measurement:
    """Cost of starting Python and importing the package, transform excluded."""
    return _measure(
        [str(python), "-c", "import booz_xform_jax"],
        cwd=ROOT,
        python=python,
        repeats=repeats,
        env_overrides=_pythonpath_env(),
    )


def _pythonpath_env() -> dict[str, str]:
    """Environment overrides that put this checkout's ``src`` first."""
    pythonpath = str(ROOT / "src")
    existing = os.environ.get("PYTHONPATH")
    if existing:
        pythonpath = pythonpath + os.pathsep + existing
    return {"PYTHONPATH": pythonpath}


def _wout_ns(wout_path: Path) -> int:
    with netCDF4.Dataset(str(wout_path)) as ds:
        if "ns" in ds.variables:
            return int(np.asarray(ds.variables["ns"][...]).item())
        if "radius" in ds.dimensions:
            return int(ds.dimensions["radius"].size)
    raise ValueError(f"Could not infer ns from {wout_path}")


def _wout_ntor(wout_path: Path) -> int:
    with netCDF4.Dataset(str(wout_path)) as ds:
        if "ntor" in ds.variables:
            return int(np.asarray(ds.variables["ntor"][...]).item())
    raise ValueError(f"Could not infer ntor from {wout_path}")


def _effective_nboz(case: Case) -> int:
    """Clamp the requested nboz to what the equilibrium can carry.

    Asking for toroidal Boozer modes an axisymmetric equilibrium does not have
    makes the reference binary index past the end of its mode arrays and abort,
    so the two programs never get compared on those cases at all.
    """
    if _wout_ntor(case.wout_path) == 0:
        return 0
    return int(case.nboz)


def _default_surface_jlist(ns: int) -> list[int]:
    """Surfaces to transform, as ``jlist`` entries (compute_surfs + 2)."""
    candidates = [2, 10, 20, max(2, min(ns - 2, 40))]
    return sorted({v for v in candidates if 1 < v <= ns - 1})


@dataclass(frozen=True)
class ReferenceDialect:
    """How a particular reference binary wants to be driven.

    The C++ ``booz_xform`` and the Fortran STELLOPT ``booz_xform`` disagree
    about the legacy ``booz_in`` file: the former reads the surface numbers as
    0-based half-grid indices, the latter as ``jlist`` entries, which are the
    same surfaces plus two. ``booz_xform_jax`` follows STELLOPT. Feeding the
    same file to both therefore transforms *different surfaces*, and any
    spectrum comparison built on top of that is meaningless. Probe for the
    convention instead of assuming one.
    """

    extra_argv: tuple[str, ...]
    jlist_offset: int


def _probe_reference(ref_bin: Path, *, python: Path, workdir: Path) -> ReferenceDialect:
    probe_wout = ROOT / "tests" / "test_files" / "wout_circular_tokamak.nc"
    probe_values = [4, 8]
    for extra_argv in ((), ("F",)):
        case_dir = workdir / "_probe"
        shutil.rmtree(case_dir, ignore_errors=True)
        case_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(probe_wout, case_dir / "wout_circular_tokamak.nc")
        input_file = case_dir / "booz_in.circular_tokamak"
        input_file.write_text(
            "8 0\ncircular_tokamak\n" + " ".join(str(v) for v in probe_values) + "\n",
            encoding="utf-8",
        )
        try:
            _measure(
                [str(ref_bin), input_file.name, *extra_argv],
                cwd=case_dir,
                python=python,
                repeats=1,
            )
        except RuntimeError:
            continue
        out = case_dir / "boozmn_circular_tokamak.nc"
        if not out.exists():
            continue
        with netCDF4.Dataset(str(out)) as ds:
            jlist = np.asarray(ds.variables["jlist"][:], dtype=int)
        if jlist.size != len(probe_values):
            continue
        offset = int(jlist[0]) - probe_values[0]
        return ReferenceDialect(extra_argv=tuple(extra_argv), jlist_offset=offset)
    raise RuntimeError(
        f"Could not work out how to drive the reference binary {ref_bin}: it "
        "produced no boozmn output for either supported argument form."
    )


def _materialize_case(
    case: Case, *, workdir: Path, dialect: ReferenceDialect
) -> tuple[Path, Path, Path]:
    """Lay out one case with an input file per surface-numbering convention."""
    case_dir = workdir / case.case_id
    shutil.rmtree(case_dir, ignore_errors=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    ext = case.case_id
    shutil.copy2(case.wout_path, case_dir / f"wout_{ext}.nc")

    header = f"{int(case.mboz)} {_effective_nboz(case)}\n{ext}\n"
    jlist = _default_surface_jlist(_wout_ns(case.wout_path))

    in_booz_jax = case_dir / f"booz_in.{ext}"
    in_booz_jax.write_text(
        header + " ".join(str(v) for v in jlist) + "\n", encoding="utf-8"
    )

    if dialect.jlist_offset == 0:
        in_booz_ref = in_booz_jax
    else:
        in_booz_ref = case_dir / f"booz_in_reference.{ext}"
        in_booz_ref.write_text(
            header + " ".join(str(v - dialect.jlist_offset) for v in jlist) + "\n",
            encoding="utf-8",
        )
    return case_dir, in_booz_jax, in_booz_ref


def _run_reference(
    case: Case, *, case_dir: Path, input_file: Path, ref_bin: Path, python: Path,
    repeats: int, dialect: ReferenceDialect,
) -> tuple[Path, Measurement]:
    measurement = _measure(
        [str(ref_bin), input_file.name, *dialect.extra_argv],
        cwd=case_dir,
        python=python,
        repeats=repeats,
    )
    out = case_dir / f"boozmn_{case.case_id}.nc"
    if not out.exists():
        raise FileNotFoundError(f"Missing reference output {out}")
    ref_copy = case_dir / f"boozmn_{case.case_id}_reference.nc"
    shutil.copy2(out, ref_copy)
    return ref_copy, measurement


def _run_jax(
    case: Case, *, case_dir: Path, input_file: Path, python: Path, repeats: int
) -> tuple[Path, Measurement]:
    measurement = _measure(
        [str(python), "-m", "booz_xform_jax", input_file.name, "F"],
        cwd=case_dir,
        python=python,
        repeats=repeats,
        env_overrides=_pythonpath_env(),
    )
    out = case_dir / f"boozmn_{case.case_id}.nc"
    if not out.exists():
        raise FileNotFoundError(f"Missing JAX output {out}")
    jax_copy = case_dir / f"boozmn_{case.case_id}_jax.nc"
    shutil.copy2(out, jax_copy)
    return jax_copy, measurement


def _read_boozmn(path: Path) -> dict[str, np.ndarray | int | float | bool]:
    with netCDF4.Dataset(str(path)) as ds:
        jlist = np.asarray(ds.variables["jlist"][:], dtype=int)
        bmnc = np.asarray(ds.variables["bmnc_b"][:])
        if bmnc.ndim == 2 and bmnc.shape[0] == jlist.size:
            bmnc = bmnc.T
        out: dict[str, np.ndarray | int | float | bool] = {
            "lasym": bool(np.asarray(ds.variables["lasym__logical__"][...]).item()) if "lasym__logical__" in ds.variables else False,
            "nfp": int(np.asarray(ds.variables["nfp_b"][...]).item()) if "nfp_b" in ds.variables else 1,
            "ns_b": int(jlist.size),
            "bmnc_b": bmnc,
            "ixm_b": np.asarray(ds.variables["ixm_b"][:], dtype=int),
            "ixn_b": np.asarray(ds.variables["ixn_b"][:], dtype=int),
            "iota_b": np.asarray(ds.variables["iota_b"][:]),
            "jlist": jlist,
        }
        if "bmns_b" in ds.variables:
            bmns = np.asarray(ds.variables["bmns_b"][:])
            if bmns.ndim == 2 and bmns.shape[0] == jlist.size:
                bmns = bmns.T
            out["bmns_b"] = bmns
    return out


def _surface_modb(data: dict[str, np.ndarray | int | float | bool], *, js: int, ntheta: int = 100, nphi: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi / int(data["nfp"]), nphi)
    phi_g, theta_g = np.meshgrid(phi, theta)
    modb = np.zeros_like(theta_g)
    bmnc = np.asarray(data["bmnc_b"])
    bmns = np.asarray(data.get("bmns_b", np.zeros_like(bmnc)))
    for jmn, (m, n) in enumerate(zip(np.asarray(data["ixm_b"]), np.asarray(data["ixn_b"]), strict=False)):
        angle = int(m) * theta_g - int(n) * phi_g
        modb += bmnc[jmn, js] * np.cos(angle) + bmns[jmn, js] * np.sin(angle)
    return theta_g, phi_g, modb


def _normalized_radius(data: dict[str, np.ndarray | int | float | bool]) -> np.ndarray:
    iota = np.asarray(data["iota_b"], dtype=float)
    if iota.size <= 1:
        return np.zeros((0,), dtype=float)
    idx = np.arange(1, iota.size, dtype=float)
    denom = max(float(iota.size - 1), 1.0)
    return np.sqrt(np.maximum(idx / denom, 0.0))


def _selected_surface_radius(data: dict[str, np.ndarray | int | float | bool]) -> np.ndarray:
    jlist = np.asarray(data["jlist"], dtype=float)
    if jlist.size == 0:
        return np.zeros((0,), dtype=float)
    denom = max(float(np.asarray(data["iota_b"]).size - 1), 1.0)
    return np.sqrt(np.maximum((jlist - 1.0) / denom, 0.0))


def _assert_comparable(case: Case, ref_data, jax_data) -> None:
    """Refuse to publish a comparison of two different calculations."""
    for key in ("jlist", "ixm_b", "ixn_b"):
        ref = np.asarray(ref_data[key], dtype=int)
        jax = np.asarray(jax_data[key], dtype=int)
        if ref.shape != jax.shape or not np.array_equal(ref, jax):
            raise RuntimeError(
                f"{case.case_id}: the reference and booz_xform_jax did not compute "
                f"the same {key} ({ref.tolist()} vs {jax.tolist()}), so their "
                "spectra are not comparable."
            )


def _profile_metrics(ref_data, jax_data) -> dict[str, float]:
    bmnc_ref = np.asarray(ref_data["bmnc_b"])
    bmnc_jax = np.asarray(jax_data["bmnc_b"])
    iota_ref = np.asarray(ref_data["iota_b"])[1:]
    iota_jax = np.asarray(jax_data["iota_b"])[1:]
    b00_ref = bmnc_ref[0]
    b00_jax = bmnc_jax[0]
    bmns_ref = np.asarray(ref_data.get("bmns_b", np.zeros_like(bmnc_ref)))
    bmns_jax = np.asarray(jax_data.get("bmns_b", np.zeros_like(bmnc_jax)))
    return {
        "bmn_rel_l2": float(np.linalg.norm(np.stack((bmnc_jax - bmnc_ref, bmns_jax - bmns_ref)))
                            / np.linalg.norm(np.stack((bmnc_ref, bmns_ref)))),
        "iota_rel_l2": float(np.linalg.norm(iota_jax - iota_ref) / max(np.linalg.norm(iota_ref), 1e-30)),
        "b00_rel_l2": float(np.linalg.norm(b00_jax - b00_ref) / max(np.linalg.norm(b00_ref), 1e-30)),
        "bmnc_rel_l2": float(np.linalg.norm(bmnc_jax - bmnc_ref) / max(np.linalg.norm(bmnc_ref), 1e-30)),
    }


def _paired_bars(
    rows: list[dict[str, object]],
    *,
    ref_key: str,
    jax_key: str,
    scale: float,
    unit: str,
    xlabel: str,
    title: str,
    outpath: Path,
) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator

    labels = [_DISPLAY.get(str(row["case_id"]), str(row["case_id"])) for row in rows]
    ref = np.asarray([float(row[ref_key]) / scale for row in rows])
    jax = np.asarray([float(row[jax_key]) / scale for row in rows])
    y = np.arange(len(labels), dtype=float)
    h = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 3.6), constrained_layout=True)
    ax.barh(y - h / 2, ref, height=h, color=_C_REF, label=_REF_LABEL)
    ax.barh(y + h / 2, jax, height=h, color=_C_JAX, label=_JAX_LABEL)
    for values, offset in ((ref, -h / 2), (jax, h / 2)):
        for value, pos in zip(values, y + offset, strict=True):
            ax.annotate(f"{value:.3g} {unit}", (value, pos), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    lo = float(min(ref.min(), jax.min()))
    hi = float(max(ref.max(), jax.max()))
    ax.set_xlim(10 ** np.floor(np.log10(lo)), hi * 4.0)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", which="major", alpha=0.25)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="outside lower center", ncol=2)
    _save(fig, outpath)


def _plot_runtimes(rows: list[dict[str, object]], *, outpath: Path, subtitle: str) -> None:
    _paired_bars(rows, ref_key="reference_wall_s", jax_key="jax_wall_s", scale=1.0, unit="s",
                 xlabel=f"wall-clock time per run [s], log scale ({subtitle})",
                 title="Runtime, including process startup and file I/O", outpath=outpath)


def _plot_memory(rows: list[dict[str, object]], *, outpath: Path, subtitle: str) -> None:
    _paired_bars(rows, ref_key="reference_peak_rss_bytes", jax_key="jax_peak_rss_bytes",
                 scale=1024.0 * 1024.0, unit="MiB",
                 xlabel=f"peak resident memory [MiB], log scale ({subtitle})",
                 title="Peak process memory", outpath=outpath)


def _plot_hero(wout: Path, outpath: Path) -> None:
    """Outer surface coloured by |B| in 3D and in Boozer angles."""
    sys.path.insert(0, str(ROOT / "src"))
    from booz_xform_jax import Booz_xform

    bx = Booz_xform()
    bx.read_wout(str(wout))
    bx.mboz, bx.nboz = 24, 24
    bx.register_surfaces([bx.ns_in - 1])
    bx.run()
    theta = np.linspace(0, 2 * np.pi, 120)
    phi = np.linspace(0, 2 * np.pi, 360)
    ph, th = np.meshgrid(phi, theta)
    R, Z, B = (np.zeros_like(th) for _ in range(3))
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
    fig = plt.figure(figsize=(10.0, 3.7))
    ax = fig.add_axes([-0.1, -0.3, 0.72, 1.6], projection="3d")
    ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(norm(B)), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((np.ptp(X), np.ptp(Y), np.ptp(Z)))
    ax.view_init(elev=35, azim=-60)
    ax.set_axis_off()
    ax2 = fig.add_axes([0.57, 0.17, 0.3, 0.72])
    nper = 2 * np.pi / bx.nfp
    sel = phi <= nper + 1e-12
    ax2.contourf(ph[:, sel], th[:, sel], B[:, sel], levels=24, cmap="viridis", norm=norm)
    # In Boozer angles field lines are straight: theta_B = theta_0 + iota phi_B.
    for t0 in np.linspace(0, 2 * np.pi, 9):
        t = t0 + iota * phi[sel]
        t = np.where(np.diff(np.mod(t, 2 * np.pi), prepend=0) < -1, np.nan, np.mod(t, 2 * np.pi))
        ax2.plot(phi[sel], t, color="white", lw=1.0)
    ax2.set_xlim(0, nper)
    ax2.set_ylim(0, 2 * np.pi)
    ax2.set_xlabel(r"Boozer toroidal angle $\varphi_B$")
    ax2.set_ylabel(r"Boozer poloidal angle $\theta_B$")
    ax2.set_title("|B| and field lines in Boozer angles", fontsize=10)
    cax = fig.add_axes([0.89, 0.17, 0.012, 0.72])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax, label="|B| [T]")
    _save(fig, outpath)


def _default_cases() -> list[Case]:
    return [
        Case("circular_tokamak", ROOT / "tests" / "test_files" / "wout_circular_tokamak.nc", mboz=24, nboz=24),
        Case("up_down_asymmetric_tokamak", ROOT / "tests" / "test_files" / "wout_up_down_asymmetric_tokamak.nc", mboz=24, nboz=24),
        Case("li383_1.4m", ROOT / "tests" / "test_files" / "wout_li383_1.4m.nc", mboz=24, nboz=24),
        Case("LandremanSenguptaPlunk_section5p3", ROOT / "tests" / "test_files" / "wout_LandremanSenguptaPlunk_section5p3.nc", mboz=24, nboz=24),
    ]


def _markdown_table(rows: list[dict[str, object]]) -> str:
    """Render the rows as the README publishes them."""
    mib = 1024.0 * 1024.0
    lines = [
        "| Equilibrium | Surfaces | Relative L2 error in cosine and sine spectra | Fortran | JAX | Memory, Fortran | Memory, JAX |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {_DISPLAY.get(str(row['case_id']), row['case_id'])} | {len(_default_surface_jlist(int(row['ns'])))} "
            f"| {float(row['bmn_rel_l2']):.1e} | {float(row['reference_wall_s']):.2f} s | {float(row['jax_wall_s']):.2f} s "
            f"| {float(row['reference_peak_rss_bytes']) / mib:.0f} MiB | {float(row['jax_peak_rss_bytes']) / mib:.0f} MiB |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference-bin",
        type=Path,
        default=_default_reference_bin(),
        help=(
            "Reference xbooz_xform binary. Defaults to the "
            f"{REFERENCE_BIN_ENV} environment variable, then to xbooz_xform on PATH."
        ),
    )
    p.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Interpreter used to run booz_xform_jax (defaults to the current one).",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed repeats per program; the fastest run is published.",
    )
    p.add_argument("--workdir", type=Path, default=ROOT / "outputs" / "readme_compare")
    p.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "docs",
        help="Where the README figures are written (the README points at docs/).",
    )
    p.add_argument(
        "--asset-dir",
        type=Path,
        default=ROOT / "README_assets",
        help="Where the top figure is written.",
    )
    args = p.parse_args()

    if args.reference_bin is None:
        raise SystemExit(
            "No reference xbooz_xform found. Pass --reference-bin, set "
            f"{REFERENCE_BIN_ENV}, or put xbooz_xform on PATH."
        )
    ref_bin = args.reference_bin.expanduser().resolve()
    if not ref_bin.exists():
        raise FileNotFoundError(f"Reference xbooz_xform not found: {ref_bin}")
    # Deliberately not resolve()d: a virtualenv interpreter is a symlink to the
    # base installation, and following it loses the environment's packages.
    python = args.python.expanduser()
    workdir = args.workdir.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    asset_dir = args.asset_dir.expanduser().resolve()
    for directory in (workdir, outdir, asset_dir):
        directory.mkdir(parents=True, exist_ok=True)

    dialect = _probe_reference(ref_bin, python=python, workdir=workdir)
    print(
        f"Reference dialect: argv {list(dialect.extra_argv)!r}, "
        f"booz_in surface numbers are jlist minus {dialect.jlist_offset}"
    )

    overhead = _measure_import_overhead(python=python, repeats=args.repeats)
    print(f"booz_xform_jax import overhead: {overhead.wall_s:.2f} s")

    rows: list[dict[str, object]] = []

    for case in _default_cases():
        case_dir, input_jax, input_ref = _materialize_case(
            case, workdir=workdir, dialect=dialect
        )
        ref_path, ref_measurement = _run_reference(
            case, case_dir=case_dir, input_file=input_ref, ref_bin=ref_bin,
            python=python, repeats=args.repeats, dialect=dialect,
        )
        jax_path, jax_measurement = _run_jax(
            case, case_dir=case_dir, input_file=input_jax,
            python=python, repeats=args.repeats,
        )
        ref_data = _read_boozmn(ref_path)
        jax_data = _read_boozmn(jax_path)
        _assert_comparable(case, ref_data, jax_data)
        metrics = _profile_metrics(ref_data, jax_data)
        rows.append(
            {
                "case_id": case.case_id,
                "ns": _wout_ns(case.wout_path),
                "mboz": int(case.mboz),
                "nboz": _effective_nboz(case),
                "reference_wall_s": ref_measurement.wall_s,
                "jax_wall_s": jax_measurement.wall_s,
                "reference_peak_rss_bytes": ref_measurement.peak_rss_bytes,
                "jax_peak_rss_bytes": jax_measurement.peak_rss_bytes,
                **metrics,
            }
        )
        print(
            f"{case.case_id}: reference {ref_measurement.wall_s:.2f} s, "
            f"booz_xform_jax {jax_measurement.wall_s:.2f} s, "
            f"bmnc relative L2 {metrics['bmnc_rel_l2']:.2e}"
        )

    platform = _cpu_name()
    subtitle = f"{platform}, best of {args.repeats}"
    figures = [outdir / "comparison_runtime.webp", outdir / "comparison_memory.webp"]
    _plot_runtimes(rows, outpath=figures[0], subtitle=subtitle)
    _plot_memory(rows, outpath=figures[1], subtitle=platform)
    cases = {case.case_id: case for case in _default_cases()}
    figures.append(asset_dir / "readme_hero.webp")
    _plot_hero(cases[_HERO_CASE].wout_path, figures[-1])

    print()
    print(f"{platform}, Python startup and import {overhead.wall_s:.2f} s")
    print(_markdown_table(rows))
    print()
    for figure in figures:
        print(f"Wrote {figure}")


def _cpu_name() -> str:
    """CPU model for the figure labels, without hostnames or paths."""
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"{os.uname().sysname} {os.uname().machine}"

if __name__ == "__main__":
    main()
