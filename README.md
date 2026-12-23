# booz_xform_jax

[![PyPI](https://img.shields.io/pypi/v/booz_xform_jax.svg)](https://pypi.org/project/booz_xform_jax/)
[![Tests](https://github.com/uwplasma/booz_xform_jax/actions/workflows/ci.yml/badge.svg)](https://github.com/uwplasma/booz_xform_jax/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/booz_xform_jax.svg)](https://pypi.org/project/booz_xform_jax/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Boozer coordinate transforms for VMEC and VMEX equilibria, with differentiable JAX kernels and legacy BOOZ_XFORM input and output files.

![Outer flux surface of the Landreman–Sengupta–Plunk stellarator coloured by |B|, and the same |B| in Boozer angles with straight field lines](README_assets/readme_hero.webp)

*Left: the outer flux surface of the bundled Landreman–Sengupta–Plunk equilibrium, coloured by |B|. Right: the same |B| over one field period in Boozer angles, where field lines (white) are straight.*

In Boozer coordinates, magnetic field lines are straight and |B| is a short Fourier series in the poloidal and toroidal angles. Stellarator optimization uses these spectra to measure quasisymmetry, omnigeneity and transport. `booz_xform_jax` reads an equilibrium, computes the Boozer angles on each surface, and returns the Boozer spectra of |B|, R, Z, the angle shift and the Jacobian. It follows the algorithm of the STELLOPT Fortran [BOOZ_XFORM](https://github.com/PrincetonUniversity/STELLOPT/tree/develop/BOOZ_XFORM) and the [Hidden Symmetries C++ version](https://github.com/hiddenSymmetries/booz_xform), written in JAX so the transform runs on CPU and GPU and can be differentiated.

## Installation

```bash
pip install booz_xform_jax
```

For NVIDIA GPUs, install [JAX with CUDA support](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu) in the same environment. For development, use `pip install -e .[dev]` in a clone.

## Quick start

Use a STELLOPT control file with `booz_xform_jax`, `xbooz_xform_jax` or `xbooz_xform`:

```bash
booz_xform_jax in_booz.mycase F
```

`F` suppresses routine CLI output. As in STELLOPT, an input without `jlist` still prints a notice that all non-axis surfaces will be transformed.

```python
from booz_xform_jax import Booz_xform

bx = Booz_xform()
bx.read_wout("wout_mycase.nc", flux=True)
bx.register_surfaces([0.25, 0.5, 0.75])
bx.run()
bx.write_boozmn("boozmn_mycase.nc")
```

`register_surfaces` takes values of the normalized toroidal flux s, or integer surface indices. Unless `bx.mboz` and `bx.nboz` are set, the transform uses `4 * mpol` poloidal and `3 * ntor` toroidal Boozer modes (`6 * mpol` and 0 when `ntor = 0`). The C++ booz_xform uses `6 * mpol` and `2 * ntor - 1`; set these to reproduce its mode list. The repository has sample equilibria in `tests/test_files`, for example `wout_li383_1.4m.nc`. The Python workflow runs quietly by default. Use `Booz_xform(verbose=1)` for I/O details, the selected surface indices, and per-surface accuracy diagnostics.

Use `bx.run_jax()` or the [functional API](docs/api.rst) for compiled transforms and `jax.grad`, `jax.jvp` and `jax.vmap`. `run_jax` differentiates with respect to the spectra stored on `bx` (`rmnc`, `lmns`, `bmnc`, `iota`, ...). `read_wout` and `read_wout_data` convert on the host; to differentiate from VMEC output arrays held in memory, pass them through `vmec_half_mesh` to the functional API. [Examples](docs/examples.rst) cover geometry, resolution scans and optimization.

## Plots

`booz_xform_jax.plots` draws the standard BOOZ_XFORM figures from a `Booz_xform` object or a `boozmn` file:

```python
from booz_xform_jax import plots

plots.surfplot(bx, js=0)              # |B| on one surface in Boozer angles
plots.symplot(bx, max_m=20, max_n=20) # |B| harmonics versus radius, grouped by symmetry
plots.modeplot(bx, nmodes=10)         # largest |B| harmonics versus radius
plots.wireplot(bx, js=-1)             # 3D curves of constant Boozer angles
```

## How it works

For each selected surface, the transform

1. evaluates R, Z, the VMEC angle shift λ and |B| on a grid in VMEC angles;
2. builds the Boozer angle shift ν from the covariant field components, so that θ_B = θ + λ + ι ν and ζ_B = ζ + ν;
3. projects |B|, R, Z, ν and the Jacobian onto Boozer Fourier modes up to `mboz` and `nboz`;
4. returns the Boozer currents I and G from the m = n = 0 field components.

The mode tables and trigonometric grids are built once and reused across surfaces, and the projections are batched matrix products. [Theory](docs/theory.rst) and [Numerics](docs/numerics.rst) give the equations.

## Capabilities

| Feature | BOOZ_XFORM (Fortran) | booz_xform_jax |
|---|:---:|:---:|
| CPU | Yes | Yes |
| GPU | No | Yes |
| Automatic differentiation | No | Yes |
| Stellarator symmetric geometry | Yes | Yes |
| Nonstellarator symmetric geometry, including sine spectra | Yes | Yes |
| Legacy control files and NetCDF `boozmn` output | Yes | Yes |

## Accuracy and speed

Matched CLI transforms agree with STELLOPT BOOZ_XFORM to double precision, including nonzero sine coefficients. Times below include process startup and file I/O: Apple M2 CPU, float64, fastest of three fresh processes, compilation cache disabled.

With `mboz` or `nboz` below the VMEC mode orders, booz_xform_jax integrates on a grid at the VMEC orders and the C++ and Fortran codes do not, so results differ from theirs by the aliasing error of the smaller grid (3.3e-4 T in `bmnc_b` for li383 at `mboz=nboz=4`, against 8.3e-9 T here). With `mboz` and `nboz` unequal, both grid orders are also at least their mean. `phip_b` is the VMEC half-mesh `phips`, as in the Fortran code, so it differs from the C++ value when `signgs=+1` or when the toroidal flux is not linear in s. [Numerics](docs/numerics.rst) lists these differences with measurements.

![Runtime of BOOZ_XFORM and booz_xform_jax on four equilibria](docs/comparison_runtime.webp)

| Equilibrium | Surfaces | Relative L2 error in cosine and sine spectra | Fortran, Apple M2, 2026-10-01 | JAX, Apple M2, 2026-10-01 |
|---|---:|---:|---:|---:|
| Circular tokamak | 3 | 4.8e-15 | 0.10 s | 0.82 s |
| Up/down asymmetric tokamak | 3 | 1.0e-14 | 0.10 s | 0.82 s |
| li383 | 4 | 4.9e-15 | 1.16 s | 0.91 s |
| Landreman–Sengupta–Plunk | 4 | 5.7e-15 | 1.72 s | 0.95 s |

Fortran is faster on the small tokamak cases; JAX is faster on these stellarator cases. JAX process startup takes 0.71 s; full-process peak memory is 224–514 MiB versus 12–71 MiB for Fortran. [The memory plot](docs/comparison_memory.webp) shows all four cases.

Compiled Python transforms amortize their first-call cost:

| li383, 48 surfaces, `mboz=nboz=16` | First call | Warm call |
|---|---:|---:|
| JAX, x86-64 CPU | 0.446 s | 0.0830 s |
| JAX, RTX A4000 GPU | 0.728 s | 0.00629 s |

These synchronized kernel measurements use JAX 0.9.2 and exclude setup and file I/O. [CPU](profiles/matrix_separable_cpu.json) and [GPU](profiles/matrix_separable_gpu.json) records include derivative timings and source revisions.

Rerun the comparison and redraw every README figure (about a minute) with a STELLOPT `xbooz_xform` executable on `PATH`:

```bash
python tools/readme_compare.py --repeats 3
```

## Examples

The scripts in [`examples/`](examples) run on the li383 equilibrium in `tests/test_files`:

| Script | What it shows |
|---|---|
| `example_li383_basic.py` | Transform a few surfaces, plot and write `boozmn` |
| `example_li383_wireframe.py` | 3D curves of constant Boozer angles |
| `example_li383_resolution_scan.py` | Spectrum convergence with `mboz` and `nboz` |
| `example_li383_jax_api_fast.py` | Compiled transform of all surfaces in one call |
| `example_li383_autodiff_opt.py` | Gradient-based reduction of the non-axisymmetric |B| harmonics |
| `example_li383_jacobian_sensitivity.py` | Matrix-free derivatives of Jacobian harmonics |
| `example_vmex_pipeline.py` | Solve an equilibrium with VMEX and transform it in memory |

## Testing and contributing

```bash
pip install -e .[test]
pytest
```

The tests compare spectra with reference `boozmn` files from BOOZ_XFORM, round-trip the NetCDF I/O, and run the compiled JAX path and its derivatives. Pull requests that change numerics should add or update a test.

## Documentation

[Quickstart](docs/quickstart.rst) · [Theory](docs/theory.rst) · [Inputs and outputs](docs/inputs_outputs.rst) · [Numerics](docs/numerics.rst) · [STELLOPT compatibility](docs/stellopt_compatibility.rst) · [API](docs/api.rst)

## Citation and license

Cite the Boozer-coordinate and BOOZ_XFORM literature in [the bibliography](docs/citations.rst), together with this repository. Licensed under [MIT](LICENSE).

This code builds on the BOOZ_XFORM codes in STELLOPT and Hidden Symmetries, and on VMEC.
