# booz_xform_jax

[![PyPI](https://img.shields.io/pypi/v/booz_xform_jax.svg)](https://pypi.org/project/booz_xform_jax/)
[![Tests](https://github.com/uwplasma/booz_xform_jax/actions/workflows/ci.yml/badge.svg)](https://github.com/uwplasma/booz_xform_jax/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/booz_xform_jax.svg)](https://pypi.org/project/booz_xform_jax/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Boozer coordinate transforms for VMEC and VMEX equilibria, with differentiable JAX kernels and legacy BOOZ_XFORM input and output files.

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

```python
from booz_xform_jax import Booz_xform

bx = Booz_xform()
bx.read_wout("wout_mycase.nc", flux=True)
bx.register_surfaces([0.25, 0.5, 0.75])
bx.run()
bx.write_boozmn("boozmn_mycase.nc")
```

Use `bx.run_jax()` or the [functional API](docs/api.rst) for compiled transforms and `jax.grad`, `jax.jvp` and `jax.vmap`. [Examples](docs/examples.rst) cover geometry, resolution scans and optimization.

## Capabilities

| Feature | BOOZ_XFORM (Fortran) | booz_xform_jax |
|---|:---:|:---:|
| CPU | ✅ | ✅ |
| GPU | ❌ | ✅ |
| Automatic differentiation | ❌ | ✅ |
| Stellarator symmetric geometry | ✅ | ✅ |
| Nonstellarator symmetric geometry, including sine spectra | ✅ | ✅ |
| Legacy control files and NetCDF `boozmn` output | ✅ | ✅ |

## Accuracy and speed

Matched CLI transforms agree with STELLOPT BOOZ_XFORM to double precision, including nonzero sine coefficients. Times below include process startup and file I/O: Apple M2 CPU, float64, fastest of three fresh processes, compilation cache disabled.

![Boozer transform runtime](docs/comparison_runtime.png)

| Equilibrium | Surfaces | Relative L2 error in cosine and sine spectra | Fortran | JAX |
|---|---:|---:|---:|---:|
| Circular tokamak | 3 | 4.8e-15 | 0.10 s | 0.82 s |
| Up/down asymmetric tokamak | 3 | 1.0e-14 | 0.10 s | 0.82 s |
| li383 | 4 | 4.9e-15 | 1.16 s | 0.91 s |
| Landreman–Sengupta–Plunk | 4 | 5.7e-15 | 1.72 s | 0.95 s |

Fortran is faster on the small tokamak cases; JAX is faster on these stellarator cases. JAX process startup takes 0.71 s; full-process peak memory is 224–514 MiB versus 12–71 MiB for Fortran. [Measurements](README_assets/readme_compare_metrics.json) include resolution and memory; [the memory plot](docs/comparison_memory.png) shows all four cases.

Compiled Python transforms amortize their first-call cost:

| li383, 48 surfaces, `mboz=nboz=16` | First call | Warm call |
|---|---:|---:|
| JAX, x86-64 CPU | 0.446 s | 0.0830 s |
| JAX, RTX A4000 GPU | 0.728 s | 0.00629 s |

These synchronized kernel measurements use JAX 0.9.2 and exclude setup and file I/O. [CPU](profiles/matrix_separable_cpu.json) and [GPU](profiles/matrix_separable_gpu.json) records include derivative timings and source revisions.

Reproduce the CLI comparison with a STELLOPT `xbooz_xform` executable on `PATH`:

```bash
python tools/readme_compare.py --repeats 3
```

## Documentation

[Quickstart](docs/quickstart.rst) · [Theory](docs/theory.rst) · [Inputs and outputs](docs/inputs_outputs.rst) · [Numerics](docs/numerics.rst) · [STELLOPT compatibility](docs/stellopt_compatibility.rst) · [API](docs/api.rst)

## HPC and multi-device execution

With `BoozerConfig(..., devices=tuple(jax.local_devices()))` and at least as many
flux surfaces as devices, `booz_xform_jax_impl` shards independent surfaces across
those devices via `jax.shard_map` and executes checkpointed surface chunks on each
shard. The default `devices=()` keeps the transform on the device of its inputs,
so it composes with a caller's `jit` on one device; a pinned `jax_default_device`
also keeps one device. Pass `tuple(jax.devices())` for every device of a
`jax.distributed` run.

Key parameters and settings:
- **`BoozerConfig(mboz=..., nboz=..., surface_chunk=8, memory_budget_bytes=None, trig_f32=False, devices=())`:**
  set `surface_chunk` (e.g., `8`–`16`) or `memory_budget_bytes` to bound
  reverse-mode AD memory per device; `trig_f32=True` halves trig-table VRAM when
  checked for accuracy.
- **`magnetic_only=True`:** pass as a static argument to `booz_xform_jax_impl`
  when only `bmnc_b`/`bmns_b` are needed (e.g., quasisymmetry objectives).
- **Hoist constants:** call `prepare_booz_xform_constants(...)` once outside
  `jax.jit` and optimization loops.
- **Multi-core CPUs:** XLA uses host threads by default; expose multiple
  logical CPU devices with `XLA_FLAGS="--xla_force_host_platform_device_count=4"`.
- **Multi-node GPUs (Slurm / NERSC Perlmutter):** call
  `jax.distributed.initialize()` before
  any JAX call, promote host inputs to global arrays
  (`jax.make_array_from_process_local_data`), and launch one rank per GPU with
  the interconnect NCCL plugin:

```bash
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none \
  shifter --module=gpu,nccl-cu13-plugin --image=nvcr.io/nvidia/jax:26.10-py3 \
  python3 run_boozer_opt.py
```

## Citation and license

Cite the Boozer-coordinate and BOOZ_XFORM literature in [the bibliography](docs/citations.rst), together with this repository. Licensed under [MIT](LICENSE).
