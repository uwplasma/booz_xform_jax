Numerics And Performance
========================

Numerical Strategy
------------------

The implementation keeps the BOOZ_XFORM algorithm structure but replaces most
inner loops with vectorized JAX operations:

- trigonometric tables are precomputed on VMEC and Boozer grids,
- Fourier synthesis uses ``jax.numpy.einsum`` contractions,
- the expensive per-mode integrals are evaluated in batched array kernels,
- the high-level functional API keeps surface-major arrays so users can apply
  ``jax.jit`` or larger end-to-end transforms.

Precision
---------

The package enables JAX 64-bit mode during import so the default numerical
behavior matches the double-precision assumptions of the original BOOZ_XFORM
codes and the bundled regression tests.

Grid Construction
-----------------

For a requested transform resolution ``(mboz, nboz)``, the code constructs
BOOZ_XFORM-style angular grids with ``m_quad = max(mboz, m_vmec, mean)`` and
``n_quad = max(nboz, n_vmec, mean)``, where ``m_vmec`` and ``n_vmec`` are the
largest poloidal and toroidal (per field period) mode numbers of the VMEC
spectra, Nyquist spectra included, and ``mean`` is ``(mboz + nboz + 1) // 2``.
Without toroidal modes ``n_quad`` is 0:

- ``ntheta_full = 2 * (2 * m_quad + 1)``,
- ``nzeta_full = 2 * (2 * n_quad + 1)`` when ``n_quad > 0``, else 1,
- a reduced poloidal half-grid is used for symmetric cases,
- the toroidal angle spacing includes the VMEC field periodicity ``nfp``.

These conventions are implemented in
:func:`booz_xform_jax.jax_api.prepare_booz_xform_constants`.

Differences from the C++ and Fortran booz_xform
-----------------------------------------------

Three results differ from those of the C++ booz_xform on standard VMEC input.
Each follows from the Boozer-coordinate definitions and is checked in
``tests/test_vmec_inputs.py``. A fourth applies only to a non-uniform
``s_in``: the m = 1 axis extrapolation uses the actual mesh spacing, where
the C++ weights 1.5 and -0.5 hold for a uniform mesh.

Quadrature below the VMEC orders. The C++ and Fortran codes size the grid
from ``mboz`` and ``nboz`` alone (``nzeta = 1`` when ``nboz = 0``). When
``mboz`` or ``nboz`` is below the VMEC orders, that grid aliases the VMEC
fields, and the low-order Boozer modes carry the aliasing error.
booz_xform_jax raises the grid to the VMEC orders. With ``mboz >= m_vmec``,
``nboz >= n_vmec`` and ``mboz`` equal to ``nboz`` the grid is the same, and
every output array is bit-identical to the one from the C++ grid sizing.
Maximum absolute error of ``bmnc_b`` over all surfaces against a converged run (``mboz, nboz = 60, 36``
or more, converged to 2e-14):

========================================  ============  ===============  ===============
Equilibrium (VMEC orders m, n)            mboz, nboz    C++ booz_xform   booz_xform_jax
========================================  ============  ===============  ===============
li383 (8, 5)                              4, 4          3.3e-4           8.3e-9
li383 (8, 5)                              6, 3          6.3e-5           2.3e-8
li383 (8, 5)                              12, 0         2.4e-1           6.1e-10
Landreman-Sengupta-Plunk, lasym (9, 8)    4, 4          3.1e-7           2.7e-15
Landreman-Sengupta-Plunk, lasym (9, 8)    12, 0         4.3e-2           1.6e-15
Up-down asymmetric tokamak (11, 0)        4, 0          2.7e-4           2.7e-15
Circular tokamak (11, 0)                  4, 0          5.9e-6           3.7e-15
========================================  ============  ===============  ===============

On li383, ``bmnc_b`` has a maximum of 1.7 T, so 3.3e-4 is a relative error
of 1.9e-4. The larger grid costs time: ``run()`` on li383 with
``mboz = nboz = 4`` takes 6 ms instead of 4 ms.

Quadrature for unequal ``mboz`` and ``nboz``. The Boozer kernel also varies in
zeta through ``theta_B``, the faster the larger m is, so a zeta grid sized from
a much smaller ``nboz`` aliases the high-m modes. booz_xform_jax raises both
orders to the mean of the two numbers; the C++ and Fortran codes do not, and
results differ from theirs by that aliasing error. On li383 with
``mboz, nboz = 32, 5`` the maximum absolute error of ``bmnc_b`` over all
surfaces is 2.0e-5 T with the smaller grid and 1.9e-14 T here. The transform
takes 2 to 4 times longer when ``mboz`` is 3 or more times ``nboz``.

``phip_b``. booz_xform_jax sets ``phip_b`` to the VMEC half-mesh ``phips``,
which is ``signgs * dphi/ds / (2 pi)`` and is the value the Fortran
BOOZ_XFORM writes. The C++ code uses ``-phipf / (2 pi)`` at the full-mesh
points, which assumes ``signgs = -1`` and a toroidal flux linear in s. On
the bundled wouts the two are bit-identical. With ``signgs = +1`` the C++
sign is opposite. With ``phi = s/2 + s^2/2`` on 49 surfaces the C++ value is
2.0% off. A wout without ``phips`` falls back to ``signgs * phipf / (2 pi)``
at the full-mesh points, as in the C++ code.

Separable Fourier Projection
----------------------------

The projection onto Boozer modes evaluates phases at the mapped angles
``(theta_B, zeta_B)``. Because each phase factors into a ``theta_B``-only and
a ``zeta_B``-only table, the code contracts the zeta factor into the fields
first and never materializes a ``(points x mn_boz)`` phase tensor; every
intermediate stays at ``(points x (nboz + 1) x fields)``. This is an exact
reorganization of the dense point-by-mode contraction, and the test suite
checks values and JVP/VJP derivatives against a dense reference to
double-rounding tolerances on bundled symmetric and asymmetric cases.

A uniform-grid FFT cannot replace this projection: the mapped angles vary
from grid point to grid point (by several grid spacings across a surface),
so the quadrature nodes are not equispaced in the Boozer angles. The input
synthesis stage runs on the uniform VMEC-angle tensor grid, where an FFT
would be exact, but that stage is bounded by the (small, fixed) VMEC
spectrum and is not a bottleneck.

JIT Compilation And Differentiation
-----------------------------------

The high-level :meth:`booz_xform_jax.Booz_xform.run` path is intentionally
close to the original object-oriented interface. The lower-level
:func:`booz_xform_jax.jax_api.booz_xform_jax_impl` path is designed for:

- explicit ``jax.jit`` compilation,
- integration into larger differentiable pipelines,
- surface-major batched transforms,
- reuse of precomputed static constants and grids.

The differentiable path uses finite, masked denominators when forming the
auxiliary ``w`` spectrum from covariant field components. This preserves the
BOOZ_XFORM ``m=n=0`` convention while keeping gradients finite through
``bsubumnc`` and related spectra.

The constants and grids from ``prepare_booz_xform_constants`` (mode lists,
grid sizes) are static under ``jax.jit``: a new value recompiles. The VMEC
spectra, the Boozer currents and iota are traced inputs and carry derivatives.
Use ``jax.grad`` or ``jax.value_and_grad`` for a scalar objective. For a map
from many inputs to many spectra, ``jax.jvp``, ``jax.vjp`` or
``jax.linearize`` give the products without forming the dense Jacobian that
``jax.jacfwd`` and ``jax.jacrev`` build.

This split keeps the legacy interface readable while preserving a fully JAX
native path for advanced workflows.

Surface Resolution Guidance
---------------------------

As in legacy BOOZ_XFORM, under-resolving the transform is a common source of
aliasing and poor recovery of high-order Boozer harmonics. In practice:

- stellarators generally need higher ``mboz`` and ``nboz`` than the VMEC
  equilibrium itself,
- the STELLOPT documentation recommends roughly 5-6x more poloidal harmonics
  and 2-3x more toroidal harmonics than the underlying VMEC resolution,
- outer surfaces and strongly shaped configurations often require the highest
  transform resolution.

When ``mboz`` and ``nboz`` are not set, ``run`` and ``run_jax`` use
``4 * mpol`` and ``3 * ntor``, or ``6 * mpol`` and 0 when ``ntor = 0``. The C++
booz_xform uses ``6 * mpol`` and ``2 * ntor - 1``. The largest sum of omitted
\|B\| harmonics over the plasma, at nearly the same cost:

==============================  ==================  =========  ===========  ============
Equilibrium                     Default of          Modes      mboz, nboz   Omitted, T
==============================  ==================  =========  ===========  ============
li383                           C++ booz_xform      1017       54, 9        5.4e-4
li383                           booz_xform_jax      1101       36, 15       1.2e-5
Landreman-Sengupta-Plunk        C++ booz_xform      817        36, 11       9.5e-5
Landreman-Sengupta-Plunk        booz_xform_jax      870        24, 18       1.3e-6
==============================  ==================  =========  ===========  ============

The STELLOPT ratios above are larger in the poloidal direction; on these two
equilibria the omitted toroidal harmonics set the error. Check convergence for
``ntor`` of 1 or 2, where the default has fewer poloidal modes and few toroidal
ones. The command line keeps the BOOZ_XFORM minimum of ``6 * mpol`` and
``2 * ntor - 1``.

Plotting And Diagnostics
------------------------

The :mod:`booz_xform_jax.plots` module provides quick-look tools:

- ``surfplot``: evaluate :math:`|B|` on a Boozer-angle grid,
- ``symplot``: visualize symmetry diagnostics,
- ``modeplot``: track dominant Fourier modes,
- ``wireplot``: 3D-style geometric views.

These are useful for verifying convergence with respect to both surface choice
and Boozer harmonic truncation.

Platform Considerations
-----------------------

The package itself is pure Python. Practical portability is therefore mostly
determined by wheel availability for the dependencies:

- JAX and ``jaxlib`` determine the available accelerator backends,
- ``netCDF4`` provides the preferred reader and writer for NetCDF files,
- ``scipy`` is retained as a fallback NetCDF3 reader/writer path.

The project CI validates Linux on Python 3.10, 3.11, and 3.12. See the release
notes or CI badges for the exact tested combinations once publishing is set up.


Magnetic objectives
-------------------

Call ``booz_xform_jax_impl(..., magnetic_only=True)`` when an objective needs
only ``bmnc_b`` and ``bmns_b``. The result retains mode, surface, iota and
Boozer-current metadata; geometry and Jacobian spectrum keys are omitted.
Treat ``magnetic_only`` as static when passing it directly through ``jax.jit``.
The default still returns every spectrum using the original contractions.

For this opt-in path, long CUDA quadrature reductions use partial sums over
at most 512 points per block. This improves GPU occupancy without changing
quadrature nodes, Fourier modes or normalization. Floating-point summation
order can differ. CPU, short reductions and large mode matrices keep direct
contractions. Forward and reverse differentiation follow the same formulas;
resolution-convergence checks remain necessary for either execution path.

CPU, GPU and multi-device defaults
----------------------------------

booz_xform_jax enables float64 at import and runs one transform on JAX's default device: one GPU when a CUDA ``jaxlib`` is installed, else the CPU. It does not split work across devices or set a persistent compilation cache.

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Change it when
   * - ``JAX_PLATFORMS=cpu``
     - GPU when a CUDA ``jaxlib`` is installed
     - One-off transforms, where the compile dominates; the README lists first and warm calls
   * - ``surface_chunk``, ``memory_budget_bytes``
     - ``"auto"``: all surfaces in one batch
     - Memory runs out: set a budget or chunk
   * - ``trig_f32``
     - float64 tables
     - Memory is tight and you have checked accuracy
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - JAX preallocates most GPU memory
     - Several processes share one GPU
   * - ``JAX_COMPILATION_CACHE_DIR``
     - no persistent cache
     - You rerun in new processes
