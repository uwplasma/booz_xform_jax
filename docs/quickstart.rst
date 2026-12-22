Quickstart
==========

Install directly from PyPI::

  pip install booz_xform_jax

For development, editable installs remain the recommended path::

  git clone https://github.com/uwplasma/booz_xform_jax
  cd booz_xform_jax
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -e .

The package depends on ``jax``, ``jaxlib``, ``numpy``, ``netCDF4``,
``scipy`` and ``matplotlib``. A normal ``pip install`` pulls
those in automatically, so the CLI and the NetCDF readers are ready after
installation.

Command-Line Workflow
---------------------

``booz_xform_jax`` understands the classic STELLOPT BOOZ_XFORM input-file
format::

  mboz nboz
  'mycase'
  10 20 30

Place this file next to a matching ``wout_mycase.nc`` file and run::

  booz_xform_jax in_booz.mycase F

Equivalent installed entry points are:

- ``booz_xform_jax``
- ``xbooz_xform``
- ``xbooz_xform_jax``
- ``python -m booz_xform_jax``

The optional ``F`` flag suppresses routine output. Like the legacy driver,
the CLI still prints a notice when the input omits ``jlist`` and it
transforms all non-axis surfaces.
The output is written as ``boozmn_mycase.nc`` in the current working directory.

If you are working from a source checkout, a bundled regression case can be run
immediately::

  booz_xform_jax tests/test_files/booz_in.circular_tokamak F

That command reads ``tests/test_files/wout_circular_tokamak.nc`` and produces
``boozmn_circular_tokamak.nc``.

Object-Oriented Python API
--------------------------

The high-level API mirrors the original BOOZ_XFORM class model:

.. code-block:: python

   from booz_xform_jax import Booz_xform

   bx = Booz_xform()
   bx.read_wout("wout_li383_1.4m.nc", flux=True)
   bx.mboz = 24
   bx.nboz = 12
   bx.register_surfaces([0.25, 0.5, 0.75])
   bx.run()
   bx.write_boozmn("boozmn_li383_1.4m.nc")

The Python workflow runs quietly by default. Use ``Booz_xform(verbose=1)``
to show I/O details, selected surface indices, and per-surface accuracy
diagnostics.

Key points:

- ``read_wout(..., flux=True)`` also loads optional radial profiles such as
  ``phip``, ``chi``, ``pres``, and ``phi`` when present.
- ``register_surfaces`` accepts either half-grid indices or normalized toroidal
  flux values in ``[0, 1]``. Integers are indices, not counts:
  ``register_surfaces(10)`` selects the single surface with index 10. To spread
  ``n`` surfaces over the plasma, pass flux values, e.g.
  ``bx.register_surfaces(np.linspace(0.0, 1.0, n))``.
- ``register_surfaces`` moves a flux value to the nearest VMEC half-mesh
  surface; ``bx.s_b`` holds the flux it used. ``at = bx.at_flux([0.25, 0.5])``
  returns a copy with surfaces at exactly those fluxes, for ``at.run()`` or
  ``at.run_jax()``. Arrays held in memory use ``interpolate_in_flux``.
- Call ``register_surfaces`` *after* loading the VMEC data; it validates the
  surfaces against the equilibrium and raises ``RuntimeError`` if no data has
  been read yet. Each call adds to the current selection, starting from the
  default of all half-grid surfaces (``compute_surfs is None``), so the first
  call narrows the transform to exactly the surfaces you register. Assigning
  ``bx.compute_surfs`` directly after loading works too, and matches the
  original BOOZ_XFORM API.
- ``run()`` stores the Boozer spectra on the object.
- ``write_boozmn()`` emits a NetCDF file compatible with the modern
  ``boozmn`` format.

Functional JAX API
------------------

For end-to-end JAX pipelines, use :mod:`booz_xform_jax.jax_api`:

.. code-block:: python

   import jax
   import jax.numpy as jnp

   from booz_xform_jax import Booz_xform
   from booz_xform_jax.jax_api import (
       booz_xform_jax_impl,
       prepare_booz_xform_constants,
   )

   bx = Booz_xform()
   bx.read_wout("wout_li383_1.4m.nc")
   bx.mboz = 8
   bx.nboz = 8
   bx.compute_surfs = [0, 5, 10]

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

   out = jax.jit(booz_xform_jax_impl, static_argnames=("constants",))(
       rmnc=jnp.asarray(bx.rmnc).T,
       zmns=jnp.asarray(bx.zmns).T,
       lmns=jnp.asarray(bx.lmns).T,
       bmnc=jnp.asarray(bx.bmnc).T,
       bsubumnc=jnp.asarray(bx.bsubumnc).T,
       bsubvmnc=jnp.asarray(bx.bsubvmnc).T,
       iota=jnp.asarray(bx.iota),
       xm=jnp.asarray(bx.xm),
       xn=jnp.asarray(bx.xn),
       xm_nyq=jnp.asarray(bx.xm_nyq),
       xn_nyq=jnp.asarray(bx.xn_nyq),
       constants=constants,
       grids=grids,
       surface_indices=jnp.asarray(bx.compute_surfs),
   )

The returned dictionary includes Boozer spectra such as ``bmnc_b``,
``rmnc_b``, ``zmns_b``, ``numns_b``, ``pmns_b``, and the Jacobian harmonics
``gmnc_b``. For compatibility with BOOZ_XFORM ``boozmn`` files, ``gmn_b`` is
also provided as an alias of ``gmnc_b``. For asymmetric equilibria, pass
``rmns``, ``zmnc``, ``lmnc``, ``bmns``, ``bsubumns``, and ``bsubvmns`` to get
the corresponding sine/cosine spectra such as ``bmns_b``, ``rmns_b``,
``zmnc_b``, ``pmnc_b``, and ``gmns_b``.

For pipelines that already hold a VMEC result in memory, replace
``read_wout(...)`` with ``read_wout_data(wout)`` and then call ``run_jax(...)``
or the functional API in the same way. This no-file path is validated against
the file-backed transform for both stellarator-symmetric and asymmetric
fixtures. ``read_wout_data`` converts the arrays on the host, so it is not
traced. To differentiate from in-memory VMEC arrays, for example a VMEX
equilibrium, use ``vmec_half_mesh``: it does the same axis removal and
full-to-half-mesh interpolation in JAX and returns the keyword arguments of
``booz_xform_jax``:

.. code-block:: python

   from booz_xform_jax import booz_xform_jax, vmec_half_mesh

   half = vmec_half_mesh(xm, iotas, rmnc, zmns, lmns, bmnc, bsubumnc, bsubvmnc)
   out = booz_xform_jax(**half, xm=xm, xn=xn, xm_nyq=xm_nyq, xn_nyq=xn_nyq,
                        nfp=nfp, mboz=mboz, nboz=nboz)

Here the arrays are radius first, ``(ns, mn)``, as in a wout file, and are
cast to float64. For an up-down asymmetric equilibrium (``lasym = T``), also
pass ``rmns``, ``zmnc``, ``lmnc``, ``bmns``, ``bsubumns`` and ``bsubvmns`` to
``vmec_half_mesh`` and ``asym=True`` to ``booz_xform_jax``: its default is
``asym=False``, which ignores the asymmetric arrays.

Examples
--------

The repository ships several example scripts:

- ``examples/example_li383_basic.py``: minimal end-to-end transform and plots.
- ``examples/example_li383_jax_api_fast.py``: low-level JAX API with JIT.
- ``examples/example_li383_autodiff_opt.py``: differentiable optimization toy
  example.
- ``examples/example_li383_jacobian_sensitivity.py``: matrix-free gradients,
  JVPs, and VJPs for ``gmnc_b`` Jacobian harmonics.
- ``examples/example_vmex_pipeline.py``: in-memory VMEC-to-Boozer pipeline.
- ``examples/example_li383_wireframe.py``: wireframe-style visualization.
- ``examples/example_li383_resolution_scan.py``: transform-resolution studies.
