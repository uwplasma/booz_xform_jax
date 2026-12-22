"""Top level package for the JAX implementation of BOOZ_XFORM.

This package exposes a :class:`~booz_xform_jax.booz_xform.Booz_xform` class
that mirrors the API of the original C++ implementation but is written
entirely in Python and uses JAX for array operations, JIT compilation and
automatic differentiation.  See the documentation in
``booz_xform_jax.booz_xform`` for more details.
"""

# Re-export the Booz_xform class from the core module.  This alias
# maintains backwards compatibility with earlier versions that
# defined Booz_xform in the top-level ``booz_xform`` module.  Users
# should import Booz_xform from ``booz_xform_jax`` directly.
from .core import Booz_xform
from .plots import surfplot, symplot, modeplot, wireplot
from .jax_api import (
    BoozXformConstants,
    BoozXformGrids,
    booz_xform_jax,
    BoozerConfig,
    BoozerPlan,
    booz_xform_jax_impl,
    booz_xform_from_inputs,
    prepare_booz_xform_constants,
    prepare_booz_xform_plan,
    prepare_booz_xform_constants_from_inputs,
)
from .vmec import interpolate_in_flux, vmec_half_mesh
from .cli import run_from_legacy_input
from .io_utils import load_boozmn as read_boozmn

# Version is defined here for convenience.  It must match the value in
# pyproject.toml for consistency.  Updating the version in one place
# should be mirrored in the other.
__version__ = "0.8.3"

__all__ = [
    "Booz_xform",
    "read_boozmn",
    "surfplot",
    "symplot",
    "modeplot",
    "wireplot",
    "BoozXformConstants",
    "BoozXformGrids",
    "BoozerConfig",
    "BoozerPlan",
    "prepare_booz_xform_plan",
    "prepare_booz_xform_constants",
    "prepare_booz_xform_constants_from_inputs",
    "booz_xform_jax",
    "booz_xform_jax_impl",
    "booz_xform_from_inputs",
    "vmec_half_mesh",
    "interpolate_in_flux",
    "run_from_legacy_input",
    "__version__",
]
