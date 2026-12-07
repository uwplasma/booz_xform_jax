#!/usr/bin/env python3

"""Basic API tests for the JAX implementation of Booz_xform.

These tests cover attribute assignment and the object-oriented
transform workflow.
"""

import os
import numpy as np
import pytest
import unittest

from booz_xform_jax import Booz_xform

# Alias for backwards compatibility with the original test code
Booz_xform = Booz_xform

TEST_DIR = os.path.join(os.path.dirname(__file__), 'test_files')


class MainTest(unittest.TestCase):
    def test_compute_surfs_edit(self) -> None:
        """Ensure that the compute_surfs property can be set and retrieved."""
        b = Booz_xform()
        b.read_wout(os.path.join(TEST_DIR, 'wout_li383_1.4m.nc'))
        # assign two surfaces and check they are stored unchanged
        b.compute_surfs = [10, 15]
        np.testing.assert_allclose(b.compute_surfs, [10, 15])


if __name__ == '__main__':
    unittest.main()


def test_host_transform_uses_numpy(monkeypatch):
    """Host execution must not compile JAX kernels after initialization."""
    import booz_xform_jax.core as core

    b = Booz_xform(mboz=6, nboz=2, verbose=0)
    b.read_wout(os.path.join(TEST_DIR, 'wout_li383_1.4m.nc'))
    b.compute_surfs = [10]
    monkeypatch.setattr(core, 'jnp', None)
    b.run()
    assert isinstance(b._theta_grid, np.ndarray)
    assert np.isfinite(b.bmnc_b).all()


@pytest.mark.parametrize(
    "settings", [{}, {"verbose": 1}, {"verbose": 2}], ids=["default", "verbose-1", "verbose-2"]
)
def test_python_workflow_diagnostics(settings, capsys, tmp_path):
    b = Booz_xform(mboz=6, nboz=0, **settings)
    b.read_wout(os.path.join(TEST_DIR, "wout_circular_tokamak.nc"))
    b.register_surfaces(2)
    b.run()
    output = str(tmp_path / "boozmn_circular_tokamak.nc")
    b.write_boozmn(output)
    b.read_boozmn(output)

    captured = capsys.readouterr()
    assert captured.err == ""
    if not settings:
        assert captured.out == ""
    else:
        assert "Reading wout file:" in captured.out
        assert "Registered surfaces: [2]" in captured.out
        assert "|B|vmec    |B|booz    Error" in captured.out
        assert "Writing boozmn file:" in captured.out
        assert "Reading boozmn file:" in captured.out
        assert ("Solving surface js_b=0, js=2" in captured.out) == (settings["verbose"] == 2)
