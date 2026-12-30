"""Tests for the FOV shifts read from the Siemens Twix header."""

from types import SimpleNamespace

import numpy as np
import pytest

from mrinufft.io import siemens


def _fake_twix(position, quaternion):
    phoenix = {
        ("sSliceArray", "asSlice", 0, "sPosition", ax): val
        for ax, val in zip(("dSag", "dCor", "dTra"), position)
    }
    return SimpleNamespace(hdr=SimpleNamespace(Phoenix=phoenix)), quaternion


@pytest.fixture
def transversal(monkeypatch):
    """Transversal slab without in-plane rotation, as in ISEULT ns_tfl_arb data."""
    twix, quat = _fake_twix((-4.82, -33.13, 10.84), [0.70710678, 0, 0, 0.70710678])
    monkeypatch.setattr(siemens, "_first_slice_data", lambda _: {"Quaternion": quat})
    return twix


def test_patient_frame_is_raw_position(transversal):
    shifts = siemens._slice_position_shifts(transversal, frame="patient")
    np.testing.assert_allclose(shifts, (-4.82, -33.13, 10.84))


def test_logical_frame_transversal(transversal):
    # Read runs opposite to Sag for a transversal slab: only x changes sign.
    shifts = siemens._slice_position_shifts(transversal)
    np.testing.assert_allclose(shifts, (4.82, -33.13, 10.84), atol=1e-6)


def test_bad_frame(transversal):
    with pytest.raises(ValueError, match="frame"):
        siemens._slice_position_shifts(transversal, frame="scanner")
