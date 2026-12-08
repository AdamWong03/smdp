"""Regression tests for periodic molecular COM reconstruction and unwrapping."""

import sys

import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/code")
from analysis_v2 import minimum_image, molecule_com, msd_fft, msd_3d, unwrap_trajectory


def test_molecule_crossing_boundary():
    cell = np.diag([12.4172, 12.4172, 12.4172])
    masses = np.array([15.999, 1.008, 1.008])
    molecule_ids = np.array([0, 0, 0])
    # O at x=12.0, one H crosses +x boundary, the other H is inside.
    q = np.array([
        [12.0, 6.0, 6.0],
        [0.0828, 6.0, 6.0],   # 12.5 modulo 12.4172
        [11.5, 6.5, 6.0],
    ])
    com = molecule_com(q, masses, molecule_ids, cell)
    expected = np.array([
        (12.0 * 15.999 + 12.5 * 1.008 + 11.5 * 1.008) / masses.sum(),
        6.027976691385, 6.0,
    ])
    assert np.allclose(com, expected, atol=1e-10), (com, expected)

    # Second frame: translate by +0.3 Å, wrap coordinates.
    q2 = q + np.array([0.3, 0.0, 0.0])
    q2[:, 0] %= cell[0, 0]
    com2 = molecule_com(q2, masses, molecule_ids, cell)
    expected2 = expected + np.array([0.3, 0.0, 0.0])
    assert np.allclose(com2, expected2, atol=1e-10), (com2, expected2)

    trajectory = np.stack([q, q2])
    com_t = molecule_com(trajectory, masses, molecule_ids, cell)
    unwrapped = unwrap_trajectory(com_t, cell)
    assert np.allclose(unwrapped[1] - unwrapped[0], [0.3, 0.0, 0.0], atol=1e-10)


def test_msd_3d_linear_motion():
    n = 64
    t = np.arange(n, dtype=np.float64)
    xyz = np.stack([1.5 * t, 1.5 * t, 1.5 * t], axis=-1)[:, None, :]
    msd = msd_3d(xyz)
    expected = 3.0 * (1.5 * t) ** 2
    assert np.allclose(msd, expected, atol=1e-10), (msd[:5], expected[:5])


def test_msd_fft_linear_motion():
    n = 64
    t = np.arange(n, dtype=np.float64)
    # 3D ballistic motion x = v t, one column.
    series = (1.5 * t)[:, None]
    msd = msd_fft(series)
    expected = (1.5 * t) ** 2
    assert np.allclose(msd, expected, atol=1e-10), (msd[:5], expected[:5])


if __name__ == "__main__":
    test_molecule_crossing_boundary()
    test_msd_3d_linear_motion()
    test_msd_fft_linear_motion()
    print("analysis_v2 regression tests passed")
