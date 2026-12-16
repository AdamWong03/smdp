"""Corrected physical analysis for TrajCast/DSRT rollouts.

Fixes three issues in the earlier screens:
1. Molecular COM is reconstructed with minimum-image displacements from a
   per-molecule anchor before mass weighting, then unwrapped in time.
2. RDF uses a maximum radius no larger than half the cubic box (6.2 Å for the
   12.4172 Å cell).
3. Oxygen MSD and molecular COM MSD are computed separately with FFT time-origin
   averaging, explicit fit intervals and block estimates.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def minimum_image(vector: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Minimum-image displacement for row-vector cells."""
    fractional = np.asarray(vector, dtype=np.float64) @ np.linalg.inv(cell)
    fractional -= np.rint(fractional)
    return fractional @ cell


def molecule_com(
    positions: np.ndarray,
    masses: np.ndarray,
    molecule_ids: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    """Mass-weighted COM for every frame/molecule, reconstructed across PBC.

    ``positions`` is [T,N,3] or [N,3] in Å with wrapped coordinates.  For each
    molecule an anchor atom is chosen, every atom is mapped to the nearest image
    of that anchor, and the COM is formed from those consistent local vectors.
    """
    q = np.asarray(positions, dtype=np.float64)
    single = q.ndim == 2
    if single:
        q = q[None]
    masses = np.asarray(masses, dtype=np.float64)
    molecule_ids = np.asarray(molecule_ids)
    cell = np.asarray(cell, dtype=np.float64)
    unique, first, inverse = np.unique(
        molecule_ids, return_index=True, return_inverse=True
    )
    n_mol = len(unique)
    anchor = q[:, first, :]  # [T,M,3]
    local = q - anchor[:, inverse, :]
    local = minimum_image(local.reshape(-1, 3), cell).reshape(q.shape)
    mass = np.zeros(n_mol, dtype=np.float64)
    for i in range(n_mol):
        mass[i] = masses[inverse == i].sum()
    weighted = np.zeros((q.shape[0], n_mol, 3), dtype=np.float64)
    for i in range(n_mol):
        mask = inverse == i
        weighted[:, i, :] = np.sum(
            local[:, mask, :] * masses[mask][None, :, None], axis=1
        )
    com = anchor + weighted / mass[None, :, None]
    return com[0] if single else com


def unwrap_trajectory(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Unwrap [T,N,3] or [T,3] coordinates by minimum-image time steps.

    Vectorized cumulative minimum-image increments (mathematically identical
    to the loop over frames, much faster for long trajectories).
    """
    q = np.asarray(positions, dtype=np.float64)
    if len(q) <= 1:
        return q.copy()
    inv_cell = np.linalg.inv(np.asarray(cell, dtype=np.float64))
    step = q[1:] - q[:-1]
    frac = step @ inv_cell
    frac -= np.rint(frac)
    step_mic = frac @ np.asarray(cell, dtype=np.float64)
    out = np.empty_like(q)
    out[0] = q[0]
    out[1:] = q[0] + np.cumsum(step_mic, axis=0)
    return out


def msd_fft(series: np.ndarray) -> np.ndarray:
    """Time-origin-averaged MSD for columns of ``series`` [T,M]."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    n_fft = 1 << (2 * n - 2).bit_length()
    transform = np.fft.rfft(x, n=n_fft, axis=0)
    acf = np.fft.irfft(transform * transform.conj(), n=n_fft, axis=0)[:n]
    cumulative = np.concatenate(
        [np.zeros((1, x.shape[1])), np.cumsum(x * x, axis=0)], axis=0
    )
    lags = np.arange(n)
    sum_later = cumulative[n] - cumulative[lags]
    sum_early = cumulative[n - lags]
    squared = sum_later + sum_early - 2.0 * acf
    return squared.sum(axis=1) / ((n - lags) * x.shape[1])


def msd_3d(series: np.ndarray) -> np.ndarray:
    """3D mean squared displacement for [T,M,3] coordinates."""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim == 3 and x.shape[-1] == 3:
        x = x.reshape(len(x), -1)
    return 3.0 * msd_fft(x)


def fit_diffusion(
    msd: np.ndarray,
    dt_fs: float,
    intervals_ps: Iterable[tuple[float, float]],
) -> list[dict]:
    """Fit MSD=6Dt over each interval; return slope, D, R² and interval."""
    time_ps = np.arange(len(msd), dtype=np.float64) * dt_fs / 1000.0
    fits = []
    for start, stop in intervals_ps:
        mask = (time_ps >= start) & (time_ps <= stop) & (msd > 0)
        if mask.sum() < 4:
            fits.append({"start_ps": start, "stop_ps": stop, "n": int(mask.sum()),
                         "error": "insufficient points"})
            continue
        slope, intercept = np.polyfit(time_ps[mask], msd[mask], 1)
        predicted = slope * time_ps[mask] + intercept
        ss_res = np.sum((msd[mask] - predicted) ** 2)
        ss_tot = np.sum((msd[mask] - msd[mask].mean()) ** 2)
        fits.append({
            "start_ps": float(start), "stop_ps": float(stop),
            "n": int(mask.sum()),
            "slope_A2_per_ps": float(slope),
            "D_A2_per_ps": float(slope / 6.0),
            "intercept_A2": float(intercept),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
        })
    return fits


def block_diffusion(
    positions: np.ndarray,
    cell: np.ndarray,
    dt_fs: float,
    block_ps: float,
    fit_start_ps: float,
    fit_stop_ps: float,
) -> dict:
    """Independent-block MSD fits on a [T,N,3] unwrapped coordinate series."""
    block_frames = int(round(block_ps * 1000.0 / dt_fs))
    fits = []
    for begin in range(0, len(positions) - block_frames + 1, block_frames):
        segment = positions[begin:begin + block_frames]
        msd = msd_3d(segment)
        fit = fit_diffusion(msd, dt_fs, [(fit_start_ps, fit_stop_ps)])[0]
        if "error" not in fit:
            fits.append(fit["D_A2_per_ps"])
    values = np.asarray(fits, dtype=np.float64)
    return {
        "block_ps": float(block_ps),
        "fit_start_ps": float(fit_start_ps),
        "fit_stop_ps": float(fit_stop_ps),
        "n_blocks": int(len(values)),
        "D_mean_A2_per_ps": float(values.mean()) if len(values) else None,
        "D_std_A2_per_ps": float(values.std()) if len(values) else None,
        "D_values_A2_per_ps": values.tolist(),
    }
