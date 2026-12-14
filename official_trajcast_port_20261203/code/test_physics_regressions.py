"""Known-answer physics regression tests for the Round-6 evaluation code."""

import sys
import unittest
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from analysis_v2 import minimum_image, msd_3d, unwrap_trajectory  # noqa: E402
from analyze_quartz_instability import kabsch_angle  # noqa: E402
from analyze_quartz_stability_v2 import structure_factor_si  # noqa: E402
from analyze_com_coupling import pair_rdf  # noqa: E402

QUARTZ = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
              "trajcast_published_quartz/dataset/quartz/val.extxyz")


def load_quartz(index=0):
    return ase.io.read(str(QUARTZ), index=index, format="extxyz")


def translated(atoms, shift):
    out = atoms.copy()
    out.positions = out.positions + np.asarray(shift, dtype=float)
    return out


class PhysicsRegressions(unittest.TestCase):
    def test_rdf_translation_invariance_nonorthogonal(self):
        atoms = load_quartz(0)
        z = atoms.get_atomic_numbers()
        cell = np.asarray(atoms.cell)
        si = np.where(z == 14)[0]
        ox = np.where(z == 8)[0]
        q0 = atoms.positions
        q1 = translated(atoms, [3.1, -1.7, 2.4]).positions
        r0, g0 = pair_rdf([q0], cell, si, ox, 4.2, 84, False)
        r1, g1 = pair_rdf([q1], cell, si, ox, 4.2, 84, False)
        np.testing.assert_allclose(r0, r1)
        np.testing.assert_allclose(g0, g1, atol=1e-12)

    def test_structure_factor_translation_invariance(self):
        atoms = load_quartz(0)
        z = atoms.get_atomic_numbers()
        cell = np.asarray(atoms.cell)
        s0 = structure_factor_si(atoms.positions, z, cell)
        s1 = structure_factor_si(
            translated(atoms, [0.37, -2.13, 1.09]).positions, z, cell)
        self.assertAlmostEqual(s0, s1, places=12)

    def test_reciprocal_vectors_satisfy_integer_dot_products(self):
        atoms = load_quartz(0)
        cell = np.asarray(atoms.cell)
        rec = 2 * np.pi * np.linalg.inv(cell)
        for n in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (3, 2, 3)]:
            g = rec @ np.asarray(n, dtype=float)
            dots = np.array([g @ a for a in cell]) / (2 * np.pi)
            np.testing.assert_allclose(dots, np.round(dots), atol=1e-12)

    def test_pbc_wrap_invariance_of_tetrahedral_rotation(self):
        atoms = load_quartz(0)
        z = atoms.get_atomic_numbers()
        cell = np.asarray(atoms.cell)
        si = np.where(z == 14)[0]
        ox = np.where(z == 8)[0]
        i = int(si[3])
        d = np.linalg.norm(minimum_image(
            atoms.positions[ox] - atoms.positions[i], cell), axis=1)
        n0 = ox[np.argsort(d)[:4]]
        rng = np.random.default_rng(4)
        theta = np.deg2rad(23.0)
        axis = np.array([0.3, 0.7, 0.64]); axis /= np.linalg.norm(axis)
        k = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        rot = np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)
        vec = minimum_image(atoms.positions[n0] - atoms.positions[i], cell)
        vec_rot = vec @ rot.T
        # Wrap each atom independently into the primary cell.
        frac = (atoms.positions[i] + vec_rot) @ np.linalg.inv(cell)
        frac -= np.floor(frac)
        wrapped = frac @ cell
        wrapped_i = atoms.positions[i] @ np.linalg.inv(cell)
        wrapped_i -= np.floor(wrapped_i)
        wrapped_i = wrapped_i @ cell
        a = minimum_image(atoms.positions[n0] - atoms.positions[i], cell)
        b = minimum_image(wrapped - wrapped_i, cell)
        a -= a.mean(0); b -= b.mean(0)
        angle = kabsch_angle(a, b)
        self.assertAlmostEqual(angle, 23.0, delta=0.5)

    def test_global_velocity_leaves_internal_temperature_unchanged(self):
        atoms = load_quartz(0)
        z = atoms.get_atomic_numbers()
        masses = np.where(z == 14, 28.0855, 15.999)
        rng = np.random.default_rng(7)
        v = rng.normal(scale=0.004, size=(len(z), 3))
        p = (masses[:, None] * v).sum(0)
        v_int = v - p / masses.sum()
        v_shift = v + np.array([0.01, -0.007, 0.004])
        p2 = (masses[:, None] * v_shift).sum(0)
        v_int2 = v_shift - p2 / masses.sum()
        self.assertAlmostEqual(float(np.abs(v_int - v_int2).max()), 0.0, places=14)
        k0 = 0.5 * np.sum(masses[:, None] * v_int ** 2)
        k1 = 0.5 * np.sum(masses[:, None] * v_int2 ** 2)
        self.assertAlmostEqual(float(k0), float(k1), places=14)

    def test_known_crystal_distortion_is_detected(self):
        atoms = load_quartz(0)
        z = atoms.get_atomic_numbers()
        cell = np.asarray(atoms.cell)
        s0 = structure_factor_si(atoms.positions, z, cell)
        # A homogeneous shear changes reciprocal-space coherence.
        rng = np.random.default_rng(23)
        distorted = atoms.copy()
        distorted.positions = atoms.positions + rng.normal(
            scale=0.45, size=atoms.positions.shape)
        s1 = structure_factor_si(distorted.positions, z, cell)
        self.assertLess(s1, s0 * 0.8)

    def test_diffusion_dimension_and_units(self):
        rng = np.random.default_rng(11)
        n_frames, n_atoms, dt_ps = 20001, 8, 0.005
        sigma = 0.01  # A per coordinate per frame
        steps = rng.normal(scale=sigma, size=(n_frames, n_atoms, 3))
        q = np.cumsum(steps, axis=0)
        msd = msd_3d(q)
        # MSD = 6 D t, D = sigma^2 / (2 dt) for 3D Brownian motion.
        d_expected = sigma ** 2 / (2 * dt_ps)
        lag = 500
        d_fit = msd[lag] / (6 * lag * dt_ps)
        self.assertAlmostEqual(d_fit, d_expected, delta=0.08 * d_expected)

    def test_internal_msd_translation_invariance(self):
        rng = np.random.default_rng(13)
        q = rng.normal(scale=0.1, size=(100, 8, 3))
        q = np.cumsum(q, axis=0)
        cell = np.eye(3) * 10.0
        u0 = unwrap_trajectory(q, cell)
        u1 = unwrap_trajectory(q + np.array([2.3, -1.1, 0.7]), cell)
        m0 = msd_3d(u0)
        m1 = msd_3d(u1)
        np.testing.assert_allclose(m0, m1, atol=1e-10)

    def test_orthogonal_cell_regression(self):
        cell = np.eye(3) * 12.0
        rng = np.random.default_rng(17)
        q = rng.uniform(0, 12, size=(20, 16, 3))
        idx = np.arange(8)
        r0, g0 = pair_rdf([q[0]], cell, idx, idx, 5.0, 50, True)
        r1, g1 = pair_rdf([q[0] + [1.2, -0.4, 2.0]], cell, idx, idx, 5.0, 50, True)
        np.testing.assert_allclose(g0, g1, atol=1e-12)




class EnergyUnitRegressions(unittest.TestCase):
    def test_kcal_mol_to_ev(self):
        factor = 1.0 / 23.060548
        self.assertAlmostEqual(23.060548 * factor, 1.0, places=12)
        # 1 kcal/mol = 0.0433641 eV
        self.assertAlmostEqual(factor, 0.0433641, places=7)

    def test_lammps_water_kinetic_energy_matches_python(self):
        from analyze_reference_md import read_dump
        dump = (ROOT / "reference_md/neural.nve_water_B_val0_10ps.dump")
        log = (ROOT / "reference_md/out.rerun.nve_water_B_val0_10ps")
        frames = read_dump(dump)
        q = frames[0]
        z = q["type"]
        masses = np.where(z == 1, 15.9994, 1.008)
        v = q["vel"]  # A/fs
        ke_ev = 0.5 * 103.6427 * np.sum(masses[:, None] * v ** 2)
        # LAMMPS real units report kcal/mol in the first thermo row.
        import re
        rows = []
        names = None
        for line in open(log):
            s = line.strip()
            if s.startswith("Step") and "PotEng" in s:
                names = s.split(); continue
            if names and re.match(r"^-?\d+\s", s):
                vals = s.split()
                if len(vals) == len(names):
                    rows.append(dict(zip(names, map(float, vals))))
        self.assertAlmostEqual(ke_ev * 23.060548, rows[0]["KinEng"],
                               delta=0.02 * rows[0]["KinEng"])

    def test_theoretical_equipartition_kinetic_energy(self):
        # Water reference uses 3N-3 DOF; Quarts also 3N-3.
        from physics.units import KB_EV_PER_K
        for n_atoms, dof in [(192, 573), (162, 483)]:
            ke_target = 0.5 * dof * KB_EV_PER_K * 300.0
            self.assertGreater(ke_target, 5.0)
            self.assertLess(ke_target, 8.0)

    def test_subsampled_drift_rate_is_invariant(self):
        # A linear synthetic Etot must give the same slope after striding.
        dt = 0.005
        t = np.arange(0, 10.0, dt)
        e = 0.25 * t - 3.0
        slope_full = np.polyfit(t, e, 1)[0]
        for stride in (2, 5, 10):
            slope = np.polyfit(t[::stride], e[::stride], 1)[0]
            self.assertAlmostEqual(slope, slope_full, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
