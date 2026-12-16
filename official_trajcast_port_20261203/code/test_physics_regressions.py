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


class ReferenceMDRegressions(unittest.TestCase):
    def _make_extxyz(self, path, cell):
        from ase import Atoms
        cell = np.asarray(cell, dtype=float)
        rng = np.random.default_rng(7)
        # One water molecule inside the cell.
        q = np.array([[2.0, 2.0, 2.0], [2.96, 2.0, 2.0], [2.0, 2.96, 2.0]])
        v = rng.normal(0.0, 0.01, size=(3, 3))
        atoms = Atoms(numbers=[8, 1, 1], positions=q, cell=cell, pbc=True)
        atoms.set_velocities(v)
        ase.io.write(str(path), atoms, format="extxyz")

    def test_dump_roundtrip_orthogonal_and_triclinic(self):
        import tempfile
        from export_traj_for_lammps import export_trajectory
        from analyze_reference_md import read_dump_stream
        cells = {
            "ortho": np.diag([10.0, 10.0, 10.0]),
            "triclinic": np.array([[10.0, 0.0, 0.0],
                                   [-1.5, 10.5, 0.0],
                                   [2.0, -0.7, 11.0]]),
        }
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for name, cell in cells.items():
                traj = td / f"{name}.extxyz"
                dump = td / f"{name}.dump"
                self._make_extxyz(traj, cell)
                export_trajectory(traj, dump, "water", stride=1)
                frames = list(read_dump_stream(dump))
                self.assertEqual(len(frames), 1)
                self.assertEqual(frames[0]["step"], 0)
                self.assertTrue(frames[0]["triclinic"])
                np.testing.assert_allclose(frames[0]["cell"], cell,
                                           atol=1e-7)
                np.testing.assert_allclose(frames[0]["pos"],
                                           [[2.0, 2.0, 2.0],
                                            [2.96, 2.0, 2.0],
                                            [2.0, 2.96, 2.0]], atol=1e-6)
                self.assertEqual(list(frames[0]["type"]), [1, 2, 2])

    def test_restricted_triclinic_bounds_inversion(self):
        from export_traj_for_lammps import write_lammps_frame
        from analyze_reference_md import read_dump_stream
        import tempfile
        cell = np.array([[9.0, 0.0, 0.0],
                         [-2.0, 10.0, 0.0],
                         [1.5, -0.8, 12.0]])
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "x.dump"
            with open(dump, "w") as f:
                write_lammps_frame(f, 5, cell, [1, 2, 2],
                                   np.zeros((3, 3)), np.zeros((3, 3)))
            frame = next(read_dump_stream(dump))
            # Bounds intentionally differ from the true cell on the dump.
            raw = np.array(frame["bounds"])
            self.assertLess(raw[0, 0], 0.0)
            self.assertGreater(raw[0, 1], 9.0)
            np.testing.assert_allclose(frame["cell"], cell, atol=1e-7)

    def test_extra_dof_time_axis_and_thermo_split(self):
        import json
        import tempfile
        from export_traj_for_lammps import write_lammps_frame
        import analyze_reference_md as arm
        cell = np.diag([10.0, 10.0, 10.0])
        q = np.array([[2.0, 2.0, 2.0], [2.96, 2.0, 2.0], [2.0, 2.96, 2.0]])
        v = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [-0.01, 0.0, 0.0]])
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            dump = td / "x.dump"
            with open(dump, "w") as f:
                for step in range(12):
                    write_lammps_frame(f, step, cell, [1, 2, 2], q, v)
            log = td / "x.log"
            log.write_text(
                "Step Temp PotEng KinEng TotEng Press\n"
                "0 100 1 2 3 4\n"
                "10 100 1 2 3 4\n"
                "Loop time\n"
                "Step Temp PotEng KinEng TotEng Press\n"
                "10 300 5 6 7 8\n"
                "20 310 5 6 7 8\n")
            outs = {}
            for extra in (3, 6):
                out = td / f"o{extra}.json"
                old = sys.argv
                sys.argv = [
                    "analyze_reference_md.py", "--dump", str(dump),
                    "--log", str(log), "--system", "water",
                    "--output", str(out), "--timestep-fs", "200",
                    "--extra-dof", str(extra)]
                try:
                    arm.main()
                finally:
                    sys.argv = old
                outs[extra] = json.loads(out.read_text())
            a, b = outs[3], outs[6]
            self.assertEqual(a["dof"], 9 - 3)
            self.assertEqual(b["dof"], 9 - 6)
            self.assertAlmostEqual(a["T_total_mean"] / b["T_total_mean"],
                                   3 / 6, places=10)
            self.assertEqual(a["dt_fs"], 200.0)
            self.assertAlmostEqual(a["duration_ps"], 2.4, places=10)
            self.assertAlmostEqual(a["thermo_production"]["Temp"]["mean"],
                                   305.0, places=10)
            self.assertAlmostEqual(a["thermo_equilibration"]["Temp"]["mean"],
                                   100.0, places=10)
            # VDOS frequency axis uses the true 200 fs frame spacing:
            # Nyquist = 1 / (2 * 0.2 ps) = 2.5 THz.
            freq = np.array(a["vdos"]["O"]["frequency_thz"])
            self.assertAlmostEqual(float(freq[-1]), 2.5, places=6)


class SupercellMSDRegressions(unittest.TestCase):
    def test_supercell_msd_pbc_continuity_wrap_crossing(self):
        from analysis_v2 import unwrap_trajectory, msd_3d
        cell = np.array([[29.4804, 0.0, 0.0],
                         [-9.8268, 17.020516, 0.0],
                         [0.0, 0.0, 32.4312]])
        # An atom drifting steadily across multiple periodic boundaries.
        v = np.array([0.5, 0.45, -0.35])  # A per frame
        n = 60
        q_unwrapped = np.arange(n)[:, None] * v[None, :] + np.array([1.0, 2.0, 3.0])
        frac = q_unwrapped @ np.linalg.inv(cell)
        q_wrapped = (frac - np.floor(frac)) @ cell
        assert np.max(np.abs(q_wrapped - q_unwrapped)) > 10.0
        q_series = q_wrapped[:, None, :]  # [T,1,3]
        rec = unwrap_trajectory(q_series, cell)
        np.testing.assert_allclose(rec[:, 0, :] - rec[0, 0, :],
                                   q_unwrapped - q_unwrapped[0], atol=1e-8)
        msd = msd_3d(rec)
        lag = np.arange(n)
        expected = (lag[:, None] * v[None, :]).__pow__(2).sum(axis=1)
        np.testing.assert_allclose(msd, expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
