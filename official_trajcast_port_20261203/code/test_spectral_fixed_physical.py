"""Mathematical/implementation verification for spectral_fixed_physical."""

import itertools
import math
import sys
import unittest
from pathlib import Path

import ase.io
import numpy as np
import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from spectral_collective import (  # noqa: E402
    SpectralCollective, _modes_for_cell_cpu, reciprocal_modes)
from spectral_fixed_physical_utils import (  # noqa: E402
    fixed_physical_model_config, load_model_from_checkpoint,
    load_spectral_spec)

CFG = ROOT / "configs/spectral_fixed_physical.json"
WATER = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
             "trajcast_published_water/dataset/water/val.extxyz")
QUARTZ = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
              "trajcast_published_quartz/dataset/quartz/val.extxyz")


def make_inputs(n, ds, dv, cell, seed=0, q=None):
    rng = np.random.default_rng(seed)
    if q is None:
        q = rng.random((n, 3)) @ np.asarray(cell)
    s = rng.normal(size=(n, ds))
    v = rng.normal(size=(n, dv, 3)) * 0.01
    vel = rng.normal(size=(n, 3)) * 0.01
    m = np.ones(n)
    return (torch.tensor(s, dtype=torch.float64),
            torch.tensor(v, dtype=torch.float64),
            torch.tensor(q, dtype=torch.float64),
            torch.tensor(vel, dtype=torch.float64),
            torch.tensor(m, dtype=torch.float64),
            torch.zeros(n, dtype=torch.long),
            torch.tensor(cell, dtype=torch.float64))


def random_module(system, mode="spectral_future", operator="relative", seed=5):
    spec = load_spectral_spec(system, CFG)
    mod = SpectralCollective(
        32, 8, 16, 8, mode=mode, spectral_operator=operator,
        physical_cutoff=(spec["physical_cutoff_Ainv"]
                         if operator != "relative" else None),
        normalization_mode_count=(spec["training_mode_count_K_train"]
                                  if operator != "relative" else None),
        training_cell=(spec["training_cell_A"]
                       if operator != "relative" else None))
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0, 0.1)
    mod.double().eval()
    return mod


class FixedPhysicalTests(unittest.TestCase):
    def test_explicit_config_and_validation(self):
        for system, ktrain in (("water", 32), ("quartz", 18)):
            spec = load_spectral_spec(system, CFG)
            self.assertEqual(spec["training_mode_count_K_train"], ktrain)
            self.assertEqual(spec["reconstruction_normalization"], ktrain)
            cell = torch.tensor(spec["training_cell_A"], dtype=torch.float64)
            modes = _modes_for_cell_cpu(
                cell, operator="spectral_fixed_physical",
                physical_cutoff=spec["physical_cutoff_Ainv"])
            self.assertEqual(modes.shape[0], ktrain)
            kmin = float(torch.linalg.norm(
                _modes_for_cell_cpu(cell, operator="relative"), dim=-1).min())
            self.assertAlmostEqual(spec["physical_cutoff_Ainv"],
                                   2.0 * kmin, places=12)
        # Missing explicit fields must fail.
        with self.assertRaises(ValueError):
            SpectralCollective(32, 8, 16, 8,
                               spectral_operator="spectral_fixed_physical")

    def test_training_cell_old_new_outputs_agree(self):
        for system in ("water", "quartz"):
            spec = load_spectral_spec(system, CFG)
            cell = np.asarray(spec["training_cell_A"], dtype=float)
            n = 24
            args = make_inputs(n, 32, 8, cell, seed=3)
            old = random_module(system, operator="relative")
            new = random_module(system, operator="spectral_fixed_physical")
            s, v, q, vel, m, batch, cell_t = args
            with torch.no_grad():
                ds0, dv0 = old(s, v, q, vel, q, vel, m, batch, cell_t)
                ds1, dv1 = new(s, v, q, vel, q, vel, m, batch, cell_t)
            self.assertTrue(torch.allclose(ds0, ds1, atol=1e-12),
                            float((ds0 - ds1).abs().max()))
            self.assertTrue(torch.allclose(dv0, dv1, atol=1e-12),
                            float((dv0 - dv1).abs().max()))

    def test_primitive_mode_mapping_and_odd_coefficient_cancel(self):
        for system, ktarget in (("water", 256), ("quartz", 142)):
            spec = load_spectral_spec(system, CFG)
            cell = np.asarray(spec["training_cell_A"], dtype=float)
            cutoff = spec["physical_cutoff_Ainv"]
            sup = 2.0 * cell
            kprim = reciprocal_modes(
                torch.tensor(cell), operator="spectral_fixed_physical",
                physical_cutoff=cutoff).numpy()
            ksup = reciprocal_modes(
                torch.tensor(sup), operator="spectral_fixed_physical",
                physical_cutoff=cutoff).numpy()
            self.assertEqual(len(ksup), ktarget)
            # Every training-cell mode is present in the supercell set.
            for vec in kprim:
                self.assertTrue(np.any(np.all(np.isclose(
                    ksup, vec, atol=1e-9), axis=1)), vec)
            # Primitive modes map to even supercell reciprocal indices.
            recip_p = 2 * math.pi * np.linalg.inv(cell).T
            recip_s = 2 * math.pi * np.linalg.inv(sup).T
            n_p = np.rint(kprim @ np.linalg.inv(recip_p))
            n_s = np.rint(ksup @ np.linalg.inv(recip_s))
            mapped = set(map(tuple, (2 * n_p).astype(int).tolist()))
            super_set = set(map(tuple, n_s.astype(int).tolist()))
            self.assertTrue(mapped.issubset(super_set))
            self.assertTrue(all(all(x % 2 == 0 for x in n) for n in mapped))
            # For an exactly tiled density, all extra (non-mapped) modes have
            # zero Fourier coefficient; mapped modes equal the primitive one.
            qprim = np.random.default_rng(7).random((6, 3)) @ cell
            values = np.random.default_rng(8).normal(size=(6, 3))
            tiles = [np.array([ix, iy, iz]) @ cell
                     for ix in range(2) for iy in range(2) for iz in range(2)]
            qs = np.concatenate([qprim + t for t in tiles], 0)
            fs = np.concatenate([values for _ in tiles], 0)
            ones = np.ones(len(qs)) / len(qs)
            for vec, n in zip(ksup, n_s.astype(int)):
                coeff = (ones[:, None] * fs *
                         np.exp(1j * (qs @ vec))[:, None]).sum(0)
                if tuple(n) in mapped:
                    self.assertGreater(np.linalg.norm(coeff), 1e-4)
                else:
                    self.assertLess(np.linalg.norm(coeff), 1e-8)

    def test_exact_tiling_spectral_residual_equal(self):
        for system in ("water", "quartz"):
            spec = load_spectral_spec(system, CFG)
            cell = np.asarray(spec["training_cell_A"], dtype=float)
            n = 12
            rng = np.random.default_rng(4)
            qprim = rng.random((n, 3)) @ cell
            s = torch.tensor(rng.normal(size=(n, 32)), dtype=torch.float64)
            v = torch.tensor(rng.normal(size=(n, 8, 3)) * 0.01,
                             dtype=torch.float64)
            vel = torch.tensor(rng.normal(size=(n, 3)) * 0.01,
                               dtype=torch.float64)
            m = torch.ones(n, dtype=torch.float64)
            shifts = [np.array([ix, iy, iz]) @ cell
                      for ix in range(2) for iy in range(2)
                      for iz in range(2)]
            qs = np.concatenate([qprim + sh for sh in shifts], 0)
            frac = qs @ np.linalg.inv(2 * cell)
            qs = (frac - np.floor(frac)) @ (2 * cell)
            s_sup = s.repeat(8, 1)
            v_sup = v.repeat(8, 1, 1)
            vel_sup = vel.repeat(8, 1)
            m_sup = m.repeat(8)
            batch0 = torch.zeros(n, dtype=torch.long)
            batch1 = torch.zeros(8 * n, dtype=torch.long)
            for operator in ("spectral_fixed_physical", "relative"):
                mod = random_module(system, operator=operator)
                with torch.no_grad():
                    ds0, dv0 = mod(
                        s, v, torch.tensor(qprim), vel, torch.tensor(qprim),
                        vel, m, batch0, torch.tensor(cell))
                    ds1, dv1 = mod(
                        s_sup, v_sup, torch.tensor(qs), vel_sup,
                        torch.tensor(qs), vel_sup, m_sup, batch1,
                        torch.tensor(2 * cell))
                diff_s = float((ds1[:n] - ds0).abs().max())
                diff_v = float((dv1[:n] - dv0).abs().max())
                if operator == "spectral_fixed_physical":
                    self.assertLess(diff_s, 1e-8, (system, diff_s))
                    self.assertLess(diff_v, 1e-8, (system, diff_v))
                else:
                    self.assertGreater(max(diff_s, diff_v), 1e-4, system)

    def test_full_model_and_neighbor_graph_tiling_consistency(self):
        from trajcast.data.atomic_graph import AtomicGraph
        from trajcast.utils.misc import (
            convert_ase_atoms_to_dictionary, format_values_in_dictionary)
        for system, val_path, tag, cutoff, mapper in (
                ("water", WATER, "B", 6.0, {1: 0, 8: 1}),
                ("quartz", QUARTZ, "B", 4.5, {8: 0, 14: 1})):
            atoms = ase.io.read(str(val_path), index=0, format="extxyz")
            cell = np.asarray(atoms.cell, dtype=float)
            model_path = ROOT / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
            model, payload = load_model_from_checkpoint(
                model_path, system, fixed_physical=True)
            model.double().eval()
            model.cfg.horizon_fs = float(atoms.info.get(
                "timestep", 5.0 if system == "water" else 30.0))
            # make graph primitive
            def graph_for(atoms_obj):
                d = format_values_in_dictionary(
                    convert_ase_atoms_to_dictionary(atoms_obj))
                g = AtomicGraph.from_atoms_dict(
                    d, r_cut=cutoff, atom_type_mapper=mapper)
                g.timestep = torch.tensor([atoms.info.get(
                    "timestep", 5.0 if system == "water" else 30.0)])
                g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
                return g.apply(
                    lambda x: x.double() if x.is_floating_point() else x)
            g0 = graph_for(atoms)
            # tile 2x2x2
            q = atoms.get_positions()
            v = atoms.arrays["velocities"]
            z = atoms.get_atomic_numbers()
            qs, vs, zs = [], [], []
            for sh in itertools.product(range(2), repeat=3):
                qs.append(q + np.asarray(sh) @ cell)
                vs.append(v)
                zs.append(z)
            qs = np.concatenate(qs, 0)
            frac = qs @ np.linalg.inv(2 * cell)
            qs = (frac - np.floor(frac)) @ (2 * cell)
            tiled = ase.Atoms(numbers=np.concatenate(zs), positions=qs,
                              cell=2 * cell, pbc=True)
            tiled.new_array("velocities", np.concatenate(vs, 0))
            tiled.info = dict(atoms.info)
            g1 = graph_for(tiled)
            with torch.no_grad():
                out0 = model(g0)
                out1 = model(g1)
            n = len(atoms)
            self.assertLess(float(
                (out1["displacements"][:n] -
                 out0["displacements"]).abs().max()), 1e-5, system)
            self.assertLess(float(
                (out1["velocities"][:n] -
                 out0["velocities"]).abs().max()), 1e-5, system)
            # local neighbor multiplicity consistency
            deg0 = torch.bincount(g0.edge_index[1], minlength=n)
            deg1 = torch.bincount(g1.edge_index[1], minlength=8 * n)
            self.assertTrue(torch.equal(deg1[:n], deg0), system)

    def test_rotation_translation_periodic_and_batch_isolation(self):
        spec = load_spectral_spec("quartz", CFG)
        cell = np.asarray(spec["training_cell_A"], dtype=float)
        mod = random_module("quartz", operator="spectral_fixed_physical")
        n = 9
        s, v, q, vel, m, batch, c = make_inputs(n, 32, 8, cell, seed=9)
        with torch.no_grad():
            ds0, dv0 = mod(s, v, q, vel, q, vel, m, batch, c)
            # translation invariant
            shift = torch.tensor([1.3, -2.1, 0.7], dtype=torch.float64)
            ds1, dv1 = mod(s, v, q + shift, vel, q + shift, vel, m, batch, c)
            self.assertTrue(torch.allclose(ds0, ds1, atol=1e-9))
            self.assertTrue(torch.allclose(dv0, dv1, atol=1e-9))
            # periodic image invariance
            q2 = q.clone(); q2[0] += torch.tensor(cell[0], dtype=torch.float64)
            ds2, dv2 = mod(s, v, q2, vel, q2, vel, m, batch, c)
            self.assertTrue(torch.allclose(ds0, ds2, atol=1e-8))
            self.assertTrue(torch.allclose(dv0, dv2, atol=1e-8))
            # rotation equivariance
            a = torch.tensor([[0.3, 0.7, -0.2], [0.5, -0.1, 0.8],
                              [0.1, 0.2, 0.9]], dtype=torch.float64)
            r, _ = torch.linalg.qr(a)
            if torch.linalg.det(r) < 0:
                r[0] *= -1
            ds3, dv3 = mod(s, v @ r.T, q @ r.T, vel @ r.T, q @ r.T,
                           vel @ r.T, m, batch, c @ r.T)
            self.assertTrue(torch.allclose(ds0, ds3, atol=1e-7))
            expected = torch.einsum("ij,ncj->nci", r, dv0)
            self.assertTrue(torch.allclose(dv3, expected, atol=1e-7))
            # unequal-size batch isolation
            s2, v2, q2b, vel2, m2, b2, c2 = make_inputs(5, 32, 8, 1.3 * cell,
                                                       seed=10)
            s_cat = torch.cat([s, s2]); v_cat = torch.cat([v, v2])
            q_cat = torch.cat([q, q2b]); vel_cat = torch.cat([vel, vel2])
            m_cat = torch.cat([m, m2])
            batch_cat = torch.cat([torch.zeros(n, dtype=torch.long),
                                   torch.ones(5, dtype=torch.long)])
            cells = torch.stack([c, torch.tensor(1.3 * cell,
                                                 dtype=torch.float64)])
            ds_b, dv_b = mod(s_cat, v_cat, q_cat, vel_cat, q_cat, vel_cat,
                             m_cat, batch_cat, cells)
            self.assertTrue(torch.allclose(ds_b[:n], ds0, atol=1e-8))
            self.assertTrue(torch.allclose(dv_b[:n], dv0, atol=1e-8))

    def test_different_cell_shapes_and_cache_key(self):
        spec = load_spectral_spec("water", CFG)
        cutoff = spec["physical_cutoff_Ainv"]
        cells = {
            "ortho": np.diag([10.0, 14.0, 18.0]),
            "skew": np.array([[11.0, 0.0, 0.0], [2.0, 12.0, 0.0],
                              [-1.5, 3.0, 13.0]]),
            "super": 2.0 * np.asarray(spec["training_cell_A"], dtype=float),
        }
        for name, cell in cells.items():
            k = reciprocal_modes(torch.tensor(cell), operator="spectral_fixed_physical",
                                 physical_cutoff=cutoff)
            # every selected mode is inside cutoff and no enumerated vector missed
            mags = torch.linalg.norm(k, dim=-1)
            self.assertLessEqual(float(mags.max()), cutoff + 1e-7)
            # Compare to brute-force over larger box for bounds sanity
            t = torch.tensor(cell, dtype=torch.float64)
            lattice = t
            bounds = [int(math.ceil(cutoff * float(torch.linalg.norm(
                lattice[i])) / (2 * math.pi) + 1e-9)) for i in range(3)]
            rec = 2 * math.pi * torch.linalg.inv(t).T
            grid = torch.tensor(list(itertools.product(
                *[range(-b, b + 1) for b in bounds])), dtype=torch.float64)
            vec = grid @ rec
            mag = torch.linalg.norm(vec, dim=-1)
            sel = (mag > 1e-12) & (mag <= cutoff + 1e-9)
            self.assertEqual(int(sel.sum()), k.shape[0], name)
        # cache key distinguishes relative vs fixed on same supercell.
        super_cell = torch.tensor(cells["super"], dtype=torch.float64)
        k_rel = reciprocal_modes(super_cell, operator="relative")
        k_fix = reciprocal_modes(super_cell, operator="spectral_fixed_physical",
                                 physical_cutoff=cutoff)
        self.assertNotEqual(k_rel.shape, k_fix.shape)
        self.assertEqual(k_rel.shape[0], 32)
        self.assertEqual(k_fix.shape[0], 256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
