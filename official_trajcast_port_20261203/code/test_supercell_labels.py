"""Numerical regression tests for TrajCast target label semantics.

Confirmed contract:
- displacements = q(t+h) - q(t) (unwrapped/MIC displacement over horizon h)
- update_velocities = absolute endpoint velocity v(t+h), NOT v(t+h)-v(t)
- model output ``velocities`` is the absolute endpoint velocity.
"""

import itertools
import sys
import tempfile
import unittest
from pathlib import Path

import ase.io
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream  # noqa: E402
from analysis_v2 import minimum_image  # noqa: E402

torch.serialization.add_safe_globals([slice])
_ORIG_LOAD = torch.load


def _load_any(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_LOAD(*args, **kwargs)


torch.load = _load_any


class LabelSemanticsRegressions(unittest.TestCase):
    def test_supercell_pairs_match_raw_dump_frames(self):
        for system, vscale in (("water", 1.0), ("quartz", 1.0e-3)):
            dump = SG / f"traj.super.{system}.short.dump"
            frames = list(itertools.islice(read_dump_stream(dump), 2))
            pair = next(ase.io.iread(
                str(SG / f"{system}_super_pairs.extxyz"), index=":1",
                format="extxyz"))
            q0 = frames[0]["pos_unwrapped"]
            q1 = frames[1]["pos_unwrapped"]
            v1 = frames[1]["vel"] * vscale
            v0 = frames[0]["vel"] * vscale
            np.testing.assert_allclose(
                pair.arrays["displacements"], q1 - q0, atol=1e-5)
            np.testing.assert_allclose(
                pair.arrays["update_velocities"], v1, atol=1e-7)
            self.assertFalse(np.allclose(
                pair.arrays["update_velocities"], v1 - v0, atol=1e-5))

    def test_atomicgraphdataset_and_model_absolute_velocity(self):
        from trajcast.data.dataset import AtomicGraphDataset
        from relational_transition import RelationalTransition

        frames = list(itertools.islice(
            read_dump_stream(ROOT / "reference_md/traj.water.ref_short"), 2))
        q0 = frames[0]["pos"]; q1 = frames[1]["pos"]
        v0 = frames[0]["vel"]; v1 = frames[1]["vel"]
        cell = frames[0]["cell"]
        z = np.where(frames[0]["type"] == 1, 8, 1)
        dq = minimum_image((q1 - q0).reshape(-1, 3), cell).reshape(-1, 3)
        atoms = ase.Atoms(numbers=z, positions=q0, cell=cell, pbc=True)
        atoms.new_array("velocities", v0)
        atoms.new_array("displacements", dq)
        atoms.new_array("update_velocities", v1)
        atoms.info["timestep"] = 5.0
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ase.io.write(str(td / "pair.extxyz"), atoms, format="extxyz")
            dataset = AtomicGraphDataset(
                root=str(td), name="label_test",
                cutoff_radius=6.0, files=["pair.extxyz"],
                atom_type_mapper={1: 0, 8: 1})
            graph = dataset[0].clone()
            self.assertTrue(torch.allclose(
                graph.update_velocities,
                torch.tensor(v1, dtype=graph.update_velocities.dtype),
                atol=1e-5))
            self.assertFalse(torch.allclose(
                graph.update_velocities,
                torch.tensor(v1 - v0, dtype=graph.update_velocities.dtype),
                atol=1e-5))
            self.assertTrue(torch.allclose(
                graph.displacements,
                torch.tensor(dq, dtype=graph.displacements.dtype),
                atol=1e-5))
        # Load frozen Water B checkpoint and verify predicted velocities are
        # absolute endpoint velocities, not velocity increments.
        payload = torch.load(
            ROOT / "runs/dsrt_c_v2_water_B_50k/best.pt",
            map_location="cpu", weights_only=False)
        cfg = payload["config"]
        model = RelationalTransition(
            cfg["model"], rms_targets=cfg["normalization"]["rms_targets"])
        model.load_state_dict(payload["model"])
        model.eval()
        graph = graph.clone().apply(
            lambda x: x.float() if x.is_floating_point() else x)
        targets_abs = graph.update_velocities.clone()
        velocities = graph.velocities.clone()
        with torch.no_grad():
            out = model(graph)
            err_abs = float((out["velocities"] -
                             targets_abs).square().mean().sqrt())
            err_delta = float((out["velocities"] -
                               (targets_abs - velocities)).square().mean().sqrt())
        self.assertLess(err_abs, err_delta,
                        (err_abs, err_delta))


if __name__ == "__main__":
    unittest.main(verbosity=2)
