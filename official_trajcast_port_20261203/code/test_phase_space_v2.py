"""Regression tests for corrected phase-space probe basis (v2).

No training; no TEST split:
  1. 3 real probe patterns produce an orthonormal float64 basis with
     |QQ^T-I| < 1e-10 and explicit rank/residual diagnostics;
  2. a linearly dependent fourth pattern (v1 mixed pattern) raises instead of
     silently normalising its floating-point residual;
  3. a near-zero pattern raises;
  4. S0 from the orthonormal basis satisfies max|S0-Omega_probe| < 1e-10
     and the full symplectic probe saves Sk/A/S0/cross-block fields.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics_v2 as V2


class ZeroVelocityMap(torch.nn.Module):
    def forward(self, data):
        return {
            "displacements": torch.zeros_like(data.pos),
            "velocities": torch.zeros_like(data.velocities),
        }


def main():
    cfg = json.loads(V2.CONFIG.read_text())
    train_graphs, val_graphs = V2.PSD.load_probe_graphs()
    ref = train_graphs[0]
    names, Q, diag = V2.build_probe_patterns_v2(ref)
    assert names == list(V2.PATTERN_NAMES)
    assert Q.shape[0] == 3
    assert diag["orthonormality_max_abs_err"] < 1e-10
    assert diag["rank"] == 3
    assert min(diag["pre_normalization_residual_norms"]) > 1e-6

    raw = V2._raw_probe_patterns(ref)
    dependent = dict(raw)
    dependent["local_collective_mixed"] = (
        raw["local_internal"] + 0.85 * raw["long_wave_collective"]
    )
    raised_dependent = False
    try:
        V2.orthonormalize_pattern_patterns(
            dependent,
            ["local_internal", "local_rotation", "long_wave_collective",
             "local_collective_mixed"],
        )
    except ValueError as exc:
        raised_dependent = "linearly dependent" in str(exc) or "residual" in str(exc)
        dep_msg = str(exc)
    assert raised_dependent, f"dependent pattern was not rejected: {dep_msg}"

    raised_zero = False
    try:
        V2.orthonormalize_pattern_patterns(
            {"a": np.zeros(12), "b": np.eye(1, 12, 1)[0]}, ["a", "b"]
        )
    except ValueError as exc:
        raised_zero = "near-zero" in str(exc) or "degenerate" in str(exc)
        zero_msg = str(exc)
    assert raised_zero, f"near-zero pattern was not rejected: {zero_msg}"

    sym = V2.symplectic_probe_v2(ZeroVelocityMap(), ref, Q, names, eps=0.02,
                                 k_steps=(1, 2, 4))
    assert sym["s0_expected_max_abs_err"] < 1e-10
    assert sym["s0_check_pass"] is True
    for k in (1, 2, 4):
        kk = f"k{k}"
        assert "Sk" in sym[kk] and "A" in sym[kk]
        assert len(sym[kk]["Sk"]) == 6 and len(sym[kk]["Sk"][0]) == 6
        assert len(sym[kk]["cross_pattern_blocks"]) == 3
        assert len(sym[kk]["cross_pattern_block_matrices"]) == 3
    result = {
        "pattern_names": names,
        "basis_diagnostics": diag,
        "s0_expected_max_abs_err": sym["s0_expected_max_abs_err"],
        "s0_check_pass": sym["s0_check_pass"],
        "dependent_input_rejected": raised_dependent,
        "dependent_error": dep_msg,
        "near_zero_rejected": raised_zero,
        "near_zero_error": zero_msg,
        "tensor_saved_fields": ["S0", "S0_expected", "k1/k2/k4 Sk", "A", "cross_pattern_blocks"],
        "all_pass": True,
    }
    out = V2.OUT / "regression_test_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
