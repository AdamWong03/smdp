# Implementation diff

## Model code

**No model-code diff exists.** The authorized antisymmetric edge-momentum
candidate was not implemented because the mechanism gate returned NO-GO.

The preserved R3 files are byte-identical to the snapshot baseline:

| file | SHA-256 | identical to snapshot |
|---|---|---|
| `relational_transition.py` | `973722873de1fee30ba5e88831b055bc1bcc2e8fdad2d172fad4aff873014551` | yes |
| `train_relational.py` | `d305534209dfd1db342a5577f7b86ff95c116c1bab1ca9c9e21b705ed7ee1f74` | yes |
| `rollout_relational.py` | `9c6daac8cc112ea6d6c59155975bb6c267781be792789982298f724da8e60767` | yes |
| `relational_inference.py` | `bfa6f4d2b037d6e1b1b57eb73e862af3ed28866f9e3c9dfafd6b5c28467fb555` | yes |
| `periodic.py` | `0d204ab0c8fb3cf5250f35c1a59019dbfee5f5e14aa96dd55e72302d46474fb8` | yes |
| `validation_energy.py` | `caa4a3494c12f78e108597eb087f0b430ab87b9dbe12984fbb8ccca8dda6e499` | yes |
| `analysis_tasks.py` | `468c05ab548c8c8d10422523e14334257e367db29abe477371a38853dbbd73f5` | yes |
| `analyze_water.py` | `14213ee6286a14c958c90932c4ba6bf5fe3e1167e87a03d37b3cbf92d3cead11` | yes |

The exact audit is in `diagnosis/model_code_hashes.json`.

## Diagnostic-only additions

These files implement the frozen-model gate and do not alter R3 inference or
training:

| file | SHA-256 |
|---|---|
| `code/momentum_common.py` | `7c2a690612abeeea55cc3f30e07f77cc0a50e72b6cd6472c3b2f714bb4cfe12c` |
| `code/gate_a.py` | `45417c739529684c2d7533308e71f4f7317c9b6ea51144b5cecff98584caf65c` |
| `code/gate_b_reference.py` | `418b2ff3f721cdcf0d71e2754f711435bc0b5962cf4a613540844e3462237638` |
| `code/gate_b_models.py` | `feaf262e46fc632abadfcc4fdb1f019400c92635002bdbed35cc4bfd28b3fe92` |
| `code/gate_c.py` | `734d3c0700302162c39137a9e0d7e2f81da2708f9fb8c27a5c96e40f7da53c33` |

They import the preserved R3 modules read-only. No checkpoint was modified.

## Proposed candidate (not implemented)

For the record, the authorized design would have replaced the node-wise
velocity updates in `GatedGeometryRelationalBlock` with an antisymmetric edge
impulse

\[
J_{ij}=\tfrac12(\tilde J_{ij}-\tilde J_{ji}),\qquad J_{ij}=-J_{ji},
\]

decoded through atomic masses, while retaining the proposal/refinement heads,
position parameterization, relation conditioning, cutoff, horizon, endpoint
loss, and CSVR. Reverse periodic edges would be paired explicitly. No such code
was written, no head was initialized, and no optimizer step was taken.

## Implementation audit

- Reverse-edge pairing on a real water graph: 7,270/7,270 edges matched, zero
  residual in `d0 + d0_reverse`.
- Model total linear momentum: input 3.4×10⁻⁷, output 3.9×10⁻⁷ (numerical
  precision); output finite.
- CMIS comparison: archived CMIS is a standalone 4-mode analytic
  impulse-segment architecture with mode embeddings, midpoint geometry, and a
  separate phase integrator. The authorized candidate would have shared only
  the antisymmetric pair-impulse concept; it would not have reproduced CMIS.
