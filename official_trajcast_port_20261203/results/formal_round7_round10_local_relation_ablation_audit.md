# ROUND10_LOCAL_RELATION_ABLATION_AUDIT

Round 10 section 4: audit of historical current-only / predicted-future and
local proposal/refinement controls, and decision on whether a new local
current-only ablation is needed.

## 1. Final model local conditioning

All final DSRT-C v2 Water A/B/C checkpoints use the default local refinement
conditioning `relation_conditioning = predicted_future`:

- proposal stage: two local blocks; proposal head predicts candidate endpoint;
- refinement stage: two local blocks conditioned on predicted-future edge
  geometry/velocity relations; correction head produces final endpoint;
- loss: mass-weighted endpoint + `0.02 ×` proposal loss;
- A has `collective_context = off` (2,357,616 parameters);
  B/C add only the spectral collective module (`spectral_future` /
  `spectral_current`; 2,365,642 parameters).

Thus A/B/C isolate the spectral collective module and its phase
(`off` vs `future` vs `current`), not the local predicted-future design.

## 2. Historical matched local ablation

`CURRENT_ONLY_CONTROL.md`, `MECHANISM_ANALYSIS.md`, and configs:

| field | Full (`dsrt_official_water_5fs_6A_mass`) | Current-Only (`..._current_only`) |
|---|---|---|
| `relation_conditioning` | `predicted_future` (default) | `current_only` |
| architecture / block type | `geometry_gated`, 2 proposal + 2 refinement | identical |
| parameters | 2,357,616 | 2,357,616 |
| data split | official Water 5 fs, 5000/1250/1000 | identical |
| seed | 20261204 | identical |
| cutoff / horizon / channels | 6 Å / 5 fs / 192-48-96-16 | identical |
| loss / proposal weight | mass-weighted endpoint, 0.02 | identical |
| optimizer / schedule | AdamW AMSGrad, LR 3e-4, 5k warmup, cosine to 1e-5 | identical |
| training budget | 250,000 updates / 400 epochs | identical |
| selection | official VAL endpoint only | identical |

Config diff is exactly one model key (`relation_conditioning`). SHA-256:

- Full config `786fde214cacf1e9d2d00250e7513137c663df09b1cd1257d8de9c3bcb43da3e`
- Current-Only config `5b995743c29cae99c16c50877c6b19570b6c5a485ec7acf087dd80cfe087efbd`
- Full `best.pt` `c13b90565396d30b07a5734fe90b067f04accb35452d4ca41ab7d4ab3859b7c6`
- Current-Only `best.pt` `45cfcd2502d692eab48019ca53b309b51cc007d039f3dd0ed8de04fe9bd25bb9`

Completed matched endpoint/proposal/refinement results (already reported in
`CURRENT_ONLY_CONTROL.md`):

| metric | Full | Current-Only | Current/Full |
|---|---:|---:|---:|
| final position RMSE (Å) | 4.5063e-4 | 4.7236e-4 | 1.048 |
| final velocity RMSE (Å/fs) | 1.6022e-4 | 1.7678e-4 | 1.103 |
| proposal position RMSE (Å) | 1.9577e-3 | 1.8413e-3 | 0.940 |
| proposal velocity RMSE (Å/fs) | 6.9683e-4 | 6.2678e-4 | 0.900 |
| proposal→final position gain | 77.0% | 74.4% | — |
| proposal→final velocity gain | 77.0% | 71.8% | — |
| 0.5 ns val0 O–O RDF RMSE | 0.0328 | 0.0508 | +54.9% |
| 0.5 ns val0 block D (Å²/ps) | 0.1476 ± 0.0416 | 0.1032 ± 0.0170 | −30.1% |
| 0.5 ns val600 block D (Å²/ps) | 0.1454 | 0.1069 ± 0.0179 | −26.5% |

Interpretation: removing local future conditioning leaves proposal accuracy
slightly better, but lowers refinement gain and degrades long-time RDF and
transport on two independent initial states.

## 3. Strict comparability decision

- **Strictly comparable:** the historical Full vs Current-Only pair itself
  (architecture, parameter count, data, loss, optimizer schedule, seed,
  budget, and VAL-only selection all matched). It is the correct local
  relation ablation for the frozen base architecture from which final A/B/C
  were continued (final A is the ordinary 50k continuation of the frozen v1
  Full model with `collective_context = off`).
- **Not strictly comparable to final A's 50k continuation:** the historical
  pair was trained 250k from scratch; final A/B/C are 50k continuations with a
  lower LR schedule and (for B/C) a spectral module. The historical pair does
  not include a 50k-continuation current-only sibling.

**Decision:** reuse the existing parameter-matched Full vs Current-Only pair
as the local dynamic-relation evidence; no new training is launched in Round
10 because the necessary matched local predicted-future vs current-only
comparison already exists, and adding a new architecture/loss or a third
training branch is outside the scope. The paper/report must state the
comparability boundary explicitly: local relation design is validated at the
matched 250k base budget; final A/B/C validate spectral collective context on
top of that local design. If a reviewer specifically requires a
50k-continuation-level local ablation, the exact minimal config would be
`configs/dsrt_c_v2_water_A_50k.json` plus
`model.relation_conditioning = "current_only"` (same 2,357,616 parameters,
same seed/data/loss/50k budget); it is not needed to establish the existing
local-design claim.

No new model implementation or auxiliary loss was introduced.
