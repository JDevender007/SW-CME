# Phase 10 — Multimodal Final Evaluation (2026-12-09)

Stage 52 (DEC-085/086) completed the ablation set on identical stage-47 rows
(usable target + causal daily frame ≤ 24 h old), frozen ridge/LightGBM forms,
direct targets, paired 24-row block-bootstrap vs the OMNI anchor, test read once.

## Ablation tally (20 cells per form-arm; help = significant ΔMAE > 0 for the arm)

| Form | Arm | Help | Hurt | Neutral | Reading |
|---|---|---:|---:|---:|---|
| ridge | aia193 only | 0 | 20 | 0 | images alone ≪ OMNI |
| ridge | aia211 only | 0 | 20 | 0 | images alone ≪ OMNI |
| ridge | aia193211 | 0 | 20 | 0 | images alone ≪ OMNI |
| ridge | omni+aia | 0 | 20 | 0 | reproduces stage-47 harm |
| ridge | omni+cme | 0 | 11 | 9 | CME features ~neutral-negative |
| ridge | aia+cme | 0 | 20 | 0 | no OMNI ⇒ no skill |
| ridge | full | 0 | 20 | 0 | union hurts |
| lightgbm | aia193 only | 0 | 20 | 0 | images alone ≪ OMNI |
| lightgbm | aia211 only | 0 | 19 | 1 | images alone ≪ OMNI |
| lightgbm | aia193211 | 0 | 20 | 0 | images alone ≪ OMNI |
| lightgbm | omni+aia | 0 | 20 | 0 | reproduces stage-47 harm |
| lightgbm | omni+cme | 3 | 10 | 7 | 3 helps are +0.003…+0.028 units (noise-scale) |
| lightgbm | aia_cme | 0 | 20 | 0 | no OMNI ⇒ no skill |
| lightgbm | full | 0 | 19 | 1 | union hurts |

Median ΔMAE (arm − OMNI, mixed units): image-only arms ≈ −1.1…−1.2; omni_cme ≈ 0.00…−0.01;
full ≈ −0.08…−0.09. Feature counts: omni 64 · aia193/211 129 each · aia193211 257 ·
omni_aia 321 · omni_cme 69 · aia_cme 262 · full 326.

## Prior fusion evidence (preserved, not overwritten)
- Stage 23 (OMNI+CME in-transit, residual, seeds): Vsw degrades +0.08/+0.24/+0.51 km/s
  at +6/+12/+24 h (X-001 rejected). Stage 52's direct-form omni_cme arm agrees in sign.
- Stages 34–43 (conv fusion): stage 34 = 0 material wins / 7 losses; per-parameter
  verdicts reject Vsw & Bz, keep |B| & Np; cadence/window/resolution/capacity/FOV/channel
  probes all measured and excluded as explanations. Committed results only (corpus removed).
- Stage 47 (thin fusion): 40/40 paired deltas negative — reproduced exactly by
  stage 52's omni_aia arm (20/20 hurt, both forms).

## Five-branch architecture: documented stop (DEC-085)
A five-branch network (OMNI temporal encoder, AIA-193 CNN, AIA-211 CNN, CME catalogue MLP,
LASCO CNN, attention/gated fusion, multi-task heads) is **not implementable honestly** on
the frozen data:
- LASCO branch: 0/89 test events covered → no evaluable test rows for that branch.
- Arrival-time head: 177 primary labels total (79/9/89) — no training set for a deep head.
- AIA 6-hourly corpus absent (daily cache only); event-cadence imagery unavailable.
- Every simpler fusion already measured negative; complexity cannot create information
  (stage-33 ceiling) and stage-50/51 show added capacity hurts.
Building it anyway would be architecture theatre. **Status: NOT AVAILABLE (data), STOP.**

## Verdict
**PASS (evaluated): the multimodal question is closed negatively with complete ablations.**
No fusion variant improves the frozen forms on identical rows; the three
noise-scale LightGBM+CME cells (+0.028 km/s max) are recorded, not adopted.
