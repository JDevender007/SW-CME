# Phase 6 — Optional Experiment Decisions (2026-12-11)

Assessments only — none executed in this finalization. Each entry: hypothesis,
expected contribution, required data, runtime/hardware, evaluation design,
leakage risk, and a recommendation.

## 1. C3-only arm (base + C3, no LASCO)
- **Hypothesis:** C3 (2.5–15 R☉) carries propagation-relevant structure C2 misses.
- **Expected contribution:** low. Stage 56 measured the union (LASCO+C3 vs LASCO):
  LightGBM Δ +0.74 h n.s. A C3-only arm would most likely sit between base and union.
- **Data:** already held (5,628 verified frames + extracted features).
- **Runtime:** ~5 min (features exist; two fits).
- **Leakage risk:** none beyond stage-53 protocol (event-time join, frozen forms).
- **Recommendation:** SKIP unless a reviewer specifically asks — the union-arm null
  already bounds any C3-only effect at noise scale.

## 2. STEREO +72 h window variant
- **Hypothesis:** later frames (closer to arrival) carry more propagation signal.
- **Expected contribution:** very low. +24 h (DEC-096) was null (Δ −0.98 h, CI incl. 0)
  on 83 events; +48 h (DEC-098) also null. +72 h shrinks the evaluable subset
  (transit > 72 h) toward slow events and adds selection bias.
- **Data:** held. **Runtime:** ~15 min. **Leakage risk:** moderate design risk —
  issue time must stay pre-arrival per event, hence the transit>72 subset rule.
- **Recommendation:** SKIP. Two windowed designs already bound the STEREO effect at ~0.

## 3. STEREO-B headline arm
- **Hypothesis:** B-viewpoint geometry (pre-2014 separation) deprojects CME direction.
- **Expected contribution:** low for the frozen test (B coverage ends 2014; test events
  2020+ have no B frames at all) — a B-headline arm is **not estimable on test** by
  construction; it could only be evaluated on train/val eras.
- **Data:** held (542 verified B frames, extracted).
- **Recommendation:** SKIP for handover; revisit only with a train-era study design.

## 4. ENLIL / WSA ambient-profile drag model
- **Hypothesis:** a modelled ambient wind profile (vs single measured w(t0)) improves
  drag-based transit estimates.
- **Expected contribution:** uncertain; stage-58 drag already loses to climatology
  (MAE 21.3 h vs 13.7 h median) with measured w — better w alone is unlikely to
  close a 7.5 h gap, and ENLIL runs need licensed model access/inputs not held.
- **Data required:** ENLIL/WSA background wind fields per event (external acquisition,
  new pipeline). **Runtime:** days to acquire + integrate.
- **Leakage risk:** low if profiles are issue-time causal; high implementation risk.
- **Recommendation:** DEFER — future-work item for a follow-up project, not this handover.

## Standing guidance
Extensions 1–3 are cheap but evidence-bounded at ~0 by stages 52–58; extension 4 is
the only one with genuinely new information and the heaviest cost. None is required
for handover. Any execution needs its own pre-registered decision (DEC-095 pattern).
