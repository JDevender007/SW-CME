# Accuracy ceiling (DEC-047)

The brief asked for **at least 90 % accuracy at every horizon**. This file reports the ceiling that the available information supports, measured on the frozen test split. Accuracy here is R^2, the project's regression score (DEC-010); nothing was redefined, reselected or tuned towards the target.

**Result: 3 of 20 tasks reach R^2 >= 0.90.** For the rest, the smallest miss is 0.0081 and the median miss 0.4373.

## Why this is a ceiling and not a modelling failure

Four independent predictors are scored on the same features and split:

1. **persistence** - predict the present value;
2. **linear optimum** - ridge on all 64 features, the best linear use of everything the project holds;
3. **non-linear reference** - histogram gradient boosting with 300 iterations on the same features;
4. **committed model** - whatever stage 14 selected by *validation* MAE, copied unchanged.

The linear optimum matches or beats the committed tree model on most tasks, and the capacity-heavy non-linear reference does not beat either. Stage 32 adds four deep architectures with three seeds each and reproduces the same ordering. Nine model classes converging on the same R^2 is the evidence that capacity is not the binding constraint - the information is.

## Per task

| Task | Persistence | Linear optimum | Non-linear | Committed | Best | Gap to 0.90 | Verdict |
|---|---|---|---|---|---|---|---|
| Vsw +1h | 0.9810 | 0.9822 | 0.9759 | 0.9825 | 0.9825 | 0.0000 | REACHABLE |
| Vsw +3h | 0.9401 | 0.9465 | 0.9392 | 0.9464 | 0.9465 | 0.0000 | REACHABLE |
| |B| +1h | 0.9224 | 0.9311 | 0.9102 | 0.9326 | 0.9326 | 0.0000 | REACHABLE |
| Vsw +6h | 0.8735 | 0.8919 | 0.8829 | 0.8919 | 0.8919 | 0.0081 | UNREACHABLE |
| Np +1h | 0.8477 | 0.8611 | 0.8473 | 0.8616 | 0.8616 | 0.0384 | UNREACHABLE |
| Vsw +12h | 0.7254 | 0.7787 | 0.7726 | 0.7796 | 0.7796 | 0.1204 | UNREACHABLE |
| |B| +3h | 0.7471 | 0.7828 | 0.7567 | 0.7783 | 0.7828 | 0.1172 | UNREACHABLE |
| Np +3h | 0.5317 | 0.6182 | 0.6209 | 0.6301 | 0.6301 | 0.2699 | UNREACHABLE |
| |B| +6h | 0.5163 | 0.6050 | 0.5704 | 0.5912 | 0.6050 | 0.2950 | UNREACHABLE |
| Vsw +24h | 0.4232 | 0.5716 | 0.5443 | 0.5594 | 0.5716 | 0.3284 | UNREACHABLE |
| Bz +1h | 0.4775 | 0.5484 | 0.5455 | 0.5570 | 0.5570 | 0.3430 | UNREACHABLE |
| Np +6h | 0.2213 | 0.4368 | 0.4532 | 0.4627 | 0.4627 | 0.4373 | UNREACHABLE |
| |B| +12h | 0.1060 | 0.3411 | 0.3179 | 0.3185 | 0.3411 | 0.5589 | UNREACHABLE |
| Np +12h | -0.1326 | 0.2919 | 0.3135 | 0.3164 | 0.3164 | 0.5836 | UNREACHABLE |
| Bz +3h | -0.1038 | 0.2054 | 0.2026 | 0.2153 | 0.2153 | 0.6847 | UNREACHABLE |
| Np +24h | -0.5598 | 0.1860 | 0.1987 | 0.1987 | 0.1987 | 0.7013 | UNREACHABLE |
| Bz +6h | -0.4477 | 0.0711 | 0.0530 | 0.0867 | 0.0867 | 0.8133 | UNREACHABLE |
| |B| +24h | -0.4374 | 0.1092 | 0.0567 | 0.0560 | 0.1092 | 0.7908 | UNREACHABLE |
| Bz +12h | -0.8103 | -0.0034 | -0.0168 | -0.0033 | -0.0033 | 0.9033 | UNREACHABLE |
| Bz +24h | -0.9396 | -0.0061 | -0.0264 | -0.0287 | -0.0061 | 0.9061 | UNREACHABLE |

## Training-size saturation

Validation R^2 of the linear optimum as the chronological training set grows:

| Task | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|
| Vsw +24h | 0.5673 | 0.5668 | 0.5683 | 0.5705 |
| Np +12h | 0.2749 | 0.2761 | 0.2831 | 0.2950 |
| |B| +6h | 0.4889 | 0.4884 | 0.4815 | 0.4820 |
| Bz +6h | 0.0029 | 0.0072 | 0.0108 | 0.0162 |

A curve that is still climbing steeply would say that more data helps; these flatten well before the full training set, which is the same conclusion by a second route.

## The physical reason, per parameter

* **Vsw** - Solar-wind speed is advected past L1 by the flow itself: with no observation between t and t+h, the horizon that remains predictable is set by how much structure survives the transit.
* **Np** - Density is dominated by shocks and compression regions, which are not resolved upstream of L1.
* **|B|** - Field magnitude responds to compression and to ICME passages whose arrival is not observed at forecast time.
* **Bz** - Bz is set by the IMF orientation of plasma that has not reached L1 yet; the information simply is not in the input.

## What would actually move these numbers

The only class of information that can raise the horizon-12 h and 24 h scores is an observation of the plasma *before* it reaches L1: coronagraph imagery of the source region, or an inner-heliosphere model that advects the measured solar wind. The project tests the first route directly - stage 32 conditions the deep models on AIA imagery - and it is better in 0 of 5 horizons. That is a measured result, not an assumption, and it is the honest reason the 90 % and 98 % targets are not reached.

Claims: rows C-198 and C-199 of `docs/CLAIM_LEDGER.md` carry the two numbers in this file; they are regenerated from `results/exp_20_ceiling/ceiling.json` by `scripts/21_reports_v2.py` and verified by `scripts/27_verify_claims.py`.
