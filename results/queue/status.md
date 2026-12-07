# Queue status -- two-slot runner

* updated 15:16:09 local (2026-12-07T09:46:09Z UTC); state is saved on every transition, so a stop loses nothing
* slots 0/2 in use -- done=7, failed=2

| # | job | status | detail |
|---|---|---|---|
| 1 | `stage43` | **done** | stage 43 wavelength gate: 7-ch cache + 120 fits (GPU, already running) -- elapsed 42m46s -- external process exited (exit code not tracked) |
| 2 | `repro_runall` | **done** | repro run_all_v2 resume: stages 41,42,20,21,27,30 (GPU, already running) -- elapsed 1h35m -- external process exited (exit code not tracked) |
| 3 | `reports21` | **done** | reports: README + DATA_SOURCES + MODEL_CARD (post DEC-066) -- exit=0 -- elapsed 0m04s -- pid 28704 |
| 4 | `claims27` | **done** | claim-ledger verification -- exit=0 -- elapsed 0m02s -- pid 29924 |
| 5 | `completion30` | **done** | completion report (runs the full test suite internally) -- exit=0 -- elapsed 1m38s -- pid 21768 |
| 6 | `synthesis` | **done** | regenerate SYNTHESIS_REPORT (stage-43 verdict wording) -- exit=0 -- elapsed 0m02s -- pid 28708 |
| 7 | `gate` | **done** | final gate: lint + types + tests -- exit=0 -- elapsed 1m30s -- pid 30944 |
| 8 | `compare_exact` | **failed** | repro comparison, exact (DEC-044 verdict) -- exit=1 -- elapsed 1m53s -- pid 30080 |
| 9 | `compare_tol` | **failed** | repro comparison, DEC-045 tolerance (14-cell attribution) -- exit=1 -- elapsed 1m54s -- pid 31504 |

Recent events:

* 2026-12-07T09:39:29Z `compare_exact` failed -- exit=1
* 2026-12-07T09:39:29Z `compare_tol` blocked -- a dependency did not finish
* 2026-12-07T09:44:14Z `compare_exact` re-queued -- --retry-failed
* 2026-12-07T09:44:14Z `compare_tol` re-queued -- --retry-failed
* 2026-12-07T09:44:14Z `compare_exact` start -- pid 30080: C:\Users\ROG STRIX\AppData\Local\Programs\Python\Python313\python.exe scripts/compare_results.py
* 2026-12-07T09:44:15Z `compare_tol` start -- pid 31504: C:\Users\ROG STRIX\AppData\Local\Programs\Python\Python313\python.exe scripts/compare_results.py --tolerance 1e-12
* 2026-12-07T09:46:07Z `compare_exact` failed -- exit=1
* 2026-12-07T09:46:09Z `compare_tol` failed -- exit=1

Cmd-job logs: `results/queue/logs/<job>.log`.
