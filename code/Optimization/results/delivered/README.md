# Delivered results: provenance

Production CSVs read by every R script in `Optimization/analyze/` and by the
Shiny app.

All runs executed on a single Linux compute node (200 CPUs per job) with Python
3.12.3 and Julia 1.11.5. SHA256 hashes recorded inside the delivered CSVs
correspond to the October 2026 production code versions (`production_config.json`
`2a601f38...`, AP backend `0cf82de1...`, certificate backend `bbc64152...`,
randomization-test backend `718dfea9...`), with subsequent edits limited to
documentation, comments, and default arguments that production passes explicitly.

`pipeline_status = final_power_failed` marks a design whose final worst-case
power lies below `0.80 - 1.96 * MCSE`. It is retained as a diagnostic only and
does not change the selection: 6 of 99 AP designs (final power from 0.7865) and
9 of 99 randomization-test designs (final power from 0.7872).

| File | Produced by | Run finished (UTC) | SHA256 |
|---|---|---|---|
| `method_comparison_ap.csv` | `experiments/hyperopt_grid_ap.py --phase all` (90 cells, search + staged Lipschitz certificate, 360 locations x 100,000 trials per stage) | 2026-10-21 12:45 | `97190557...` |
| `method_comparison_ap_k0.csv` | `experiments/hyperopt_k0_ap.py --phase all` (9 cells at k = 0, verification 100,000 trials, no certificate) | 2026-10-21 12:48 | `5d62c5d5...` |
| `ess_variability_ap.csv` | `experiments/ess_variability_ap.py --phase all` (k = 0.2, ESS_0 = 5, 50 repeated runs, each certified) | 2026-10-21 14:12 | `972e5491...` |
| `method_comparison_randomization_test.csv` | `experiments/hyperopt_grid_randomization_test.py --phase all` (90 cells, 500 evaluations x 10,000 search trials, verification 100,000 trials) | 2026-10-24 16:56 | `e251511a...` |
| `method_comparison_randomization_test_k0.csv` | `experiments/hyperopt_k0_randomization_test.py --phase all` (9 cells at k = 0, verification 100,000 trials) | 2026-10-24 19:14 | `b1a8b893...` |

Running the drivers locally writes matching side tables (`<stem>_evaluations.csv`,
`<stem>_certificate_stages.csv`) to `../generated/`.
