# Delivered results: provenance

Production CSV read by `analyze/alpha_inflation_misspec_analyze.R`.

Run executed on a single Linux compute node (200 CPUs) with Julia 1.11.5
(default environment, manifest SHA256 `f1f98991...`). SHA256 hashes recorded
inside delivered metadata correspond to the October 2026 production code
versions, with subsequent edits limited to documentation, comments, and default
arguments overridden in production.

| File | Produced by | Run finished (UTC) | SHA256 |
|---|---|---|---|
| `alpha_inflation_misspec.csv` | `experiments/alpha_inflation_misspec.jl` (shift grid $u = -1:0.1:1$, 50,000 trials, 1,000 re-randomizations) | 2026-10-21 23:39 | `42cab22d...` |

`crit_val_AP` is stored on the log-odds scale (3.2642 = logit(0.9632)). The
randomization test uses the Welch statistic with the integer rounding rule
(`*_randomization_test` columns).
