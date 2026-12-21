# Delivered results: provenance

Production outputs of the fixed-$q$ certificate validation (stress test), read
by `analyze/plot_results.R`. The LaTeX fragments written by
`analyze/analyze_results.jl` are in `../../tables/`.

Run executed on a single Linux compute node (199 workers) with Julia 1.11.5
using `code/Optimization/.venv/julia_env` (`Project.toml` SHA256 `7ad2cdbc...`,
packages from the default environment with `Project.toml` SHA256 `f1f98991...`).
SHA256 hashes recorded inside `frozen_manifest.toml` and `locked_q_manifest.toml`
correspond to the October 2026 production code versions, with subsequent edits
limited to documentation, comments, console labels, the default results folder
of `analyze/plot_results.R`, the wording of generated LaTeX fragments, and
default arguments overridden in production.

| File | Contents | SHA256 |
|---|---|---|
| `summary.csv` | one row: pilot, confirmation, and certificate summary | `bfc993d5...` |
| `certifications.csv` | 1,000 certificates (CERT, pass, max node rate, seed) | `cf4e98d7...` |
| `frozen_manifest.toml` | config, seeds, and source hashes fixed before the pilot | `54f84280...` |
| `locked_q_manifest.toml` | fixed $q$ and the hashes it was locked with | `08559d07...` |

Produced by `experiments/prepare_experiment.jl`, `experiments/run_calibration.jl`,
and `analyze/analyze_results.jl` (manifest written 2026-10-21 23:41 UTC, run
finished 2026-10-22 01:20 UTC). Settings: 360 locations x 100,000 trials per
certificate, neighbour tail $\delta/2 = 0.0125$, 200,000 pilot trials, 500,000
confirmation trials, 1,000 repetitions.

Key results: fixed $q = 1.250246$ (log-odds scale, equal to `logit(0.777342)`),
confirmation rejections 13,566 of 500,000 (rate 0.027132, one-sided 99%
Clopper-Pearson interval 0.026600 to 0.027671), 0 of 1,000 certificates passed
(one-sided 95% upper bound 0.002991), mean CERT 0.031555 (SD 0.000179).
