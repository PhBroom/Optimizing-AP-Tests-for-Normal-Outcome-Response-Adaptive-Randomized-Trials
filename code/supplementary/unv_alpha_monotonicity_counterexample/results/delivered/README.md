# Delivered results: provenance

Production CSV read by `analyze/plot_unv_alpha_monotonicity_counterexample.R`.

Run executed on a single Linux compute node (200 CPUs) with Julia 1.11.5
(default environment, manifest SHA256 `f1f98991...`). SHA256 hashes recorded
inside delivered metadata correspond to the October 2026 production code
versions, with subsequent edits limited to documentation, comments, and default
arguments overridden in production.

| File | Produced by | Run finished (UTC) | SHA256 |
|---|---|---|---|
| `unv_alpha_monotonicity_counterexample.csv` | `experiments/unv_alpha_monotonicity_counterexample.jl` ($u = -6:0.1:6$, 20,000 trials per point) | 2026-10-21 23:40 | `07a2cf8a...` |

Because the log-odds AP statistic is a strictly monotone transform of the
probability scale with identical seeds, the resulting curve and the figure in
`../../plots/` are identical across both parameterizations.
