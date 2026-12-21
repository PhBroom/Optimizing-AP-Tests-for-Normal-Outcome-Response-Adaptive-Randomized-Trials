# Delivered results: provenance

| File | Produced by | Run finished (UTC) | SHA256 |
|---|---|---|---|
| `ap_pstar_k0.1_ess2_nt50000_seed1_summary.csv` | `experiments/render_pstar.jl` (raw sample, 199 workers), then `analyze/ap_pstar_distribution_plot.R` (summary and figure) | 2026-10-24 21:50 | `baa16909...` |

Design: certified AP design for grid cell $k = 0.1$, $\mathrm{ESS}_0 = 2$ from
`Optimization/results/delivered/method_comparison_ap.csv` (`final_p_star`
0.7743). Alternative scenarios use common-mean centres $0$ and $\pm k\sigma$
with 50,000 trials each and seed 1. The summary reports, per scenario and
pooled, the mean realized proportion $P^*_T = N_1/T$ and the share of trials
with $P^*_T < 0.5$ (fewer than half of the patients on the superior arm).

Run executed with Julia 1.11.5 (default environment, manifest SHA256
`f1f98991...`). SHA256 hashes recorded inside delivered files correspond to the
October 2026 production code versions, with subsequent edits limited to
documentation, comments, and default arguments overridden in production. The raw
sample (`results/generated/ap_pstar_k0.1_ess2_nt50000_seed1.csv`, SHA256
`e4792d92...`, 12 MB) is a cache and is not shipped.
