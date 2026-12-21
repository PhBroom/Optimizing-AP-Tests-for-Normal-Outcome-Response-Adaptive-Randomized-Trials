# Delivered results: provenance

Production CSVs read by the scripts in `simulation_studies/analyze/`.

Runs executed on a single Linux compute node (200 CPUs) with Julia 1.11.5
(default environment, manifest SHA256 `f1f98991...`). SHA256 hashes recorded
inside delivered metadata correspond to the October 2026 production code
versions, with subsequent edits limited to documentation, comments, and default
arguments overridden in production.

| File | Produced by | Run finished (UTC) | SHA256 |
|---|---|---|---|
| `simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new.csv` | `experiments/simulate_prior_differences_unkv_tp.jl` (544 configurations $c \times \mathrm{ESS}_0 \times m$, 50,000 trials, 1,000 re-randomizations, 2,000 bootstrap replicates) | 2026-10-21 16:10 | `777cc46d...` |
| `simulation_prior_differences_unkv_burn_in_new_new.csv` | `experiments/simulate_prior_differences_unkv_burn_in.jl` (2,380 configurations $N_{\mathrm{init}} \times \mathrm{ESS}_0 \times m$ at $c = 1$, 50,000 trials, 1,000 re-randomizations, 2,000 bootstrap replicates) | 2026-10-21 23:29 | `328ecde8...` |
