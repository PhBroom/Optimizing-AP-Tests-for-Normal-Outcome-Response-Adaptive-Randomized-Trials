# simulation_studies

Broad prior-difference simulation studies under unknown variance and the $p^*$
vs. power grid figures built from them. This is the descriptive companion to
`Optimization/`: it maps how patient benefit and power vary with the prior
location $m_{0,i}$, prior ESS, tuning parameter $c$, and burn-in
$N_{\mathrm{init}}$.

```
simulation_studies/
├── experiments/   two Julia sweeps (Distributed, workers from JULIA_NUM_WORKERS)
├── functions/     functions_unkv_new_new.jl, shared unknown-variance backend
├── analyze/       R analyses: read results/delivered/, write plots/
├── results/
│   ├── delivered/ the two production sweeps (October 2026), never changed
│   └── generated/ write target for your own runs, ships empty
└── plots/         generated figures (slices, two-panel paper figures, p* vs. power grids)
```

| Delivered file | Produced by |
|---|---|
| `simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new.csv` | `experiments/simulate_prior_differences_unkv_tp.jl` |
| `simulation_prior_differences_unkv_burn_in_new_new.csv` | `experiments/simulate_prior_differences_unkv_burn_in.jl` |

## Run

Set `JULIA_NUM_WORKERS` to match available CPU cores (production runs used a
200-core node):

```bash
JULIA_NUM_WORKERS=8 julia experiments/simulate_prior_differences_unkv_tp.jl
JULIA_NUM_WORKERS=8 julia experiments/simulate_prior_differences_unkv_burn_in.jl
Rscript analyze/analyze_simulation_study.R
```

For a quick smoke run, set `SIM_N_TRIALS`, `SIM_N_RANDOMIZATIONS`, and
`SIM_N_BOOT` (production values: 50000, 1000, 2000). The output file then ends
in `_smoke.csv`.

The R script resolves its own directory, reads `results/delivered/`, and writes
its figures to `plots/`. To analyze your own run, point its two `read.csv` lines
at `results/generated/`.

Requires R with `tidyverse`, `gridExtra`, `reshape2`, and `ggpubr`. Figures are
written as vector PDFs via `cairo_pdf`.

The Shiny viewer in `shiny_app/` reads the same two delivered CSVs for its
simulation-study tab.
