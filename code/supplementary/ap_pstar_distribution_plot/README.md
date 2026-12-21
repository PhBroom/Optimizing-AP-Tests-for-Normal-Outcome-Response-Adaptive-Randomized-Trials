# ap_pstar_distribution_plot

Standalone version of the Shiny app plot showing the realized allocation of
the certified AP design at $k = 0.1$, $\mathrm{ESS}_0 = 2$.

For each robustness scenario under $H_A$, the plot shows the distribution of the
realized proportion

$$
P^*_T = N_1 / T
$$

of patients allocated to arm 1 (the better arm). The vertical line marks the
expected value $p^*$ (`final_p_star`) from
`Optimization/results/delivered/method_comparison_ap.csv`.

## Running the plot

```bash
cd code/supplementary/ap_pstar_distribution_plot
Rscript analyze/ap_pstar_distribution_plot.R
```

To generate the raw sample directly with Julia before plotting (using
`JULIA_NUM_WORKERS` to control parallelism):

```bash
JULIA_NUM_WORKERS=8 julia experiments/render_pstar.jl
Rscript analyze/ap_pstar_distribution_plot.R
```

Without a precomputed raw sample, the R script computes the sample itself on 8
workers. Settings are defined in the `ALL_CAPS` block at the top of
`analyze/ap_pstar_distribution_plot.R` (production default: 50,000 trials per
scenario).

The figure is stored in `plots/` and its summary (share of trials with
$P^*_T < 0.5$ per scenario and pooled) in `results/delivered/`. The ~12 MB raw
sample is not shipped because it is a recomputable cache. The first run writes
it to `results/generated/` and subsequent runs reuse it unless
`RECOMPUTE <- TRUE`.

## Structure

- `analyze/ap_pstar_distribution_plot.R`: driver, plot construction, and PDF export
- `experiments/render_pstar.jl`: Julia script for selecting the design and running the AP simulation (supports CLI arguments for the R driver)
- `functions/explore_scenarios_backend.jl`: lightweight access to the AP backend
- `functions/pstar_plot.R`: static plotting function
- `results/generated/`: cached raw sample and summary of local runs
- `results/delivered/`: shipped summary CSV and provenance note
- `plots/`: generated figure
