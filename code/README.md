# Simulation code (`code/`)

Reproduction package for the paper *Design Calibration and Finite-Sample Inference
for Bayesian Response-Adaptive Randomization with Normal Outcomes and Unknown
Variances*. It contains the code, configuration, and result files behind every
figure and table.

The package is self-contained: no script reads a path outside this directory.
All cross-references between folders are relative, so the package can be moved
or renamed as a whole. (A handful of scripts provide an optional override
constant at the top, empty by default, in case they are run from a console whose
working directory lies outside the package.)

## Layout

| Folder | Contents |
|---|---|
| `Optimization/` | Main pipeline: AP vs. RT design search, staged Lipschitz alpha certificate, and R analyses producing the comparison heatmaps and certification tables. |
| `simulation_studies/` | Prior-difference simulation studies (unknown variance) and the $p^*$ vs. power grid figures. |
| `shiny_app/` | Interactive viewer for exploring certified cells, the certification grid, and the AP statistic. Not needed to reproduce any figure. |
| `supplementary/` | Seven side studies, each self-contained, see [`supplementary/README.md`](supplementary/README.md). |

## Delivered vs. generated results

This split is the same in every folder:

* **`results/delivered/`**: production runs behind the paper (the October 2026
  production runs for the updated studies, and the original production runs for
  `supplementary/kv_simulations`, `supplementary/ws_approximation_benchmarks`,
  and `supplementary/pointwise_ap_optimizer_comparison`). Analyses and the Shiny
  app read from here. Nothing overwrites these files once delivered, so figures
  in the package match the shipped data.
* **`results/generated/`**: write target of every experiment, driver, and
  aggregation you run yourself, including checkpoints and logs. Ships empty.
* **`plots/`** (and `analyze/plots/`, `analyze/tables/` in `Optimization/`):
  final figures and tables. Re-running an analysis overwrites them so you can
  verify each figure directly against its data.

A plain re-run never touches `results/delivered/`. Pointing an analysis at your
own run is explicit:

```bash
cd Optimization/analyze
Rscript analyze_method_comparison.R --ap=../results/generated/method_comparison_ap.csv
```

## Main pipeline: `Optimization/`

The pipeline optimizes the hyperparameters `mu_prior_tuned`, `N_init`, and `tp`
(paper notation: $m_{0,i}$, $N_{\mathrm{init}}$, $c$) to maximize expected
patient benefit $p^*$ (expected proportion of patients allocated to the better
arm) subject to worst-case power at least 0.80 across the prior-misspecification
scenarios $\{0, \pm k\sigma\}$.

See [`Optimization/README.md`](Optimization/README.md) for search rules, the
certificate stage, environment setup, and execution details. In short:

```bash
cd Optimization
python experiments/hyperopt_grid_ap.py --phase all
python experiments/hyperopt_grid_randomization_test.py --phase all
python experiments/hyperopt_k0_ap.py --phase all
python experiments/hyperopt_k0_randomization_test.py --phase all
python experiments/ess_variability_ap.py --phase all

Rscript analyze/analyze_method_comparison.R
Rscript analyze/ess_variability_ap.R
Rscript analyze/ap_lipschitz_certification_tables.R
```

The five delivered result files and their provenance are documented in
[`Optimization/results/delivered/README.md`](Optimization/results/delivered/README.md).
Every result row also carries its own `software_*` hashes, so provenance travels
with the data.

## Requirements

- **Julia** >= 1.11 with `Distributions`, `Statistics`, `Random`, `StableRNGs`,
  `Distributed`, `LinearAlgebra`, `Printf`
- **Python** >= 3.12 with per-folder `requirements.txt` (`hyperopt`,
  `juliacall`, `numpy`, `pandas`, `scipy`)
- **R** >= 4.4 with `dplyr`, `ggplot2`, `tidyr`, `patchwork`, `scales` (run
  `Optimization/analyze/check_requirements.R` to verify). Additional packages
  used in specific folders: `readr` (supplementary analyses), `tidyverse` and
  `ggpubr` (`supplementary/kv_simulations/`), `tidyverse`, `gridExtra`,
  `reshape2`, and `ggpubr` (`simulation_studies/`), and `shiny`, `plotly`,
  `bslib`, `readr`, and `stringr` (`shiny_app/`).

On Linux, precompiled binaries speed up R package installation:

```r
options(repos = c(CRAN = "https://packagemanager.posit.co/cran/__linux__/noble/latest"),
        HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
          paste(getRversion(), R.version$platform, R.version$arch, R.version$os)))
install.packages(c("dplyr","ggplot2","tidyr","patchwork","scales","readr","stringr",
                   "tidyverse","ggpubr","gridExtra","reshape2","shiny","plotly","bslib"))
```

Replace `noble` with your distribution codename. `patchwork` must be >= 1.3.2
when using `ggplot2` 4.x because earlier versions lack the S7 methods used by
the heatmap figures.

Simulations run in parallel: Julia backends call `addprocs` using
`JULIA_NUM_WORKERS` (default 25), and Python drivers distribute work via
`parallel.{processes, julia_workers_per_process}` in
`Optimization/production_config.json`. Reduce these settings on a laptop. The
production runs executed on a 200-core compute node.
