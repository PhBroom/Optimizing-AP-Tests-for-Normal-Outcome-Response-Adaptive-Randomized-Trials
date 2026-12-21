# shiny_app

Interactive viewer for the results of this package. It does not reproduce a
specific static paper figure, but lets readers inspect the certified designs
cell by cell.

```bash
R -e 'shiny::runApp("shiny_app/ur_design_proposal")'
```

Needs R with `shiny`, `plotly`, `bslib`, `dplyr`, `readr`, and `stringr`, plus
Julia for the on-demand renderers.

## What it reads

Every design comes from the delivered results of the other folders, so the
viewer and the paper display the same numbers.

| Tab | Source |
|---|---|
| Certification grid / per-cell distributions | `Optimization/results/delivered/method_comparison_ap.csv` |
| AP test statistic (H0/H1 samples) | simulated on demand by `experiments/render_apstat.jl` |
| Deviation sweep $\alpha(u)$ of a selected study scenario | simulated on demand by `experiments/render_scengrid.jl` |
| Broad simulation study | `simulation_studies/results/delivered/*.csv` |

The AP plots in the "Optimized Scenarios" tab read the same results file, which
stores both critical values per cell (`crit_discrete_diagnostic` for the
three-point rule and `crit_cert` for the Lipschitz certificate). The "Critical
value" radio switches the threshold without changing the design.

The deviation sweep in the simulation-study tabs rebuilds the clicked scenario
from (`c`, `m_0,i`, `ESS_0`, `N_init`) and calibrates the threshold at the
single centre `u = 0`. Measured on fresh samples, $\alpha(0)$ sits at the nominal
level up to Monte Carlo error, and the curve shows the type I error when the
true common null moves away from that centre.

```
shiny_app/
├── ur_design_proposal/          app.R and its www/ assets
├── experiments/                 render_apstat.jl, render_certcell.jl, render_certgrid.jl,
│                                render_scengrid.jl
├── functions/                   cert_cells.jl, explore_scenarios_backend.jl
└── results/generated/figures/   render cache (see below)
```

## Figure cache

Every rendered PNG and simulated grid CSV is cached under
`results/generated/figures/` and reused on subsequent requests. The cache is not
tracked by git: on a fresh clone it starts empty and each plot is computed on
first use. Deleting the folder is safe because it is regenerated on demand.
Cache filenames encode the plot settings (grid settings rounded to 6 decimals),
and the prefix `lo_` marks the log-odds AP statistic.

In the "Optimized Scenarios" tab, the plot, title, and parameter table always
describe the last computed selection. A changed selection takes effect after
clicking "Compute / Show", and a hint indicates pending changes until then.

## Tests

- `code/Optimization/tests/shiny_smoke_test.sh`: start-up, readers, reactive
  server start, and the four Julia renderers (takes a few minutes).
- `code/Optimization/tests/shiny_full_test.R`: checks every output and input
  effect, including Julia-backed plots. Run directly with
  `Rscript tests/shiny_full_test.R` from `code/Optimization`. Review copies of
  all plots go to `results/generated/full_test/`.

Paths are resolved from one root, `code/`, found by walking up from the working
directory (at each level also checking `code/`, `*/code`, and inside the user
home directory `*/*/code` and `*/*/*/code`). If that finds nothing, the file
open in the editor is used when `rstudioapi` can name it. Otherwise set
`CODE_ROOT_DEFAULT` at the top of `app.R`.
