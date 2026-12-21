# Optimization: AP vs. RT design search, certification and analysis

Self-contained snapshot of the adaptive-design optimization workflow used in the
paper. Everything needed to run the simulations and their R analyses lives
inside this folder. No path reaches outside `Optimization/`.

The pipeline optimizes hyperparameters (`mu_prior_tuned`, `N_init`, `tp`) that
maximize the expected patient benefit $p^*$ (expected proportion of patients
allocated to the better arm) while keeping worst-case power at least 0.80 across
the prior-misspecification scenarios $\{0, \pm k\sigma\}$.

## Search and final power verification

The search rules differ because the AP test has a separate, independent
confirmatory calibration stage:

- **RT** (`experiments/hyperopt_grid_randomization_test.py`): Hyperopt uses the
  same unbuffered screening rule as AP, `min_power >= 0.80`. The pointwise Wald
  LCB is retained as a screening diagnostic. Each trial rejects independently,
  so its Monte Carlo SE is computed in closed form as `sqrt(p(1-p)/n)`
  (`randomization_test.wald_z = 1.96`). The independent final verification
  reports `final_min_power` without accepting or rejecting the design.
- **AP test** (`experiments/hyperopt_grid_ap.py`,
  `experiments/ess_variability_ap.py`): the worst-case power `min_power` is a
  functional of an estimated critical value (max over the scenarios' H0
  quantiles from the same run) and a minimum over scenario powers, so its Monte
  Carlo SE is not binomial. It is estimated by bootstrap for the selected
  candidate only (search evaluations use `n_boot = 0`, the selected candidate
  uses `n_boot = 2000`). AP Hyperopt uses the unbuffered screening rule
  `min_power >= 0.80`. The candidate-specific `mcse_min_power` and
  `screen_power_lcb = min_power - 1.96 * mcse_min_power` are retained as
  diagnostics only.

The diagnostic screening LCBs are pointwise and are not simultaneous over the
adaptively chosen Hyperopt evaluations, so they are not used as inferential
selection guarantees. The independent final power simulation uses fresh trials,
so the reported final power is free of optimization-induced selection bias. It
is reported without accepting or rejecting any design. The column
`final_admissible` is retained and records the former tolerance rule
`final_min_power >= 0.80 - 1.96 * MCSE` as a diagnostic only, with its threshold
and margin stored in every result row.

> **AP certificate stage.** After the search, the AP design must pass a
> prespecified staged Lipschitz alpha certificate (`functions/certification.jl`),
> which fixes the certified critical value. At that fixed critical value the
> final power over independent $H_A$ trials is binomial, so its MCSE is computed
> in closed form from the independent final trials, as in RT verification. The
> lower Wald endpoint and the bootstrap MCSE of the selected candidate are
> retained as diagnostics. The certificate governs type I error via its own
> boundary.

## Layout

```
Optimization/
├── production_config.json      run configuration (grid, design, ap, randomization_test, seeds)
├── requirements.txt            pinned Python dependencies
├── experiments/                the five drivers
│   ├── hyperopt_grid_ap.py     AP: 90-cell search + staged certificate
│   ├── hyperopt_grid_randomization_test.py     RT: 90-cell search + verification
│   ├── hyperopt_k0_ap.py       AP at k = 0: 9 cells, single centre, no certificate
│   ├── hyperopt_k0_randomization_test.py       RT at k = 0: 9 cells, single centre
│   └── ess_variability_ap.py   AP reliability study (50 repeated runs of one cell)
├── functions/                  vendored Julia backends + workflow_common.py
├── analyze/                    R analysis -> analyze/plots/, analyze/tables/
├── tests/                      unit tests, smoke runs, certificate z-test, Shiny tests
└── results/
    ├── delivered/              shipped production runs (October 2026), never changed
    └── generated/              write target of every run, ships empty
```

`workflow_common.py` (shared config, seed, math, and I/O helpers) sits in
`functions/` next to the Julia backends. Each driver adds that folder to
`sys.path`, so drivers run from any working directory.

`functions/` contains local copies of every backend with `@__DIR__`-relative
includes: `certification.jl -> worst_case_backend.jl -> misspec_sim.jl`. The two
`simulate_setup_{ap,randomization_test}_opt_robust.jl` files are self-contained.

## Setup

Python (one virtual environment serves all five drivers):

```bash
cd Optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Julia packages (for a dedicated Julia project at `.venv/julia_env`):

```bash
cd Optimization
julia --project=.venv/julia_env -e 'using Pkg
Pkg.add(["Distributions","Statistics","Random","StableRNGs","Distributed","LinearAlgebra","Printf"])'
```

Running the drivers interactively works with any Julia environment that has
these packages.

R packages: `dplyr`, `ggplot2`, `tidyr`, `patchwork`, `scales` (verify with
`Rscript analyze/check_requirements.R`).

## Run (full production)

Every driver writes to `results/generated/` and never modifies
`results/delivered/`. Set `JULIA_PROJECT`, `JULIA_NUM_WORKERS`, or override
`--n-parallel` and `--julia-workers` to match your hardware (production runs
used a 200-core compute node).

```bash
# AP: search (optimize) then certify -> results/generated/method_comparison_ap.csv
python experiments/hyperopt_grid_ap.py --phase all

# RT: search then verify -> results/generated/method_comparison_randomization_test.csv
python experiments/hyperopt_grid_randomization_test.py --phase all

# k = 0 column (9 cells each, single scenario centre, no certificate)
python experiments/hyperopt_k0_ap.py --phase all
python experiments/hyperopt_k0_randomization_test.py --phase all

# Reliability study (k = 0.2, prior_ess_2 = 5, 50 runs) -> results/generated/ess_variability_ap.csv
python experiments/ess_variability_ap.py --phase all
```

Next to each main table a driver writes `<stem>_evaluations.csv` (every Hyperopt
evaluation: seed, parameters, expected patient benefit $N^* = T p^*$, minimum
power, loss, status) and, for AP certificates, `<stem>_certificate_stages.csv`
(every stage and location: tested threshold, stage CERT, location, exceedance
count, trials). Run metadata JSON records the resolved Julia package versions
and manifest hashes (`functions/julia_provenance.jl`). Tables store them in
`software_julia_packages`.

Key configuration fields in `production_config.json`: `design.max_evals` (= 500),
`ap.wald_z` and `randomization_test.wald_z` (= 1.96), `ap.screen_trials`,
`randomization_test.search_trials`, `randomization_test.verification_trials`,
`ap.certificate`, and `parallel.{processes, julia_workers_per_process}`.

**Fast smoke test** (one cell, optimize phase only, small trial budget):

```bash
python experiments/hyperopt_grid_ap.py --phase optimize --ks 0.1 --ess2 2 \
    --max-evals 3 --screen-trials 2000 \
    --n-parallel 1 --julia-workers 4
```

## Tests

Run from `code/Optimization` unless noted.

| Test | What it checks | Run |
|---|---|---|
| `tests/test_*.py` | Seed blocks of the randomization test and power tolerance rule (needs `julia` and `Rscript`) | `.venv/bin/python -m unittest discover -s tests` |
| `tests/smoke_drivers.py` | All five drivers and the stress test with small budgets | `python tests/smoke_drivers.py` |
| `tests/ztest_certificate.jl` | Staged certificate on a z-test whose type I error curve is known in closed form | `JULIA_NUM_WORKERS=0 julia --project=.venv/julia_env tests/ztest_certificate.jl` |
| `tests/shiny_smoke_test.sh` | Shiny app start-up, readers, server start, and the four Julia renderers | `bash tests/shiny_smoke_test.sh` |
| `tests/shiny_full_test.R` | Every Shiny output and the effect of every input, with the Julia renderers | `Rscript tests/shiny_full_test.R` |

## Analyze

```bash
Rscript analyze/check_requirements.R
Rscript analyze/analyze_method_comparison.R
Rscript analyze/ess_variability_ap.R
Rscript analyze/ap_lipschitz_certification_tables.R
Rscript analyze/ap_certification_example_cells.R
```

The R scripts detect their own directory and read `results/delivered/` by
default. To analyze your own run instead, pass explicit flags such as
`--ap=`, `--randomization_test=`, `--ap_k0=`, and `--randomization_test_k0=`
(comparison) or `--csv=` (variability study), for example
`--ap=../results/generated/method_comparison_ap.csv`.
