# Pointwise AP optimizer comparison

Self-contained snapshot of the pointwise AP-test optimizer-comparison workflow
used in the paper. Everything needed to run the four optimizers and the R
analysis lives inside this folder. No path reaches outside
`pointwise_ap_optimizer_comparison/`.

This workflow compares Hyperopt/TPE, random search, Latin hypercube search, and
GP-UCB for pointwise AP-test optimization. The production design is fixed in
`production_config.json`:

- null means `(0, 0)` and alternative means `(0, -0.5)`
- `sigma = 0.9`, `T = 140`, and prior ESS `(2, 2)`
- `m0` in `[-4, 4]`, even `N_init` in `[4, 100]`, and `c` in `[0.01, 4]`
- feasibility is the direct estimate `power >= 0.80`
- the objective is `p* = E(N_better) / 140`
- budgets are `10+90`, `25+225`, and `50+450`, with 100 independent runs for
  every method-budget pair.

The infeasibility penalty has weight `1000/140` on the $p^*$ scale, so the
optimizer ranking matches the rescaled AP objective
`E(N_better) - 1000 * max(0, 0.80 - power)`.

There is deliberately no MCSE pre-study, robustness interval, power buffer,
extra LHS calibration set, 320,000-run calibration, or independent formal
certification. Each selected candidate receives one fresh ordinary simulation
repeat and remains in the descriptive patient-benefit comparison even if that
repeat estimates power below 0.80. The estimated power and feasibility flag are
stored alongside it.

## Layout

```
pointwise_ap_optimizer_comparison/
├── production_config.json          run configuration (design, budgets, seeds)
├── requirements.txt                pinned Python dependencies
├── experiments/                    manifest generation and restartable runner
├── functions/                      vendored Julia backend, Python optimizer
│                                   adapters, and seed/config/I-O helpers
├── analyze/                        R analysis: validate, aggregate, report, plot
│   └── tables/                     LaTeX table and result paragraph
├── results/
│   ├── delivered/                  shipped production run (per-run and summary CSV)
│   └── generated/                  your own runs: checkpoints, logs, aggregated CSVs
└── plots/                          PDF and PNG figures
```

`functions/simulate_setup_ap_opt_robust.jl` is a local copy of the shared robust
AP backend with an `@__DIR__`-relative include only.
`functions/simulate_pointwise_ap.jl` includes it and exposes the pointwise
objective (`ks = []`, single common-mean null center).

`results/delivered/` and `plots/` contain the completed production run backing
the paper (1,200 checkpoints, ~36 CPU-hours). Individual checkpoints are not
shipped, only the aggregated tables and `task_manifest.csv` listing the 1,200
runs. SHA256 hashes recorded inside the delivered metadata correspond to the
production code versions, with subsequent edits limited to documentation,
comments, and default arguments overridden in production.

## Environment and checks

```bash
BASE=code/supplementary/pointwise_ap_optimizer_comparison
python3 -m venv "$BASE/.venv"
source "$BASE/.venv/bin/activate"
pip install -r "$BASE/requirements.txt"
```

Julia packages (into whatever Julia environment `juliacall` uses):

```bash
julia -e 'using Pkg
Pkg.add(["Distributed", "Distributions", "Random", "Statistics", "StableRNGs"])'
```

Run the unit tests and a quick smoke check:

```bash
python -m unittest discover -s "$BASE/tests" -v
python "$BASE/experiments/run_comparison.py" --smoke \
  --checkpoint-dir "$BASE/results/generated/smoke" --force
```

The smoke run uses one initial and one follow-up evaluation per optimizer and
100 simulations per H0/H1 distribution. It checks plumbing, not numerical
performance.

## Production and restart

The deterministic manifest contains 1,200 runs:

```bash
python "$BASE/experiments/generate_manifest.py"
python "$BASE/experiments/run_comparison.py" --manifest "$BASE/results/generated/task_manifest.csv"
```

Every run is written atomically to
`results/generated/checkpoints/<method>/<budget>/run_XXX.json`. Re-running
`run_comparison.py` skips compatible completed checkpoints. The scientific
configuration signature excludes the process/Julia-worker split, so parallelism
can be changed without invalidating completed simulations. Use filters such as
`--methods hyperopt_tpe --budgets b100_i10_f90 --runs 1-10` for targeted runs or
recovery.

## Aggregation and paper outputs

After all checkpoints are complete:

```bash
Rscript "$BASE/analyze/plot_optimizer_comparison.R"
```

This single script validates every checkpoint, writes the CSV and LaTeX
artifacts into `results/generated/` and `analyze/tables/`, and produces the
figure without needing Python. Useful flags: `--allow-incomplete` to aggregate a
partial run set, `--skip-aggregate` to only re-plot, and `--skip-plots` for the
reverse.

To reproduce the paper figure directly from the delivered tables (without
checkpoints):

```bash
Rscript "$BASE/analyze/plot_optimizer_comparison.R" --skip-aggregate
```

`--input` falls back to `results/delivered/optimizer_comparison.csv` whenever it
exists.

The generated figure is `plots/patient_benefit_distribution.{pdf,png}` (copied
into the paper as `patient_benefit_distribution_optimization_comparison.pdf`)
at the primary budget set by `PLOT_BUDGET_EVALS` at the top of the script.
Aggregation covers all budgets and writes run-level and summary CSV files plus
a LaTeX table and result paragraph under `analyze/tables/`.
