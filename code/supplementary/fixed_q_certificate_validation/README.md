# Fixed-q certificate validation (stress test)

Checks the implemented Lipschitz certificate on a test that is deliberately
unsafe (Web Appendix, section on empirical validation of the certificate,
Web Table `tab:lipschitz-delta-calibration`). The AP design is fixed in
`production_config.toml` (`[design]`: $m_{0,i} = 1.5$, $N_{\mathrm{init}} = 60$,
$c = 0.3$, $k = 1$, $\mathrm{ESS}_1 = 2$, $\mathrm{ESS}_0 = 3$). At the fixed
common-null mean $\mu^* = -0.695$ ($u^* = -0.7722$), a critical value $q$ is
lowered until it rejects slightly more often than $\alpha = 0.025$. The fixed-$q$
certificate is then applied 1,000 times on independent simulation streams. Every
certificate that passes is a false certification.

## Protocol

1. Pilot: 200,000 fresh trials at $\mu^*$ fix $q$ as the midpoint of the two
   order statistics around the target so that exactly 2.7% of pilot values
   satisfy `AP > q` ($q$ is on the log-odds scale of the AP statistic).
2. One independent confirmation with 500,000 trials. It passes only if the
   one-sided 99% Clopper-Pearson lower bound exceeds 0.025 and the upper bound
   is below 0.030. There is no second attempt: a failed confirmation halts the
   run before any certificate executes.
3. 1,000 independent certificates of the fixed $q$, each at `n_points = 360`
   equally spaced locations on $[-0.9, 0.9]$ with `trials_per_point = 100000`
   trials and per-location tail $\delta/2$ (`tail_rule = "neighbour_pair"`,
   matching the neighbour argument of the production certificate with one look).

The statement "slightly unsafe" is pointwise at $\mu^*$ and is not an upper
bound for the maximum over $[-0.9, 0.9]$.

## Layout

| Path | Contents |
|---|---|
| `production_config.toml` | design, pilot, confirmation, certification, seeds |
| `functions/workflow.jl` | config validation, seeds, manifests, checkpoints, Clopper-Pearson bounds, sawtooth |
| `functions/fixed_q_validation.jl` | worker kernels on top of `Optimization/functions/certification.jl` |
| `experiments/prepare_experiment.jl`, `run_calibration.jl` | frozen manifest, then pilot, confirmation, and certificates |
| `analyze/analyze_results.jl`, `plot_results.R` | summary, LaTeX fragments, and figures |
| `tests/runtests.jl` | workflow checks verifying CERT matches the production helpers |
| `inputs/parent_selection/` | four hash-checked artifacts from the parent pilot selection ($\mu^*$, its $q$) |
| `results/generated/` | write target (checkpoints, manifests, CSVs, `tables/`) |
| `results/delivered/` | shipped production outputs and provenance note |
| `tables/`, `plots/` | LaTeX fragments and figures for the supplement |

The `config_path` line of the frozen parent manifest in `inputs/` is redacted.
The parent manifest's original SHA256 is preserved in `production_config.toml`
as `parent_manifest_hash_original`.

## Run

From `code/supplementary/fixed_q_certificate_validation`:

```bash
julia --project=../../Optimization/.venv/julia_env tests/runtests.jl
julia --project=../../Optimization/.venv/julia_env experiments/prepare_experiment.jl
JULIA_NUM_WORKERS=8 julia --project=../../Optimization/.venv/julia_env experiments/run_calibration.jl
julia --project=../../Optimization/.venv/julia_env analyze/analyze_results.jl
Rscript analyze/plot_results.R --results-dir=results/generated
```

Set `JULIA_NUM_WORKERS` to match available CPU cores (the production run used
199 workers). Checkpoints are reused automatically and incompatible checkpoints
stop the run. Running `Rscript analyze/plot_results.R` without flags reads
`results/delivered/`.
