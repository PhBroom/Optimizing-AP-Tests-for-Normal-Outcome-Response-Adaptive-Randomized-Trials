# Supplementary studies

Seven self-contained topics. Six are single computations that produce a
supplementary figure, table, or reported number. The seventh
(`pointwise_ap_optimizer_comparison/`) is a full second pipeline with its own
configuration, environment, and tests.

| Topic | Question | Runs standalone? |
|---|---|---|
| `ap_pstar_distribution_plot/` | Distribution of the realized proportion $P^*_T = N_1/T$ under $H_A$ by robustness scenario. | needs `Optimization/` (backends + delivered AP results) |
| `alpha_inflation_misspec/` | Type I error of the AP test under prior misspecification, with the randomization test as a calibrated reference. | yes (own `functions/misspec_sim.jl`) |
| `unv_alpha_monotonicity_counterexample/` | Worked counterexample showing $\alpha(u)$ is not monotone in $u$ under unknown variance with unbalanced priors: it peaks at an interior $u^*$. | yes (own `functions/misspec_sim.jl`) |
| `ws_approximation_benchmarks/` | Accuracy and speed of the Welch-Satterthwaite approximation vs. Gauss-Legendre quadrature for `pgreater_NIX`, benchmarked against a high-precision QuadGK reference. | yes (own vendored backends) |
| `kv_simulations/` | Known-variance clipping check for the AP test and randomization test. | yes (own `functions/functions_kv_new.jl`) |
| `fixed_q_certificate_validation/` | Stress test of the certificate: a critical value lowered until it is slightly unsafe at one null location, certified 1,000 times on independent streams (false-certification rate). | needs `Optimization/` (backends) |
| `pointwise_ap_optimizer_comparison/` | Hyperopt/TPE vs. random search vs. Latin hypercube vs. GP-UCB at a fixed budget for pointwise AP optimization. | yes (own `production_config.json`, `requirements.txt`, `tests/`, and vendored Julia backend) |

## Shared layout

Every topic follows the same convention:

```
<topic>/
├── experiments/     simulation scripts writing to results/generated/
├── analyze/         R or Julia analysis reading results/delivered/ and writing plots/ or tables/
├── functions/       helper modules (Julia, and Python for the optimizer comparison)
├── results/
│   ├── delivered/   shipped production run, never changed
│   └── generated/   write target for your own runs, ships empty
└── plots/           final figures
```

Topics that produce no figure have no `plots/` directory
(`alpha_inflation_misspec/` writes a LaTeX table to `tables/`).
`ap_pstar_distribution_plot/` delivers only the summary of its ~12 MB raw
sample, which the plot script recomputes on demand.

The two topics marked "needs `Optimization/`" reach into
`../../Optimization/functions/` for their backends, and
`ap_pstar_distribution_plot/` reads
`../../Optimization/results/delivered/method_comparison_ap.csv` so that it
visualizes the shipped certified design directly.
