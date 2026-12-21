# Simulation-study figures

Built from `../results/delivered/` by the R scripts in `../analyze/`.

| File | Script | Paper |
|---|---|---|
| `plot_combined_tp.pdf` | `analyze/plot_combined_slices.R` ($\mathrm{ESS}_0 = 2$, $m = 1.125$, x = $c$) | Main Figure 1 (`combined-typeI-power`) |
| `plot_combined_m.pdf` | `analyze/plot_combined_slices.R` ($\mathrm{ESS}_0 = 2$, $c = 1$, x = $m$) | Web Figure 3 (`combined-m`) |
| `plot_{alpha,power}_{tp,m}.{pdf,png}` | `analyze/plot_slices_tp_m_n.R`, called by `plot_combined_slices.R` | Individual panels of the two figures above |
| `plot_burnin_{power,alpha}_N_init.{pdf,png}` | `analyze/plot_slices_burnin.R` ($\mathrm{ESS}_0 = 20$, $m = 1.125$, $c = 1$, x = $N_{\mathrm{init}}$, `plot_type` power and alpha) | Web Figure 4 (`burnin`) |
| `pstar_vs_power_grid_wide.pdf` | `analyze/analyze_simulation_study.R` | Main Figure 2 (`ens_power_tradeoff`) |
| `pstar_vs_power_grid_wide_burnin.pdf` | `analyze/analyze_simulation_study.R` | Web Figure 5 (`ens_power_tradeoff_burnin`) |
| `pstar_vs_power_grid_wide_combined.pdf` | `analyze/analyze_simulation_study.R` | Not included in the paper |

The type I error axis extends to 0.06 because the Welch t-test reaches 0.053
in these simulations. The burn-in figures include $N_{\mathrm{init}} = T$
(equal randomization throughout).
