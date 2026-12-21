################################################################################
# cert_cells.jl: shared access to the certification grid
#
# One (k, prior_ess_2) cell of
#   Optimization/results/delivered/method_comparison_ap.csv
# translated into the backend Config of the certificate. Used by both renderers
# that draw certified designs, so the two cannot drift apart:
#   experiments/render_certgrid.jl   alpha(u) sweep at q_cert (CSV)
#   experiments/render_certcell.jl   H0 / H0-vs-HA distributions at q_cert (PNG)
#
# The caller must have included Optimization/functions/certification.jl (which
# pulls in worst_case_backend.jl -> misspec_sim.jl) BEFORE including this file:
# _build_cfg and Config come from there. Reusing the pipeline's own _build_cfg
# is deliberate: N_init rounding, prior construction and seed_base then follow
# exactly the rules under which crit_cert was produced.
#
# `df` carries no type annotation, so this file needs no `using DataFrames`.
# The caller imports it.
################################################################################

const CERT_CSV = joinpath(@__DIR__, "..", "..", "Optimization", "results",
                          "delivered", "method_comparison_ap.csv")

# Rebuilds the certified design of one cell. `seed` selects the seed_base block
# (seed * CERT_SEED_STRIDE). It must differ from the cell's certificate_seed so
# the rendered sample is an INDEPENDENT re-measurement rather than a replay of
# the certification sample (assumption V3 of the certificate).
function cert_cell(df, k::Real, ess2::Integer; seed::Integer)
    row = df[(df.k .== k) .& (df.prior_ess_2 .== ess2), :]
    @assert nrow(row) == 1 "cell (k=$k, ess2=$ess2) is not unique: $(nrow(row)) hits"
    r = row[1, :]
    seed == Int(r.certificate_seed) &&
        error("seed equals the cell's certificate_seed ($(r.certificate_seed)); " *
              "choose a different seed so the rendered sample stays independent")
    cfg = _build_cfg(
        Float64(r.best_mu_prior_tuned), Float64(r.best_N_init), Float64(r.best_tp),
        Float64(r.k), Int(r.prior_ess_2);
        ess_1           = Int(r.prior_ess_1),
        Tsize           = Int(r.Tsize),
        run_in          = Int(r.run_in),
        true_sigma      = Float64(r.true_sigma),
        alpha_target    = Float64(r.alpha_target),
        true_gap        = Float64(r.true_gap),
        lipschitz_delta = Float64(r.delta_cell),
        seed            = Int(seed),
    )
    return (cfg = cfg, row = r)
end

# Scenario centres of the cell, in raw units: [0, -k*sigma, +k*sigma]. Same
# three centres as the three-point rule uses, so the certified renderers stay
# directly comparable to render_kgrid.jl in supplementary/alpha_sweep_plot/.
cert_centers(cfg) = Float64[0.0, -cfg.k * cfg.true_sigma, cfg.k * cfg.true_sigma]
