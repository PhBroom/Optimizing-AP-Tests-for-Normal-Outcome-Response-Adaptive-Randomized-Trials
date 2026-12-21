################################################################################
# Pointwise AP-test objective used by the optimizer comparison.
#
# The existing robust backend is reused with ks = [], which leaves exactly the
# assumed common-mean null center 0.  No robustness interval, MCSE calibration,
# power buffer, or post-selection certificate is part of this workflow.
################################################################################

include(joinpath(@__DIR__, "simulate_setup_ap_opt_robust.jl"))

function simulate_pointwise_ap(
    params;
    seed::Int = 1,
    prior_ess_1::Int = 2,
    prior_ess_2::Int = 2,
    treatment_prior_shift::Real = 0.0,
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    avg_ens, power, powers, centers, crit, ens_vals = compute_scenario_breakdown(
        params;
        seed = seed,
        ks = Float64[],
        prior_ess_1 = prior_ess_1,
        prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        crit_method = "max",
        power_method = "min",
        Tsize = Tsize,
        run_in = run_in,
        alpha_level = alpha_level,
        num_trials = num_trials,
    )

    length(centers) == 1 || error("pointwise objective must have exactly one center")
    iszero(centers[1]) || error("pointwise objective center must equal zero")
    length(powers) == 1 || error("pointwise objective must have exactly one power")
    length(ens_vals) == 1 || error("pointwise objective must have exactly one ENS")

    return Float64(avg_ens), Float64(power), Float64(crit), Float64(avg_ens / Tsize)
end
