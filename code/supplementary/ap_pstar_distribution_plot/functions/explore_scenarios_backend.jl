const _PUBLICATION_ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))

include(joinpath(
    _PUBLICATION_ROOT,
    "Optimization",
    "functions",
    "simulate_setup_ap_opt_robust.jl",
))

function get_ap_pstar_samples(
    params;
    seed::Int,
    ks,
    prior_ess_1::Int,
    prior_ess_2::Int,
    treatment_prior_shift::Real,
    Tsize::Int,
    run_in::Int,
    num_trials::Int,
)
    _, _, _, n_scen, _, _, _, centers, _, _, n1_by_sid =
        _simulate_max_crit_core(
            params;
            seed = seed,
            ks = ks,
            prior_ess_1 = prior_ess_1,
            prior_ess_2 = prior_ess_2,
            treatment_prior_shift = treatment_prior_shift,
            crit_method = "max",
            power_method = "min",
            Tsize = Tsize,
            run_in = run_in,
            num_trials = num_trials,
        )

    ha_n1 = [n1_by_sid[2i] for i in 1:n_scen]
    return (; centers, ha_n1)
end
