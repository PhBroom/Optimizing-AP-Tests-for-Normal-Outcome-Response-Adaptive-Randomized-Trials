################################################################################
# Julia-only worker kernels for the fixed-q delta calibration.
#
# The master includes the canonical certificate after adding all Julia workers.
# Its @everywhere definitions make the AP trial statistic available on every
# worker. The kernels below run complete tasks locally on one worker and never
# create nested process pools.
################################################################################

using Distributed
using Distributions
using StableRNGs
using Statistics

const FIXEDQ_CANONICAL = normpath(joinpath(
    @__DIR__, "..", "..", "..", "Optimization", "functions", "certification.jl"
))
if !isdefined(Main, :certify_alpha)
    include(FIXEDQ_CANONICAL)
end

const FIXEDQ_Q_BLOCK = 100
const FIXEDQ_ORACLE_BLOCK = 1_000

@everywhere function fixedq_local_priors(params::NamedTuple)
    # Exact scalar form of the canonical nig_posterior_match helper. That
    # helper itself is master-local, whereas this task kernel runs remotely.
    a_1 = max((params.ess_1 - 1) / 2.0, 0.5)
    a_2 = max((params.ess_2 - 1) / 2.0, 0.5)
    par_1 = (
        V = Float64(params.ess_1),
        a = a_1,
        m = params.mu_prior,
        b = params.true_sigma^2 * a_1,
    )
    par_2 = (
        V = Float64(params.ess_2),
        a = a_2,
        m = params.mu_prior,
        b = params.true_sigma^2 * a_2,
    )
    return par_1, par_2
end

@everywhere function fixedq_one_ap(
    params::NamedTuple,
    par_1::NamedTuple,
    par_2::NamedTuple,
    c::Float64,
    seed::Int,
)
    statistic, _ = single_trial_ap_opt(
        params.Tsize,
        c,
        c,
        params.true_sigma,
        par_1,
        par_2,
        params.tp,
        params.N_init,
        params.run_in,
        0,
        true,
        seed,
    )
    return statistic
end

# Return all AP statistics for one critical-value center.
@everywhere function fixedq_statistics_task(task::NamedTuple)
    par_1, par_2 = fixedq_local_priors(task.params)
    values = Vector{Float64}(undef, task.n_trials)
    first_seed = task.seed_base + task.seed_block * task.seed_spacing + 1
    @inbounds for trial in 1:task.n_trials
        values[trial] = fixedq_one_ap(
            task.params, par_1, par_2, task.location, first_seed + trial - 1
        )
    end
    return values
end

# Return the strict AP > q count at one independent oracle location.
@everywhere function fixedq_oracle_task(task::NamedTuple)
    par_1, par_2 = fixedq_local_priors(task.params)
    count = 0
    first_seed = task.seed_base + task.seed_block * task.seed_spacing + 1
    @inbounds for trial in 1:task.n_trials
        statistic = fixedq_one_ap(
            task.params, par_1, par_2, task.location, first_seed + trial - 1
        )
        count += statistic > task.critical_value
    end
    return count
end

# Return all exceedance counts for one complete certificate repetition.
# One Julia worker owns one repetition and uses no nested worker pool.
@everywhere function fixedq_certificate_task(task::NamedTuple)
    par_1, par_2 = fixedq_local_priors(task.params)
    counts = zeros(Int, length(task.locations))
    @inbounds for location_index in eachindex(task.locations)
        first_seed = task.seed_base +
            (task.seed_block + location_index) * task.seed_spacing + 1
        location = task.locations[location_index]
        count = 0
        for trial in 1:task.n_trials
            statistic = fixedq_one_ap(
                task.params, par_1, par_2, location, first_seed + trial - 1
            )
            count += statistic > task.critical_value
        end
        counts[location_index] = count
    end
    return counts
end
