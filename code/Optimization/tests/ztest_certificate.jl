# Validation of the production staged certificate with a test whose
# type I error curve is known in closed form.
#
# The AP trial kernel (_run_trial_batch_ap, used by collect_T, _stage_counts,
# power_benefit and the pilot) is replaced by a z-test: per trial, T outcomes
# y ~ N(mu, sigma^2) with mu the mean of the two arms' means, statistic
# z = sqrt(T) * mean(y) / sigma, rejection z > q. Under the common null shift c
# (both arms c), alpha_q(c) = 1 - Phi(q - sqrt(T) c / sigma), so
# Phi^{-1}(alpha_q(c)) has slope exactly L = sqrt(T)/sigma, the certificate's
# Lipschitz constant (the worst case of the bound). The smallest valid
# threshold on [-k sigma, k sigma] is q* = Phi^{-1}(1 - alpha) + sqrt(T) k.
# Everything else (pilot, stages, seeds, counts, CP tails, sawtooth, bracket)
# is the unchanged production certify_min_crit_staged.
#
# Part A: production delta per cell, several designs and seeds: the reported
#   threshold must be valid (q_cert >= q*, i.e. sup alpha(q_cert) <= alpha)
#   whenever it is certified, and the gap q_cert - q* is reported.
# Part B: enlarged delta per cell, many repetitions: the false-certification
#   frequency (certified and sup alpha(q_cert) > alpha) must stay below delta.
#
# Run: JULIA_NUM_WORKERS=0 julia --project=code/Optimization/.venv/julia_env \
#        code/Optimization/tests/ztest_certificate.jl

using Distributions, Printf, Random, StableRNGs, Statistics

const ALPHA = 0.025
const T_OUT = 140
const SIGMA = 0.9
const KS = [0.1, 0.5, 1.0]
const SEEDS_A = [11, 12, 13]
const BUDGET_A = (n_points = 360, cert_trials = 20_000, K = 8, pilot_trials = 5_000,
                  ha_pts = 3, diag_trials = 20_000)
const DELTA_CELL_A = 0.025 / 90
const REPS_B = 200
const K_B = 0.5
const BUDGET_B = (n_points = 60, cert_trials = 4_000, K = 8, pilot_trials = 2_000,
                  ha_pts = 3, diag_trials = 2_000)
const DELTA_CELL_B = 0.4
const INITIAL_CRIT_B = nothing     # pilot candidate as stage-1 threshold

include(joinpath(@__DIR__, "..", "functions", "certification.jl"))

# z-test replacement of the AP trial batch (same signature, one StableRNG per
# trial seed as in the production kernel).
@everywhere function _run_trial_batch_ap(
    seeds::AbstractVector{<:Integer}, Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int,
    tpp::Int, decreasing::Bool,
)
    mu = (true_mu_1 + true_mu_2) / 2
    res = Vector{Float64}(undef, length(seeds))
    res1 = fill(Tsize ÷ 2, length(seeds))
    @inbounds for j in eachindex(seeds)
        rng = StableRNG(seeds[j])
        s = 0.0
        for _ in 1:Tsize
            s += mu + true_sigma * randn(rng)
        end
        res[j] = sqrt(Tsize) * (s / Tsize) / true_sigma
    end
    return res, res1
end

q_star(k) = quantile(Normal(), 1 - ALPHA) + sqrt(T_OUT) * k
sup_alpha(q, k) = 1 - cdf(Normal(), q - sqrt(T_OUT) * k)

certify(k, seed, budget, delta_cell, initial) =
    certify_min_crit_staged(0.0, 4, 1.0, k, 5; Tsize = T_OUT, run_in = T_OUT,
        true_sigma = SIGMA, alpha_target = ALPHA, lipschitz_delta = delta_cell,
        budget..., initial_crit = initial, return_details = true, seed = seed)

println("Part A: production delta per cell = ", DELTA_CELL_A, ", budget ", BUDGET_A)
println(rpad("k", 5), rpad("seed", 6), rpad("q*", 10), rpad("q_cert", 10), rpad("gap", 9),
        rpad("CERT", 10), rpad("sup alpha", 11), rpad("stages", 7), "valid")
all_valid = true
for k in KS, seed in SEEDS_A
    r = certify(k, seed, BUDGET_A, DELTA_CELL_A, q_star(k) + 0.3)
    q_cert, cert, certified = r[4], r[5], r[6]
    valid = !certified || sup_alpha(q_cert, k) <= ALPHA
    global all_valid &= valid
    println(rpad(k, 5), rpad(seed, 6), rpad(@sprintf("%.4f", q_star(k)), 10),
            rpad(@sprintf("%.4f", q_cert), 10), rpad(@sprintf("%.4f", q_cert - q_star(k)), 9),
            rpad(@sprintf("%.5f", cert), 10), rpad(@sprintf("%.5f", sup_alpha(q_cert, k)), 11),
            rpad(Int(r[10]), 7), certified ? (valid ? "yes" : "NO") : "not certified")
end
println(all_valid ? "PASS A" : "FAIL A", ": every certified threshold is valid")

println("\nPart B: delta per cell = ", DELTA_CELL_B, ", k = ", K_B, ", ", REPS_B,
        " repetitions, budget ", BUDGET_B)
false_cert = 0; certified_runs = 0; gaps = Float64[]
for rep in 1:REPS_B
    r = certify(K_B, 100_000 + rep, BUDGET_B, DELTA_CELL_B, INITIAL_CRIT_B)
    if r[6]
        global certified_runs += 1
        push!(gaps, r[4] - q_star(K_B))
        global false_cert += sup_alpha(r[4], K_B) > ALPHA
    end
end
rate = false_cert / REPS_B
upper = false_cert == REPS_B ? 1.0 : quantile(Beta(false_cert + 1, REPS_B - false_cert), 0.95)
@printf("certified %d of %d, false certifications %d (rate %.4f, one-sided 95%% upper %.4f), delta %.2f\n",
        certified_runs, REPS_B, false_cert, rate, upper, DELTA_CELL_B)
@printf("gap q_cert - q*: median %.4f, min %.4f, max %.4f\n", median(gaps), minimum(gaps), maximum(gaps))
println(rate <= DELTA_CELL_B ? "PASS B" : "FAIL B", ": false-certification frequency <= delta")
exit(all_valid && rate <= DELTA_CELL_B ? 0 : 1)
