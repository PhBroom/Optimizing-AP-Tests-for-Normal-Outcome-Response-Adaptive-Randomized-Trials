################################################################################
# unv_alpha_monotonicity_counterexample.jl
#
# Supplement figure: a counterexample showing that the type I error curve
# alpha(u) of the AP test is not monotone in the shift u (in sigma units) when
# the prior ESS of the arms differ under unknown variance (NIG posterior).
#
# Configuration: prior ESS_1 = 2 (treatment) and ESS_0 = 3 (control). The
# simulated alpha(u) rises away from u = 0, peaks at an interior point u* and
# falls again, so calibrating at the boundary is not the worst case under
# unknown variance.
#
# Scenario: both arms' true means are jointly shifted by u*sigma away from the
# calibration center (mu_prior=0), still under H0 (true_mu_1 == true_mu_0), so
# alpha(u) = P(reject H0 | shift u). The critical value is calibrated once at
# u=0 (nominal alpha=0.025), then re-used for every point on the u-grid.
#
# Backend: functions/misspec_sim.jl (_run_trial_batch_ap, nig_posterior_match,
#          _make_batches), a byte-identical copy of the Optimization one.
#
# Output: results/generated/unv_alpha_monotonicity_counterexample.csv
#         columns: u, center, alpha
#
# Run:    JULIA_NUM_WORKERS=48 julia experiments/unv_alpha_monotonicity_counterexample.jl
################################################################################

include(joinpath(@__DIR__, "../functions/misspec_sim.jl"))

using DataFrames, CSV, Statistics, Printf

################################################################################
# Parameters (all adjustable)
################################################################################

TRUE_MU     = 0.0      # true control mean (null-hypothesis center)
TRUE_SIGMA  = 0.9      # common true standard deviation
TSIZE       = 140      # total trial size
RUN_IN      = 140      # kept for the call signature, the AP statistic uses all TSIZE outcomes
TPP         = 0        # 0: constant c, 1: exponent c * i/(2T)
DECREASING  = true      # smaller outcomes are better
ALPHA_LEVEL = 0.025     # nominal type I error
NUM_TRIALS  = 20_000    # Monte Carlo trials per grid point
SEED_BASE   = 42_000    # base seed (offset per grid point below)
MU_PRIOR    = 0.0       # prior mean used for both arms
N_INIT      = 4         # initial block-randomized allocation
TP          = 1.0       # Thall-Wathen tuning parameter c
ESS_1       = 2         # treatment-arm prior effective sample size (paper: ESS_1)
ESS_0       = 3         # control-arm prior effective sample size   (paper: ESS_0)
U_GRID      = collect(-6.0:0.1:6.0)   # shift grid, in units of TRUE_SIGMA

BATCH_SIZE  = max(1, ceil(Int, NUM_TRIALS / (4 * max(1, nworkers()))))

# Prior specification via NIG match, then re-center both arms at MU_PRIOR
_p1   = nig_posterior_match(ESS_1, TRUE_MU, TRUE_SIGMA^2)
_p0   = nig_posterior_match(ESS_0, TRUE_MU, TRUE_SIGMA^2)
par_1 = (V = _p1.V, a = _p1.a, m = MU_PRIOR, b = _p1.b)
par_0 = (V = _p0.V, a = _p0.a, m = MU_PRIOR, b = _p0.b)

################################################################################
# Simulation: alpha(u) under H0 (true_mu_1 == true_mu_0 == center, both shifted
# jointly by u*sigma away from the prior mean)
################################################################################

function collect_T(true_mu_1::Float64, true_mu_0::Float64; seed_offset::Int)
    _ts = TSIZE; _sig = TRUE_SIGMA; _q1 = par_1; _q0 = par_0
    _tp = TP; _ni = N_INIT; _ri = RUN_IN; _tpp = TPP; _dec = DECREASING; _bs = BATCH_SIZE
    seeds   = collect((SEED_BASE + seed_offset + 1):(SEED_BASE + seed_offset + NUM_TRIALS))
    batches = _make_batches(seeds, _bs)
    results = pmap(batches) do batch
        _run_trial_batch_ap(batch, _ts, true_mu_1, true_mu_0, _sig, _q1, _q0,
                            _tp, _ni, _ri, _tpp, _dec)
    end
    T = Float64[]
    for (r, _) in results; append!(T, r); end
    return T
end

println("=" ^ 70)
println("UNV alpha(u) counterexample: ESS_1=$(ESS_1) (Treatment) vs ESS_0=$(ESS_0) (control)")
println("=" ^ 70)

c_grid = TRUE_MU .+ U_GRID .* TRUE_SIGMA

# Calibration at u = 0
T0   = collect_T(TRUE_MU, TRUE_MU; seed_offset = 0)
crit = quantile(T0, 1 - ALPHA_LEVEL)
@printf("  Critical value q_alpha(u=0) = %.6f\n", crit)

rows = NamedTuple{(:u, :center, :alpha), NTuple{3, Float64}}[]
println("   u    | center  | alpha")
println("-" ^ 34)
for (i, (u, c)) in enumerate(zip(U_GRID, c_grid))
    T = collect_T(c, c; seed_offset = i * 100_000)
    a = mean(T .> crit)
    push!(rows, (u = u, center = c, alpha = a))
    @printf("  %+.1f | %+.4f | %.4f\n", u, c, a)
end
df = DataFrame(rows)

imax = argmax(df.alpha)
@printf("\n  Maximum at u = %+.1f (center = %+.3f), alpha_max = %.4f\n",
        df.u[imax], df.center[imax], df.alpha[imax])
@printf("  alpha at the calibration point u=0 = %.4f (nominal = %.3f)\n",
        df.alpha[argmin(abs.(df.u))], ALPHA_LEVEL)

mkpath(joinpath(@__DIR__, "../results/generated"))
CSV.write(joinpath(@__DIR__, "../results/generated/unv_alpha_monotonicity_counterexample.csv"), df)
println("\nCSV: ../results/generated/unv_alpha_monotonicity_counterexample.csv")
