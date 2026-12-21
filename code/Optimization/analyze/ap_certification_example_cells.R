################################################################################
# ap_certification_example_cells.R
#
# Diagnostic companion to ap_lipschitz_certification_tables.R.
#
# Purpose: make traceable, for individual cells of the AP grid, what happens
# between screening and certification: which quantity comes from which phase,
# how the threshold moves, and where the power difference comes from. The
# matching row of table B is printed as it appears in
# table_b_certification_full.tex.
#
# DATA SOURCE
#   results/delivered/method_comparison_ap.csv (90 cells)
#
# PHASE MAPPING (from functions/certification.jl :: certify_min_crit_staged)
#   screen_*  : search phase, experiments/hyperopt_grid_ap.py, alpha_level =
#               alpha_plan, screen_trials = 50000, search seed band.
#   crit_discrete_diagnostic / power_discrete_diagnostic
#             : reference without a certificate (_discrete_maxcrit,
#               pilot_trials = 20000). This is the three-point rule.
#   crit_cert / CERT
#             : result of the K = 8 bisection stages. Stage 1 tests exactly
#               screen_crit, afterwards the bracket is halved.
#   final_*   : AFTER certification, evaluated at crit_cert over the HA grid,
#               cert_trials = 100000 per point, separate seed band (SB_EXPL_P).
#               So not the screening numbers.
#
# Base R only.
################################################################################

## ---- Parameters -------------------------------------------------------------

# Absolute path to the directory holding this script, used when the automatic
# detection below fails (e.g. when all lines are selected in an editor and sent
# to an R console). Set to NULL to rely on detection only.
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

RESULTS_CSV   <- "../results/delivered/method_comparison_ap.csv"

# Example cells as (k, ESS0) pairs. The first three are the cells from the
# discussion, then a case with a practically unchanged threshold and the cell
# with the largest power loss.
EXAMPLE_CELLS <- list(
  c(0.1, 2),
  c(0.1, 3),
  c(0.1, 4),
  c(1.0, 9)
)

ALPHA_TARGET <- 0.025
POWER_TARGET <- 0.80
WALD_Z       <- 1.96

DIG_CRIT  <- 4
DIG_CERT  <- 4
DIG_POWER <- 3
DIG_LOSS  <- 1

## ---- Helpers ----------------------------------------------------------------

fmt <- function(x, digits) {
  out <- sprintf(paste0("%.", digits, "f"), x)
  sub("^-(0\\.?0*)$", "\\1", out)
}

# Threshold formatting, identical to ap_lipschitz_certification_tables.R so the
# row echoed below really matches table_b_certification_full.tex (thresholds on
# the log-odds scale of the AP statistic).
fmt_crit <- function(x, digits = DIG_CRIT) fmt(x, digits)

parse_numeric_list <- function(s) {
  s <- gsub("^\\s*\\[|\\]\\s*$", "", s)
  parts <- trimws(strsplit(s, ",", fixed = TRUE)[[1]])
  as.numeric(parts[nzchar(parts)])
}

wald_lower <- function(p, n, z = WALD_Z) p - z * sqrt(p * (1 - p) / n)

rule <- function(char = "-", n = 78) paste(rep(char, n), collapse = "")

## ---- Locate the script directory --------------------------------------------

# A candidate is accepted only if this script file exists in it. Order:
# --file= (Rscript), ofile (source), SCRIPT_DIR_DEFAULT, then walking up from
# getwd(). No setwd() is performed, every path is absolute.

resolves <- function(dir) {
  !is.null(dir) && nzchar(dir) && dir.exists(dir) &&
    file.exists(file.path(dir, "ap_certification_example_cells.R"))
}

find_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) == 1) {
    cand <- dirname(normalizePath(sub("^--file=", "", file_arg), mustWork = FALSE))
    if (resolves(cand)) return(cand)
  }

  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(get("ofile", envir = sys.frame(i), inherits = FALSE),
                      error = function(e) NULL)
    if (is.character(ofile) && length(ofile) == 1 && nzchar(ofile)) {
      cand <- dirname(normalizePath(ofile, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }

  if (resolves(SCRIPT_DIR_DEFAULT)) return(normalizePath(SCRIPT_DIR_DEFAULT))

  suffixes <- c(".", "analyze", "Optimization/analyze",
                "code/Optimization/analyze", "*/code/Optimization/analyze")
  here <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (suffix in suffixes) {
      for (cand in Sys.glob(file.path(here, suffix))) {
        cand <- normalizePath(cand, mustWork = FALSE)
        if (resolves(cand)) return(cand)
      }
    }
    parent <- dirname(here)
    if (identical(parent, here)) break
    here <- parent
  }

  stop(paste0(
    "cannot locate the script directory.\n",
    "  Looking for: ap_certification_example_cells.R\n",
    "  Working directory: ", getwd(), "\n",
    "  Fix: set SCRIPT_DIR_DEFAULT at the top of this script."),
    call. = FALSE)
}

script_dir <- find_script_dir()
csv_path   <- normalizePath(file.path(script_dir, RESULTS_CSV))

raw <- read.csv(csv_path, stringsAsFactors = FALSE, check.names = FALSE)

cat(rule("="), "\n", sep = "")
cat("AP certification: example cells\n")
cat("Source: ", csv_path, "\n", sep = "")
cat(rule("="), "\n", sep = "")

## ---- Individual example cells -----------------------------------------------

for (cell in EXAMPLE_CELLS) {
  kk <- cell[1]; ee <- cell[2]
  idx <- which(abs(raw$k - kk) < 1e-9 & raw$prior_ess_2 == ee)
  if (length(idx) != 1) {
    stop(sprintf("cell k=%.1f ESS0=%d not uniquely found (%d matches)",
                 kk, ee, length(idx)), call. = FALSE)
  }
  r <- raw[idx, ]

  sc <- parse_numeric_list(r$screen_scenario_centers)
  sp <- parse_numeric_list(r$screen_scenario_powers)
  fc <- parse_numeric_list(r$final_scenario_centers)
  fp <- parse_numeric_list(r$final_scenario_powers)
  # NOTE: the two lists are ordered differently -> sort by centre.
  so <- order(sc); fo <- order(fc)
  sc <- sc[so]; sp <- sp[so]; fc <- fc[fo]; fp <- fp[fo]
  if (length(sc) != length(fc) || max(abs(sc - fc)) > 1e-9) {
    cat("    NOTE: screening and final HA grids do not agree.\n")
  }

  n_final <- r$certificate_trials_per_point
  lcb     <- wald_lower(fp, n_final)

  cat("\n", rule("-"), "\n", sep = "")
  cat(sprintf("Cell %d:  k = %.1f,  ESS0 = %d\n", r$cell_id, kk, ee))
  cat(rule("-"), "\n", sep = "")

  cat("  Planning\n")
  cat(sprintf("    alpha_target                    = %.6f\n", r$alpha_target))
  cat(sprintf("    alpha_plan (the search runs here) = %.6f   <- deflated by mesh + CP tail\n",
              r$alpha_plan))
  cat(sprintf("    mesh_allowance                  = %.6f\n", r$mesh_allowance))

  cat("  Thresholds\n")
  cat(sprintf("    q_end   = screen_crit             = %.6f   (search, alpha_plan, 50000 trials)\n",
              r$screen_crit))
  cat(sprintf("    q_cert  = crit_cert               = %.6f   (after %d bisection stages)\n",
              r$crit_cert, r$certificate_stages_used))
  cat(sprintf("    adjustment crit_cert - screen_crit = %+.6f\n", r$crit_adjustment))
  cat(sprintf("    reference crit_discrete_diagnostic = %.6f   (three-point rule)\n",
              r$crit_discrete_diagnostic))

  cat("  Power per HA centre (sorted by centre)\n")
  cat("    Centre       screening@q_end   final@q_cert   Wald LCB (final)\n")
  for (i in seq_along(fc)) {
    cat(sprintf("    %+8.4f     %12.5f   %12.5f   %13.5f\n", fc[i], sp[i], fp[i], lcb[i]))
  }
  cat(sprintf("    minimum      %12.5f   %12.5f   %13.5f\n",
              min(sp), min(fp), min(lcb)))
  cat(sprintf("    difference final - screening = %+.2f pp\n", 100 * (min(fp) - min(sp))))
  cat(sprintf("    power loss vs three-point rule = %+.2f pp\n",
              100 * (r$power_discrete_diagnostic - r$final_min_power)))

  cat("  Certificate and admissibility\n")
  cat(sprintf("    CERT                        = %.6f  (<= %.3f: %s)\n",
              r$CERT, ALPHA_TARGET, if (r$CERT <= ALPHA_TARGET) "yes" else "NO"))
  cat(sprintf("    alpha_at_cstar_diagnostic   = %.6f  (independent remeasurement)\n",
              r$alpha_at_cstar_diagnostic))
  cat(sprintf("    Rule A  min Wald LCB >= %.2f          : %s (min LCB = %.5f)\n",
              POWER_TARGET, if (min(lcb) >= POWER_TARGET) "yes" else "NO", min(lcb)))
  cat(sprintf("    Rule B  min P >= %.2f - %.2f*MCSE     : %s (threshold = %.5f)\n",
              POWER_TARGET, WALD_Z,
              if (min(fp) >= r$final_power_threshold) "yes" else "NO",
              r$final_power_threshold))
  cat(sprintf("    final_admissible (pipeline, rule B) = %s\n", r$final_admissible))

  cat("  Matching row in table_b_certification_full.tex\n")
  cat(sprintf("    %s & %d & %s & %s & %s & %s & %s & %s \\\\\n",
              fmt(kk, 1), ee, fmt_crit(r$screen_crit), fmt_crit(r$crit_cert),
              fmt(r$CERT, DIG_CERT), fmt(r$power_discrete_diagnostic, DIG_POWER),
              fmt(r$final_min_power, DIG_POWER),
              fmt(100 * (r$power_discrete_diagnostic - r$final_min_power), DIG_LOSS)))
}

## ---- Where does the screening-to-final difference come from? ----------------

cat("\n", rule("="), "\n", sep = "")
cat("All 90 cells: threshold adjustment vs power difference (screening -> final)\n")
cat(rule("="), "\n", sep = "")

adj    <- raw$crit_adjustment                                  # crit_cert - screen_crit
dpower <- 100 * (raw$final_min_power - raw$screen_min_power)   # pp, positive = gain

cat(sprintf("  crit_cert <= screen_crit in %d of %d cells\n", sum(adj <= 0), nrow(raw)))
cat(sprintf("  threshold adjustment (crit_cert - screen_crit, log-odds): min %+.6f, median %+.6f, max %+.6f\n",
            min(adj), median(adj), max(adj)))
cat(sprintf("  power difference final - screening [pp]       : min %+.2f, median %+.2f, max %+.2f\n",
            min(dpower), median(dpower), max(dpower)))
cat(sprintf("  cells with higher final power: %d of %d\n", sum(dpower > 0), nrow(raw)))
cat(sprintf("  correlation(threshold adjustment, power difference) = %+.3f\n",
            cor(adj, dpower)))

# Subset where the bisection left the screening threshold unchanged: there the
# difference cannot come from the bisection.
frozen <- adj == 0
cat(sprintf("\n  cells with crit_cert == screen_crit (threshold unchanged by the bisection): %d\n",
            sum(frozen)))
if (any(frozen)) {
  cat(sprintf("    power difference there [pp]: min %+.2f, median %+.2f, max %+.2f\n",
              min(dpower[frozen]), median(dpower[frozen]), max(dpower[frozen])))
  cat("    -> part of the difference comes from the evaluation itself\n")
  cat(sprintf("       (different seed band, %d instead of %d trials), not the bisection.\n",
              raw$certificate_trials_per_point[1], raw$screen_trials[1]))
}

mcse_screen <- 100 * sqrt(0.8 * 0.2 / raw$screen_trials)
mcse_final  <- 100 * sqrt(0.8 * 0.2 / raw$certificate_trials_per_point)
cat(sprintf("\n  MCSE of a single power at P=0.8: screening %.2f pp (n=%d), final %.2f pp (n=%d)\n",
            mcse_screen[1], raw$screen_trials[1], mcse_final[1],
            raw$certificate_trials_per_point[1]))

## ---- The loss definition used by the tables and the paper plot --------------
# analyze/analyze_method_comparison.R :: power_loss
#   = power_discrete_diagnostic - final_min_power
# The reference is NOT the screened threshold but the three-point rule
# (crit_discrete_diagnostic from _discrete_maxcrit, pilot_trials replications).
# Both arms come from the same backend (power_benefit) and the same three
# centres [0, -k*sigma, +k*sigma]. They differ in threshold, seed band and n.

cat("\n", rule("="), "\n", sep = "")
cat("Loss definition of the tables and the paper plot (three-point rule -> certificate)\n")
cat(rule("="), "\n", sep = "")

plot_loss <- 100 * (raw$power_discrete_diagnostic - raw$final_min_power)
crit_gap  <- raw$crit_cert - raw$crit_discrete_diagnostic
n_disc    <- raw$certificate_pilot_trials_planned / raw$certificate_n_points

cat(sprintf("  power_loss [pp]: min %.2f, median %.2f, mean %.2f, max %.2f\n",
            min(plot_loss), median(plot_loss), mean(plot_loss), max(plot_loss)))
cat(sprintf("  negative cells: %d of %d\n", sum(plot_loss < 0), nrow(raw)))
cat(sprintf("  crit_cert - crit_discrete (log-odds): min %+.6f, median %+.6f, max %+.6f  (>= 0 in %d/%d)\n",
            min(crit_gap), median(crit_gap), max(crit_gap),
            sum(crit_gap >= 0), nrow(raw)))
cat(sprintf("  n per arm: three-point rule %.0f (MCSE %.2f pp), certificate %d (MCSE %.2f pp)\n",
            n_disc[1], 100 * sqrt(0.8 * 0.2 / n_disc[1]),
            raw$certificate_trials_per_point[1], mcse_final[1]))
cat("\n  For comparison, the screening -> certificate difference:\n")
cat(sprintf("    [pp]: min %+.2f, median %+.2f, max %+.2f\n",
            min(dpower), median(dpower), max(dpower)))
cat("  The two quantities use different references and are not comparable.\n")
cat("\n")
