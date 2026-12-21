################################################################################
# ap_lipschitz_certification_tables.R
#
# Builds two LaTeX tables (booktabs) on the post-selection Lipschitz
# certification of the AP designs, from the AP optimisation result table.
#
# DATA SOURCE
#   Optimization/results/delivered/method_comparison_ap.csv
#   90 cells = grid k in {0.1,...,1.0} x ESS0 (prior_ess_2) in {2,...,10}.
#   Produced by experiments/hyperopt_grid_ap.py (--phase all), certificate
#   backend functions/certification.jl :: certify_min_crit_staged
#   (n_points = 360, cert_trials = 100000, K = 8 stages, delta_global = 0.025).
#   Exactly one run exists for this grid, the file shipped under
#   results/delivered/.
#
# COLUMN MAPPING
#   k            <- k
#   ESS0         <- prior_ess_2
#   m_{0,i}, N_init, c <- best_mu_prior_tuned, best_N_init, best_tp
#   q_end        <- screen_crit     (threshold set by the search, passed
#                                    to the certificate as initial_crit)
#   q_cert       <- crit_cert       (certified threshold, best_crit)
#   CERT         <- CERT            (upper bound on sup_c alpha(c))
#   three-point  <- power_discrete_diagnostic (min power at
#                   power         crit_discrete_diagnostic, _discrete_maxcrit,
#                                    n = 20000)
#   power@q_cert <- final_min_power (min power at q_cert, n = 100000 per HA point)
#   n            <- certificate_trials_per_point (= 100000)
#
# THRESHOLD DISPLAY
#   Thresholds are on the log-odds scale of the AP statistic (unbounded), printed
#   with DIG_CRIT decimals. Check (f) of step 2 warns if any is not finite.
#
# POWER LOSS
#   loss = power_discrete_diagnostic - final_min_power, in percentage points.
#   The reference is the three-point rule of the simulation pilot, i.e. the
#   critical value maximised over the three discrete centres
#   [0, -k*sigma, +k*sigma], the same definition as the plot "Power given up
#   by the Lipschitz certificate" in analyze/analyze_method_comparison.R.
#   Positive values are the price of the certificate. Both arms come from the
#   same backend (certification.jl :: power_benefit) and the same three centres.
#   They differ in the threshold, in the seed band and in n (20000 vs 100000,
#   MCSE 0.28 vs 0.13 pp at P = 0.8).
#   The three-point rule is calibrated only at three discrete centres and does
#   not itself guarantee level control over the continuum. It is a reference,
#   not an admissible alternative.
#
# FINAL POWER (diagnostic only: the paper reports the final power and does
#   not accept or reject a design by it)
#   Rule B is the former tolerance rule of the workflow
#   (workflow_common.py :: power_is_admissible):
#     min P  >=  power_target - z * MCSE(min P)
#   MCSE is the Monte Carlo standard error of the estimated power, here the
#   binomial sqrt(P(1-P)/n) with n = 100000 replications per alternative point,
#   the same quantity used in the randomisation-test branch. The rule requires
#   the target power to be met within simulation uncertainty. In the rerun it
#   holds in 89 of 90 cells (not at k = 0.4, ESS_0 = 7, final power 0.7937) and agrees
#   with the final_admissible column.
#
#   Rule A (min over the alternative grid of P - z*sqrt(P(1-P)/n) >= 0.80) is
#   a stricter variant that charges the
#   simulation uncertainty against the design. It is reported for information
#   only and fails in 5 cells of the rerun (k=0.3/ESS0=7, k=0.4/ESS0=7,
#   k=0.5/ESS0=2, k=0.9/ESS0=3, k=1.0/ESS0=7).
#
# LAST UPDATED: 2026-10-24 (rerun data of 2026-10-21)
#
# KEY FIGURES FROM STEP 2 (console output of the last run)
#   min CERT over all cells  = 0.0236   (paper: 0.0236)
#   max CERT over all cells  = 0.0250
#   power loss [pp]          : min 0.4, median 2.0, mean 2.0, max 3.6
#                              no negative cell
#                              (paper: median 2.0, at most 3.6)
#   power admissibility rule B : satisfied in 89 of 90 cells
#
# OUTPUT
#   analyze/tables/table_a_certification_by_k.tex   (10 rows, tabular)
#   analyze/tables/table_b_certification_full.tex   (90 rows, longtable)
#
# Base R only. No dependency on kableExtra, xtable or dplyr.
################################################################################

## ---- Parameters -------------------------------------------------------------

# Absolute path to the directory holding this script. It is used whenever the
# automatic detection below cannot determine the location, which is what
# happens when the script is run by selecting all lines in an editor and
# sending them to an R console. Set to NULL to rely on detection only.
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

RESULTS_CSV      <- "../results/delivered/method_comparison_ap.csv"
OUT_DIR          <- "tables"
OUT_TABLE_A      <- "table_a_certification_by_k.tex"
OUT_TABLE_B      <- "table_b_certification_full.tex"

ALPHA_TARGET     <- 0.025   # certification bound: CERT <= ALPHA_TARGET
POWER_TARGET     <- 0.80    # target power
WALD_Z           <- 1.96    # z quantile used in the MCSE margin

EXPECTED_K       <- c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
EXPECTED_ESS0    <- 2:10
EXPECTED_CELLS   <- length(EXPECTED_K) * length(EXPECTED_ESS0)  # 90

# Values reported in the paper, against which step 2 checks.
# PAPER_POWER_LOSS_STAT selects which statistic of the power loss is compared
# with PAPER_POWER_LOSS_PP: "mean", "median" or "max".
PAPER_POWER_LOSS_PP   <- 2.0
PAPER_POWER_LOSS_STAT <- "median"
PAPER_MIN_CERT        <- 0.0236

# Rounding
DIG_CERT   <- 4   # CERT
DIG_CRIT   <- 4   # q_end, q_cert
DIG_POWER  <- 3   # power
DIG_LOSS   <- 1   # power loss in percentage points
DIG_HYPER  <- 2   # m_{0,i}, c

## ---- Helpers ----------------------------------------------------------------

# Fixed number of decimals, "-0.0" is normalised to "0.0".
fmt <- function(x, digits) {
  out <- sprintf(paste0("%.", digits, "f"), x)
  sub("^-(0\\.?0*)$", "\\1", out)
}

# Critical values of the AP test, on the log-odds scale of the statistic.
fmt_crit <- function(x, digits = DIG_CRIT) fmt(x, digits)

# "[0.826425, 0.8182875, 0.8147125]" -> c(0.826425, 0.8182875, 0.8147125)
parse_numeric_list <- function(s) {
  s <- gsub("^\\s*\\[|\\]\\s*$", "", s)
  parts <- strsplit(s, ",", fixed = TRUE)[[1]]
  parts <- trimws(parts)
  parts <- parts[nzchar(parts)]
  as.numeric(parts)
}

wald_margin <- function(p, n, z = WALD_Z) z * sqrt(p * (1 - p) / n)
wald_lower  <- function(p, n, z = WALD_Z) p - wald_margin(p, n, z)

# Aborts as soon as a required column is missing or contains NA / empty values.
require_column <- function(df, column, numeric = TRUE) {
  if (!column %in% names(df)) {
    stop(sprintf("column '%s' missing in %s", column, RESULTS_CSV), call. = FALSE)
  }
  v <- df[[column]]
  if (is.character(v)) v[!nzchar(trimws(v))] <- NA_character_
  if (anyNA(v)) {
    bad <- which(is.na(v))
    stop(sprintf("column '%s' has missing values in row(s): %s",
                 column, paste(bad, collapse = ", ")), call. = FALSE)
  }
  if (numeric) {
    num <- suppressWarnings(as.numeric(v))
    if (anyNA(num)) {
      bad <- which(is.na(num))
      stop(sprintf("column '%s' is not numeric throughout, row(s): %s",
                   column, paste(bad, collapse = ", ")), call. = FALSE)
    }
    return(num)
  }
  v
}

rule <- function(char = "-", n = 78) paste(rep(char, n), collapse = "")

## ---- Locate the script directory --------------------------------------------

# A candidate is accepted only if RESULTS_CSV actually resolves from it, so the
# result is verified rather than guessed. Order:
#   1. Rscript          -> --file=
#   2. source("...")    -> ofile in the calling frame
#   3. SCRIPT_DIR_DEFAULT
#   4. walk up from getwd() and probe the usual repository layouts
# Step 4 covers running the script from an editor selection, where neither
# --file= nor ofile exists. No setwd() is performed, every path is absolute.

resolves <- function(dir) {
  !is.null(dir) && nzchar(dir) && dir.exists(dir) &&
    file.exists(file.path(dir, "ap_lipschitz_certification_tables.R"))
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
    "  Looking for: ap_lipschitz_certification_tables.R\n",
    "  Working directory: ", getwd(), "\n",
    "  SCRIPT_DIR_DEFAULT: ", SCRIPT_DIR_DEFAULT, "\n",
    "  Fix: set SCRIPT_DIR_DEFAULT at the top of this script to the folder\n",
    "  that contains it, or setwd() into that folder before running."),
    call. = FALSE)
}

script_dir <- find_script_dir()
csv_path   <- normalizePath(file.path(script_dir, RESULTS_CSV))
csv_mtime  <- format(file.info(csv_path)$mtime, "%Y-%m-%d %H:%M:%S %Z")

## ---- Read -------------------------------------------------------------------

raw <- read.csv(csv_path, stringsAsFactors = FALSE, check.names = FALSE)

dat <- data.frame(
  cell_id    = require_column(raw, "cell_id"),
  k          = require_column(raw, "k"),
  ess0       = require_column(raw, "prior_ess_2"),
  m0         = require_column(raw, "best_mu_prior_tuned"),
  n_init     = require_column(raw, "best_N_init"),
  c_tp       = require_column(raw, "best_tp"),
  q_end      = require_column(raw, "screen_crit"),
  q_cert     = require_column(raw, "crit_cert"),
  cert       = require_column(raw, "CERT"),
  pow_disc   = require_column(raw, "power_discrete_diagnostic"),
  pow_cert   = require_column(raw, "final_min_power"),
  q_disc     = require_column(raw, "crit_discrete_diagnostic"),
  n_final    = require_column(raw, "certificate_trials_per_point"),
  n_disc     = require_column(raw, "certificate_pilot_trials_planned") /
               require_column(raw, "certificate_n_points"),
  stringsAsFactors = FALSE
)
certified_chr <- require_column(raw, "certified", numeric = FALSE)
dat$certified <- toupper(trimws(certified_chr)) %in% c("TRUE", "T", "1")

scen_raw <- require_column(raw, "final_scenario_powers", numeric = FALSE)
scen_powers <- lapply(scen_raw, parse_numeric_list)
unreadable <- vapply(scen_powers, function(x) length(x) == 0 || anyNA(x), logical(1))
if (any(unreadable)) {
  stop(sprintf("final_scenario_powers unreadable in row(s): %s",
               paste(which(unreadable), collapse = ", ")), call. = FALSE)
}

# Rule A (for information, stricter): Wald lower bound, minimised over the
# alternative grid of each cell.
dat$lcb_min <- mapply(function(p, n) min(wald_lower(p, n)), scen_powers, dat$n_final)

# Rule B (former tolerance rule, diagnostic, workflow_common.py :: power_is_admissible):
# min P >= POWER_TARGET - WALD_Z * MCSE(min P), threshold clipped at 0.
dat$thresh_b     <- pmax(0, POWER_TARGET - wald_margin(dat$pow_cert, dat$n_final))
dat$admissible_b <- dat$pow_cert >= dat$thresh_b
dat$final_admissible <- toupper(trimws(
  require_column(raw, "final_admissible", numeric = FALSE))) %in% c("TRUE", "T", "1")

# Power loss relative to the three-point rule of the simulation pilot: power at
# crit_discrete_diagnostic minus power at crit_cert, in percentage points.
# Positive = the certificate costs power. Same definition as the plot in
# analyze/analyze_method_comparison.R.
dat$loss_pp <- 100 * (dat$pow_disc - dat$pow_cert)

dat <- dat[order(dat$k, dat$ess0), ]

## ---- Step 2: consistency checks ---------------------------------------------

cat(rule("="), "\n", sep = "")
cat("STEP 2: consistency checks\n")
cat("Source : ", csv_path, "\n", sep = "")
cat("Dated  : ", csv_mtime, "\n", sep = "")
cat(rule("="), "\n\n", sep = "")

# (a) grid completeness
cat("[a] Grid completeness\n")
cat(sprintf("    Rows in the file: %d (expected: %d)\n", nrow(dat), EXPECTED_CELLS))
expected_grid <- expand.grid(k = EXPECTED_K, ess0 = EXPECTED_ESS0)
key_expected  <- sprintf("k=%.1f, ESS0=%d", expected_grid$k, expected_grid$ess0)
key_observed  <- sprintf("k=%.1f, ESS0=%d", dat$k, dat$ess0)
missing_cells <- setdiff(key_expected, key_observed)
extra_cells   <- setdiff(key_observed, key_expected)
dup_cells     <- unique(key_observed[duplicated(key_observed)])
if (length(missing_cells)) cat("    MISSING   :", paste(missing_cells, collapse = "; "), "\n")
if (length(extra_cells))   cat("    UNEXPECTED:", paste(extra_cells, collapse = "; "), "\n")
if (length(dup_cells))     cat("    DUPLICATE :", paste(dup_cells, collapse = "; "), "\n")
if (!length(missing_cells) && !length(extra_cells) && !length(dup_cells)) {
  cat("    OK: exactly one row per (k, ESS0) combination.\n")
}
cat("\n")

# (b) CERT <= alpha_target
cat("[b] Certification bound CERT <= ", fmt(ALPHA_TARGET, 3), "\n", sep = "")
viol_cert <- dat[dat$cert > ALPHA_TARGET, ]
if (nrow(viol_cert)) {
  cat(sprintf("    VIOLATED in %d cell(s):\n", nrow(viol_cert)))
  for (i in seq_len(nrow(viol_cert))) {
    cat(sprintf("      k=%.1f ESS0=%d  CERT=%.6f\n",
                viol_cert$k[i], viol_cert$ess0[i], viol_cert$cert[i]))
  }
} else {
  cat("    OK: satisfied in all ", nrow(dat), " cells.\n", sep = "")
}
n_not_certified <- sum(!dat$certified)
if (n_not_certified) {
  cat(sprintf("    NOTE: flag 'certified' is FALSE in %d cell(s).\n", n_not_certified))
} else {
  cat("    Flag 'certified' is TRUE in every cell.\n")
}
cat("\n")

# (c) Final power, diagnostic only. Rule B is the former tolerance rule
#     (workflow_common.py :: power_is_admissible). Rule A is the stricter
#     variant. Neither accepts or rejects a design.
cat("[c] Final power vs. target, diagnostic  (n = ", paste(unique(dat$n_final), collapse = "/"),
    " trials per alternative point)\n", sep = "")

cat("    Rule B (former tolerance rule): min P >= ", fmt(POWER_TARGET, 2),
    " - ", WALD_Z, "*MCSE(min P)\n", sep = "")
viol_b <- dat[!dat$admissible_b, ]
if (nrow(viol_b)) {
  cat(sprintf("      VIOLATED in %d of %d cell(s):\n", nrow(viol_b), nrow(dat)))
  for (i in seq_len(nrow(viol_b))) {
    cat(sprintf("        k=%.1f ESS0=%2d  min final power=%.5f  threshold=%.5f\n",
                viol_b$k[i], viol_b$ess0[i], viol_b$pow_cert[i], viol_b$thresh_b[i]))
  }
} else {
  cat("      OK: satisfied in all ", nrow(dat), " cells.\n", sep = "")
}
n_flag_mismatch <- sum(dat$admissible_b != dat$final_admissible)
if (n_flag_mismatch) {
  cat(sprintf("      NOTE: disagrees with column final_admissible in %d cell(s).\n",
              n_flag_mismatch))
} else {
  cat("      Agrees with the pipeline column 'final_admissible'.\n")
}

cat("\n    Rule A (for information, stricter): min over the alternative grid of P - ",
    WALD_Z, "*sqrt(P(1-P)/n) >= ", fmt(POWER_TARGET, 2), "\n", sep = "")
viol_lcb <- dat[dat$lcb_min < POWER_TARGET, ]
if (nrow(viol_lcb)) {
  cat(sprintf("      violated in %d of %d cell(s):\n", nrow(viol_lcb), nrow(dat)))
  for (i in seq_len(nrow(viol_lcb))) {
    cat(sprintf("        k=%.1f ESS0=%2d  min final power=%.5f  Wald LCB=%.5f  (shortfall %.5f)\n",
                viol_lcb$k[i], viol_lcb$ess0[i], viol_lcb$pow_cert[i],
                viol_lcb$lcb_min[i], POWER_TARGET - viol_lcb$lcb_min[i]))
  }
  cat("      (Rule A is a stricter variant, for information only.)\n")
} else {
  cat("      OK: satisfied in all ", nrow(dat), " cells.\n", sep = "")
}
cat("\n")

# (d) key figures
min_cert     <- min(dat$cert)
max_cert     <- max(dat$cert)
mean_loss_pp <- mean(dat$loss_pp)
max_loss_pp  <- max(dat$loss_pp)
cat("[d] Key figures\n")
cat(rule("-"), "\n", sep = "")
cat(sprintf("    min CERT over all cells         = %s\n", fmt(min_cert, DIG_CERT)))
cat(sprintf("    max CERT over all cells         = %s\n", fmt(max_cert, DIG_CERT)))
cat("    power loss vs three-point rule [pp]:\n")
cat(sprintf("      min %s, median %s, mean %s, max %s\n",
            fmt(min(dat$loss_pp), DIG_LOSS), fmt(median(dat$loss_pp), DIG_LOSS),
            fmt(mean_loss_pp, DIG_LOSS), fmt(max_loss_pp, DIG_LOSS)))
cat(sprintf("      negative cells: %d of %d\n", sum(dat$loss_pp < 0), nrow(dat)))
cat(sprintf("    min final power over all cells  = %s\n", fmt(min(dat$pow_cert), DIG_POWER)))
cat(rule("-"), "\n", sep = "")
cat(sprintf("    Note: the three-point reference uses n = %.0f replications\n", dat$n_disc[1]))
cat(sprintf("          (MCSE %.2f pp at P = 0.8), the certificate n = %.0f (MCSE %.2f pp).\n",
            100 * sqrt(0.8 * 0.2 / dat$n_disc[1]),
            dat$n_final[1], 100 * sqrt(0.8 * 0.2 / dat$n_final[1])))

# comparison with the values reported in the paper
cat("\n[e] Comparison with the values reported in the paper\n")
check_paper <- function(label, observed, expected, digits) {
  obs <- as.numeric(fmt(observed, digits))
  exp <- as.numeric(fmt(expected, digits))
  if (isTRUE(all.equal(obs, exp))) {
    cat(sprintf("    OK        %-28s observed %s = paper %s\n",
                label, fmt(observed, digits), fmt(expected, digits)))
  } else {
    cat(sprintf("    DEVIATION %-28s observed %s, paper %s  (difference %s)\n",
                label, fmt(observed, digits), fmt(expected, digits),
                fmt(observed - expected, digits)))
  }
}
paper_loss_observed <- switch(
  PAPER_POWER_LOSS_STAT,
  mean   = mean_loss_pp,
  median = median(dat$loss_pp),
  max    = max_loss_pp,
  stop("PAPER_POWER_LOSS_STAT must be 'mean', 'median' or 'max'", call. = FALSE)
)
check_paper(paste0(PAPER_POWER_LOSS_STAT, " power loss (pp)"),
            paper_loss_observed, PAPER_POWER_LOSS_PP, DIG_LOSS)
check_paper("min CERT", min_cert, PAPER_MIN_CERT, DIG_CERT)
cat("\n")

# (f) critical values are finite log-odds thresholds of the AP statistic.
crit_all <- c(dat$q_end, dat$q_cert)
cat("[f] Critical values (log-odds scale)\n")
if (any(!is.finite(crit_all))) {
  bad <- which(!is.finite(crit_all))
  cat(sprintf("    WARNING: %d threshold(s) not finite:\n", length(bad)))
  cell_of <- rep(sprintf("k=%.1f ESS0=%d", dat$k, dat$ess0), 2)
  col_of  <- rep(c("q_end", "q_cert"), each = nrow(dat))
  for (i in bad) {
    cat(sprintf("      %s  %s = %.17g\n", cell_of[i], col_of[i], crit_all[i]))
  }
} else {
  cat(sprintf("    OK: all %d thresholds finite, range [%.4f, %.4f].\n",
              length(crit_all), min(crit_all), max(crit_all)))
}
cat("\n")

## ---- LaTeX building blocks --------------------------------------------------

provenance <- c(
  "% Generated by analyze/ap_lipschitz_certification_tables.R",
  paste0("% Data source : ", basename(csv_path)),
  paste0("% Data dated  : ", csv_mtime),
  paste0("% Generated   : ", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste0("% min CERT = ", fmt(min_cert, DIG_CERT),
         ", max CERT = ", fmt(max_cert, DIG_CERT)),
  paste0("% power loss vs three-point rule: mean ",
         fmt(mean_loss_pp, DIG_LOSS), " pp, max ", fmt(max_loss_pp, DIG_LOSS), " pp")
)

out_dir <- file.path(script_dir, OUT_DIR)
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

## ---- Step 3: Table A (10 rows, aggregated per k) ----------------------------

ks <- sort(unique(dat$k))
rows_a <- character(0)
for (kk in ks) {
  sub <- dat[dat$k == kk, ]
  rows_a <- c(rows_a, paste0(
    fmt(kk, 1), " & ",
    nrow(sub), " & ",
    fmt(min(sub$cert), DIG_CERT), " & ",
    fmt(max(sub$cert), DIG_CERT), " & ",
    fmt(mean(sub$loss_pp), DIG_LOSS), " & ",
    fmt(max(sub$loss_pp), DIG_LOSS), " & ",
    fmt(min(sub$pow_cert), DIG_POWER), " & ",
    if (all(sub$certified & sub$cert <= ALPHA_TARGET)) "yes" else "no",
    " \\\\"
  ))
}

table_a <- c(
  provenance,
  "% Requires: \\usepackage{booktabs}",
  "\\begin{table}[htbp]",
  "  \\centering",
  paste0("  \\caption{Post-selection Lipschitz certification of the AP designs, ",
         "aggregated over the nine values of $\\mathrm{ESS}_0 \\in \\{2,\\dots,10\\}$ ",
         "for each $k$. $\\mathrm{CERT}$ is the certified upper bound on ",
         "$\\sup_{u\\in[-k,k]} \\alpha_{\\theta,q}(u)$. The power loss is the minimum ",
         "power under the three-point rule of the simulation pilot minus the minimum ",
         "power at $q^{\\mathrm{cert}}$, in percentage points.}"),
  "  \\label{tab:ap-cert-by-k}",
  "  \\begin{tabular}{rrrrrrrc}",
  "    \\toprule",
  paste0("    $k$ & Cells & $\\min \\mathrm{CERT}$ & $\\max \\mathrm{CERT}$ & ",
         "mean power loss (pp) & $\\max$ power loss (pp) & ",
         "$\\min$ final power & all certified \\\\"),
  "    \\midrule",
  paste0("    ", rows_a),
  "    \\bottomrule",
  "  \\end{tabular}",
  "\\end{table}"
)

path_a <- file.path(out_dir, OUT_TABLE_A)
writeLines(table_a, path_a)

## ---- Step 4: Table B (90 rows, longtable) -----------------------------------

rows_b <- paste0(
  "  ", fmt(dat$k, 1), " & ",
  sprintf("%d", dat$ess0), " & ",
  fmt(dat$m0, DIG_HYPER), " & ",
  sprintf("%d", as.integer(round(dat$n_init))), " & ",
  fmt(dat$c_tp, DIG_HYPER), " & ",
  fmt_crit(dat$q_end), " & ",
  fmt_crit(dat$q_cert), " & ",
  fmt(dat$cert, DIG_CERT), " & ",
  fmt(dat$pow_disc, DIG_POWER), " & ",
  fmt(dat$pow_cert, DIG_POWER), " & ",
  fmt(dat$loss_pp, DIG_LOSS), " \\\\"
)

header_b <- paste0(
  "  $k$ & $\\mathrm{ESS}_0$ & $m_{0,i}$ & $N_{\\mathrm{init}}$ & $c$ & ",
  "$q^{\\mathrm{end}}$ & $q^{\\mathrm{cert}}$ & ",
  "$\\mathrm{CERT}$ & three-point power & final power at $q^{\\mathrm{cert}}$ & ",
  "loss (pp) \\\\"
)

table_b <- c(
  provenance,
  "% Requires: \\usepackage{booktabs} and \\usepackage{longtable}",
  "\\begin{longtable}{rrrrrrrrrrr}",
  paste0("  \\caption{Post-selection Lipschitz certification of all ", nrow(dat),
         " AP designs with $k>0$ on the $k \\times \\mathrm{ESS}_0$ grid, with the ",
         "selected $m_{0,i}$, $N_{\\mathrm{init}}$ and $c$. $q^{\\mathrm{end}}$ is ",
         "the screening threshold, $q^{\\mathrm{cert}}$ the certified threshold. ",
         "Three-point power and loss as in Table~\\ref{tab:ap-cert-by-k}. ",
         "Thresholds are on the log-odds scale of the AP statistic.}",
         " \\label{tab:ap-cert-full} \\\\"),
  "  \\toprule",
  header_b,
  "  \\midrule",
  "  \\endfirsthead",
  "  \\multicolumn{11}{l}{\\textit{Table \\ref{tab:ap-cert-full} continued}} \\\\",
  "  \\toprule",
  header_b,
  "  \\midrule",
  "  \\endhead",
  "  \\midrule",
  "  \\multicolumn{11}{r}{\\textit{Continued on the next page}} \\\\",
  "  \\endfoot",
  "  \\bottomrule",
  "  \\endlastfoot",
  rows_b,
  "\\end{longtable}"
)

path_b <- file.path(out_dir, OUT_TABLE_B)
writeLines(table_b, path_b)

## ---- Wrap-up ----------------------------------------------------------------

cat(rule("="), "\n", sep = "")
cat("Files written\n")
cat(rule("="), "\n", sep = "")
cat("  ", normalizePath(path_a), sprintf("  (%d LaTeX lines, %d data rows)\n",
                                         length(table_a), length(rows_a)), sep = "")
cat("  ", normalizePath(path_b), sprintf("  (%d LaTeX lines, %d data rows)\n",
                                         length(table_b), length(rows_b)), sep = "")
cat("\nRequired packages in the preamble: \\usepackage{booktabs}, \\usepackage{longtable}\n")

cat("\n", rule("-"), "\n", sep = "")
cat("First 5 lines of ", OUT_TABLE_A, "\n", sep = "")
cat(rule("-"), "\n", sep = "")
writeLines(head(readLines(path_a), 5))

cat("\n", rule("-"), "\n", sep = "")
cat("First 5 lines of ", OUT_TABLE_B, "\n", sep = "")
cat(rule("-"), "\n", sep = "")
writeLines(head(readLines(path_b), 5))
cat("\n")
