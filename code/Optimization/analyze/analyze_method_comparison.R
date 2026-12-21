#!/usr/bin/env Rscript

# ---------------------------------------------------------------------------
# HOW TO RUN
#   - select everything in the editor and send it to the console (Shift+Enter),
#   - source("analyze_method_comparison.R"), or
#   - Rscript analyze_method_comparison.R [--ap=... --randomization_test=... --out=...]
# An editor selection leaves behind neither --file= nor $ofile, so the script
# location cannot be derived from the call. SCRIPT_DIR_DEFAULT below is the
# anchor for that case. Every candidate directory is accepted only once
# plot_helpers.R is actually found in it, so the result is verified rather than
# guessed. Set SCRIPT_DIR_DEFAULT if the folder ever moves.
# ---------------------------------------------------------------------------
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

ANCHOR_FILE <- "plot_helpers.R"

resolves <- function(dir) {
  is.character(dir) && length(dir) == 1 && !is.na(dir) && nzchar(dir) &&
    dir.exists(dir) && file.exists(file.path(dir, ANCHOR_FILE))
}

get_script_dir <- function() {
  # 1. Rscript path/to/file.R  ->  --file= is set
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    cand <- dirname(normalizePath(sub("^--file=", "", file_arg[1]),
                                  mustWork = FALSE))
    if (resolves(cand)) return(cand)
  }
  # 2. source("path/to/file.R")  ->  the sourcing frame carries $ofile
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- sys.frame(i)$ofile
    if (is.character(ofile) && length(ofile) == 1 && nzchar(ofile)) {
      cand <- dirname(normalizePath(ofile, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
  # 3. Editor selection sent to the console: the open tab is the best guess.
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    path <- tryCatch(rstudioapi::getSourceEditorContext()$path,
                     error = function(e) NULL)
    if (is.character(path) && length(path) == 1 && nzchar(path)) {
      cand <- dirname(normalizePath(path, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
  # 4. The hard-coded default, then a walk up from the working directory.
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
  stop("cannot locate the script directory.\n",
       "  Looking for: ", ANCHOR_FILE, "\n",
       "  Working directory: ", getwd(), "\n",
       "  SCRIPT_DIR_DEFAULT: ", SCRIPT_DIR_DEFAULT, "\n",
       "  Fix: set SCRIPT_DIR_DEFAULT at the top of this script.",
       call. = FALSE)
}

parse_named_args <- function(defaults) {
  # Only Rscript passes arguments for this script. In an interactive session
  # commandArgs() carries the front-end's own flags ("--interactive",
  # "--no-echo", ...), which must not be mistaken for arguments and must not
  # abort the run, which is what happens when the file is sent to the console.
  if (interactive()) return(defaults)
  args <- commandArgs(trailingOnly = TRUE)
  for (arg in args) {
    if (!grepl("^--[^=]+=", arg))
      stop("Arguments must use --name=value syntax: ", arg)
    pieces <- strsplit(sub("^--", "", arg), "=", fixed = TRUE)[[1]]
    name <- pieces[1]
    value <- paste(pieces[-1], collapse = "=")
    if (!name %in% names(defaults)) stop("Unknown argument: --", name)
    defaults[[name]] <- value
  }
  defaults
}

script_dir <- get_script_dir()
source(file.path(script_dir, "plot_helpers.R"))

base_dir <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
default_ap <- file.path(base_dir, "results/delivered/method_comparison_ap.csv")
default_randomization_test <- file.path(base_dir, "results/delivered/method_comparison_randomization_test.csv")
# k = 0 is the no-misspecification reference and was run by a separate pipeline
# (experiments/hyperopt_k0_{ap,randomization_test}.py): a single scenario centre, alpha controlled
# exactly there, hence no Lipschitz certificate. Its rows are kept in their own
# files and only joined onto the k > 0 grid here, so the provenance of each run
# stays visible. The AP file therefore lacks the certificate columns, which come
# out as NA below and are handled explicitly at the certificate figure.
default_ap_k0 <- file.path(base_dir, "results/delivered/method_comparison_ap_k0.csv")
default_randomization_test_k0 <- file.path(base_dir, "results/delivered/method_comparison_randomization_test_k0.csv")
args <- parse_named_args(list(
  ap = default_ap,
  randomization_test = default_randomization_test,
  ap_k0 = default_ap_k0,
  randomization_test_k0 = default_randomization_test_k0,
  out = file.path(script_dir, "plots")
))

required_raw <- c(
  "cell_id", "k", "prior_ess_2", "test_type",
  "final_admissible", "final_p_star", "final_min_power",
  "final_power_threshold"
)
ap <- read.csv(args$ap, stringsAsFactors = FALSE, check.names = FALSE)
randomization_test <- read.csv(args$randomization_test, stringsAsFactors = FALSE, check.names = FALSE)
ap_k0 <- read.csv(args$ap_k0, stringsAsFactors = FALSE, check.names = FALSE)
randomization_test_k0 <- read.csv(args$randomization_test_k0, stringsAsFactors = FALSE, check.names = FALSE)

as_bool <- function(x) {
  if (is.logical(x)) return(x)
  normalized <- tolower(as.character(x))
  missing <- is.na(x) | normalized %in% c("", "na")
  invalid <- !missing & !normalized %in% c("true", "false", "1", "0")
  if (any(invalid))
    stop("Invalid boolean values: ", paste(unique(x[invalid]), collapse = ", "))
  result <- rep(NA, length(x))
  result[!missing] <- normalized[!missing] %in% c("true", "1")
  as.logical(result)
}

validate_result <- function(data, expected_type, path) {
  missing <- setdiff(required_raw, names(data))
  if (length(missing) > 0)
    stop(path, " lacks: ", paste(missing, collapse = ", "))
  observed_types <- unique(as.character(data$test_type))
  if (!identical(observed_types, expected_type))
    stop(path, " must contain only test_type=", expected_type)
  keys <- data[c("cell_id", "k", "prior_ess_2")]
  if (anyDuplicated(keys)) stop(path, " contains duplicate grid cells")
  data$final_admissible <- as_bool(data$final_admissible)
  data
}

ap <- validate_result(ap, "ap", args$ap)
randomization_test <- validate_result(randomization_test, "randomization_test", args$randomization_test)
ap_k0 <- validate_result(ap_k0, "ap", args$ap_k0)
randomization_test_k0 <- validate_result(randomization_test_k0, "randomization_test", args$randomization_test_k0)

# The k = 0 files must contribute exactly the k = 0 row of the grid: same ESS0
# values, no overlap with the k > 0 cells. Their cell_id range (101..109) is
# disjoint from the main grid (1..90), so the join key stays unique.
K0_VALUE <- 0
check_k0 <- function(data, main, path) {
  if (!all(data$k == K0_VALUE))
    stop(path, " must contain only k = ", K0_VALUE)
  if (!setequal(data$prior_ess_2, main$prior_ess_2))
    stop(path, " covers different ESS0 values than the k > 0 grid")
  if (any(main$k == K0_VALUE))
    stop("the k > 0 grid already contains k = ", K0_VALUE, " rows")
  data
}
ap_k0 <- check_k0(ap_k0, ap, args$ap_k0)
randomization_test_k0 <- check_k0(randomization_test_k0, randomization_test, args$randomization_test_k0)

# bind_rows fills the certificate columns absent from the k = 0 AP file with NA.
ap <- bind_rows(ap, ap_k0)
randomization_test <- bind_rows(randomization_test, randomization_test_k0)

key <- function(data) paste(data$cell_id, data$k, data$prior_ess_2, sep = "|")
if (anyDuplicated(key(ap))) stop("AP grid cells are not unique after adding k = 0")
if (!setequal(key(ap), key(randomization_test))) stop("AP and RT grid cells do not match")
long <- bind_rows(ap, randomization_test) |>
  mutate(
    k_factor = factor(k, levels = sort(unique(k))),
    prior_ess_2 = as.integer(prior_ess_2)
  )

ap <- long |> filter(test_type == "ap")
randomization_test <- long |>
  filter(test_type == "randomization_test") |>
  mutate(
    power_admissible = final_min_power >= final_power_threshold
  )
if (nrow(ap) != nrow(randomization_test)) stop("AP and RT row counts differ")
wide <- ap |>
  transmute(
    cell_id, k, prior_ess_2,
    ap_admissible = final_admissible,
    ap_p_star_final = final_p_star,
    ap_final_power = final_min_power
  ) |>
  inner_join(
    randomization_test |>
      transmute(
        cell_id, k, prior_ess_2,
        randomization_test_admissible = power_admissible,
        randomization_test_p_star_final = final_p_star,
        randomization_test_final_power = final_min_power,
        randomization_test_verification_trials = verification_trials
      ),
    by = c("cell_id", "k", "prior_ess_2"),
    relationship = "one-to-one"
  ) |>
  mutate(
    both_admissible = ap_admissible & randomization_test_admissible,
    p_star_difference_ap_minus_randomization_test_all = ap_p_star_final - randomization_test_p_star_final,
    power_difference_ap_minus_randomization_test = ap_final_power - randomization_test_final_power,
    randomization_test_binomial_mcse = sqrt(
      randomization_test_final_power * (1 - randomization_test_final_power) / randomization_test_verification_trials
    ),
    power_difference_in_randomization_test_mcse =
      power_difference_ap_minus_randomization_test / randomization_test_binomial_mcse,
    k_factor = factor(k, levels = sort(unique(k))),
    prior_ess_2 = as.integer(prior_ess_2)
  )

out_dir <- args$out
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Title deliberately not "Certified ...": the k = 0 row carries no certificate,
# so the panel now mixes certified (k > 0) and pointwise-calibrated (k = 0) designs.
p_ap <- pstar_heatmap(ap, expression("AP Test patient benefit (" * italic(p) * "*)"))
p_diff <- difference_heatmap(wide)
p_paper <- p_ap + p_diff + plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 20, face = "bold"))

p_paper

save_plot(p_paper, "paper_heatmaps_ap_diff_final", out_dir, width = 18, height = 7)

# ---------------------------------------------------------------------------
# Second figure: what the Lipschitz certificate costs in power
# ---------------------------------------------------------------------------
# The discrete three-point rule calibrates alpha only at the nodes {0, +-k*sigma}.
# The certificate bounds sup_c alpha(c) over the whole interval and therefore
# needs a larger critical value. The price is paid in power.

# Final power at the certified AP critical value versus independently verified
# RT power. A shared scale makes cellwise and between-method comparisons direct.
power_limits <- range(c(ap$final_min_power, randomization_test$final_min_power), na.rm = TRUE)
lower_randomization_test <- wide |> filter(power_difference_ap_minus_randomization_test > 0)
mcse_q <- quantile(lower_randomization_test$power_difference_in_randomization_test_mcse,
                   c(0, 0.25, 0.5, 0.75, 1), na.rm = TRUE)
message(sprintf(
  paste0("RT power is lower than AP power in %d/%d cells; ",
         "AP-RT gap in binomial RT MCSEs: mean %.2f, ",
         "min %.2f, Q1 %.2f, median %.2f, Q3 %.2f, max %.2f"),
  nrow(lower_randomization_test), nrow(wide),
  mean(lower_randomization_test$power_difference_in_randomization_test_mcse, na.rm = TRUE),
  mcse_q[[1]], mcse_q[[2]], mcse_q[[3]], mcse_q[[4]], mcse_q[[5]]
))
power_limits[1] <- min(power_limits[1], 0.8)
power_limits[2] <- max(power_limits[2], 0.8)
p_power_ap <- power_heatmap(ap, "AP Test final power", power_limits)
p_power_diff <- metric_heatmap(
  wide, "power_difference_ap_minus_randomization_test",
  "AP Test minus Randomization Test power", "power difference", midpoint = 0)
p_power <- p_power_ap + p_power_diff +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 20, face = "bold"))

save_plot(p_power, "paper_heatmaps_power_ap_randomization_test", out_dir, width = 18, height = 7)
#
# Both quantities must come from the SAME optimized designs, otherwise the
# comparison silently mixes two studies. The design-identity check below is not
# cosmetic: certification numbers from an earlier, differently optimized design
# set disagree with these results in all 90 cells, and nothing but the check
# would reveal that the two halves of the figure came from two studies.

required_cert <- c(
  "cell_id", "k", "prior_ess_2", "certified",
  "best_mu_prior_tuned", "best_N_init", "best_tp",
  "power_discrete_diagnostic", "final_min_power"
)

cert <- ap
if (!all(required_cert %in% names(cert)))
  stop("Certification file lacks: ", paste(setdiff(required_cert, names(cert)), collapse = ", "))

cert$certified <- as_bool(cert$certified)
# At k = 0 there is no misspecification set to bound: alpha is controlled exactly
# at the single assumed centre, so the pipeline runs no certificate at all and
# leaves the certificate columns empty. Those rows are therefore exempt from the
# checks below, and the two certificate panels label them instead of pretending
# a number was measured.
has_certificate <- cert$k > K0_VALUE
if (!all(cert$certified[has_certificate]))
  stop("Certification file contains cells that were not certified: ",
       paste(cert$cell_id[has_certificate][!cert$certified[has_certificate]],
             collapse = ", "))
if (any(is.na(cert$power_discrete_diagnostic[has_certificate])))
  stop("Cells with k > 0 lack power_discrete_diagnostic: ",
       paste(cert$cell_id[has_certificate][
         is.na(cert$power_discrete_diagnostic[has_certificate])], collapse = ", "))
if (!all(is.na(cert$power_discrete_diagnostic[!has_certificate])))
  stop("k = 0 cells unexpectedly carry certificate diagnostics: ",
       paste(cert$cell_id[!has_certificate][
         !is.na(cert$power_discrete_diagnostic[!has_certificate])], collapse = ", "))

design_cols <- c("best_mu_prior_tuned", "best_N_init", "best_tp")
check <- merge(cert[, c("cell_id", design_cols)], ap[, c("cell_id", design_cols)],
               by = "cell_id", suffixes = c("_cert", "_main"))
if (nrow(check) != nrow(ap))
  stop("Certification file and main results do not cover the same cells")
for (col in design_cols) {
  if (!isTRUE(all.equal(check[[paste0(col, "_cert")]], check[[paste0(col, "_main")]])))
    stop("Certification file was produced from different designs: ", col,
         " disagrees with the main results")
}

NO_CERT_LABEL <- "no certificate required"
# One caption for the whole k = 0 row instead of nine copies: the text is wider
# than a tile, so it is placed in the middle column and the remaining k = 0
# tiles are left blank.
NO_CERT_LABEL_AT <- sort(unique(cert$prior_ess_2))[
  ceiling(length(unique(cert$prior_ess_2)) / 2)]

label_or_no_cert <- function(values, has_certificate, prior_ess_2) {
  ifelse(has_certificate, tile_labels(values),
         ifelse(prior_ess_2 == NO_CERT_LABEL_AT, NO_CERT_LABEL, ""))
}

cert <- cert |>
  mutate(
    k_factor = factor(k, levels = sort(unique(k))),
    prior_ess_2 = as.integer(prior_ess_2),
    # Positive = power given up by certification. A cell can come out negative
    # where the certified critical value falls below the discrete one.
    # NA on the k = 0 row: neither arm of the difference exists there.
    power_loss = power_discrete_diagnostic - final_min_power,
    three_point_label = label_or_no_cert(power_discrete_diagnostic,
                                         has_certificate, prior_ess_2),
    power_loss_label = label_or_no_cert(power_loss,
                                        has_certificate, prior_ess_2)
  )

p_three_point <- metric_heatmap(
  cert, "power_discrete_diagnostic",
  title = "AP Test power under the three-point rule",
  legend = "power", label_col = "three_point_label"
)
p_loss <- metric_heatmap(
  cert, "power_loss",
  title = "Power given up by the Lipschitz certificate",
  legend = "power loss", midpoint = 0, label_col = "power_loss_label"
)
p_cert <- p_three_point + p_loss + plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = 20, face = "bold"))

save_plot(p_cert, "paper_heatmaps_certificate_power_cost", out_dir, width = 18, height = 7)

# Tile values of all three figures in one table, for independent checks and for
# the numbers quoted in the text.
heatmap_values <- wide |>
  select(-k_factor) |>
  left_join(cert |> transmute(cell_id, k, prior_ess_2, power_discrete_diagnostic, power_loss),
            by = c("cell_id", "k", "prior_ess_2"), relationship = "one-to-one")
write.csv(heatmap_values, file.path(out_dir, "paper_heatmaps_values.csv"), row.names = FALSE)

message("Paper plots written to: ", normalizePath(out_dir))
