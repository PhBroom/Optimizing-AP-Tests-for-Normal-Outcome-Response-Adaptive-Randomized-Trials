# Plots of the fixed-q certificate validation: CERT distribution and the
# running false-certification rate. Reads certifications.csv and summary.csv
# (written by analyze/analyze_results.jl) from results/delivered/ by
# default, or from --results-dir=<dir> with Rscript. Writes plots/ (or
# --plots-dir=<dir>).

suppressPackageStartupMessages(library(ggplot2))

# ── Locate this script's directory (Shift+Enter, source(), Rscript) ───────────
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

resolves <- function(dir) {
  is.character(dir) && length(dir) == 1 && !is.na(dir) && nzchar(dir) &&
    dir.exists(dir) && file.exists(file.path(dir, "plot_results.R")) &&
    file.exists(file.path(dir, "analyze_results.jl"))
}

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    cand <- dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE))
    if (resolves(cand)) return(cand)
  }
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- sys.frame(i)$ofile
    if (is.character(ofile) && length(ofile) == 1 && nzchar(ofile)) {
      cand <- dirname(normalizePath(ofile, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    path <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) NULL)
    if (is.character(path) && length(path) == 1 && nzchar(path)) {
      cand <- dirname(normalizePath(path, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
  if (resolves(SCRIPT_DIR_DEFAULT)) return(normalizePath(SCRIPT_DIR_DEFAULT))
  rel <- "supplementary/fixed_q_certificate_validation/analyze"
  suffixes <- c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel))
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
  stop("cannot locate the script directory; set SCRIPT_DIR_DEFAULT at the top ",
       "of this script. Working directory: ", getwd(), call. = FALSE)
}
base_dir <- normalizePath(file.path(get_script_dir(), ".."))

results_dir <- file.path(base_dir, "results", "delivered")
plots_dir <- file.path(base_dir, "plots")
# Rscript arguments: --results-dir <dir> / --results-dir=<dir>, same for
# --plots-dir. Anything else is an error.
if (!interactive()) {
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1
  while (i <= length(args)) {
    key <- sub("=.*$", "", args[i])
    if (!key %in% c("--results-dir", "--plots-dir")) stop("unknown argument: ", args[i])
    if (grepl("=", args[i])) {
      value <- sub("^[^=]*=", "", args[i]); i <- i + 1
    } else {
      if (i == length(args)) stop("missing value after ", key)
      value <- args[i + 1]; i <- i + 2
    }
    if (key == "--results-dir") results_dir <- value else plots_dir <- value
  }
}
dir.create(plots_dir, recursive = TRUE, showWarnings = FALSE)

cert <- read.csv(file.path(results_dir, "certifications.csv"))
summary <- read.csv(file.path(results_dir, "summary.csv"))
stopifnot(nrow(cert) > 0, nrow(summary) == 1)
parse_bool <- function(values, name) {
  normalized <- tolower(trimws(as.character(values)))
  if (any(!normalized %in% c("true", "false"))) {
    stop(sprintf("column %s contains invalid Boolean values", name))
  }
  normalized == "true"
}
cert$cert_pass <- parse_bool(cert$cert_pass, "cert_pass")
cert$confirmed_false_certification <- parse_bool(
  cert$confirmed_false_certification, "confirmed_false_certification"
)

save_both <- function(plot, stem, width = 7, height = 4.5) {
  ggsave(file.path(plots_dir, paste0(stem, ".pdf")), plot,
         width = width, height = height)
  ggsave(file.path(plots_dir, paste0(stem, ".png")), plot,
         width = width, height = height, dpi = 220)
}

alpha_target <- summary$alpha_target[[1]]
p_cert <- ggplot(cert, aes(x = CERT)) +
  geom_histogram(bins = 30, fill = "#4472C4", color = "white") +
  geom_vline(xintercept = alpha_target, linetype = "dashed", color = "#C00000") +
  labs(x = "Certificate upper bound (CERT)", y = "Repetitions") +
  theme_minimal(base_size = 12)
save_both(p_cert, "certificate_distribution")

cert <- cert[order(cert$repetition), ]
cert$completed_repetitions <- seq_len(nrow(cert))
cert$running_false_rate <- cumsum(cert$confirmed_false_certification) /
  cert$completed_repetitions
p_running <- ggplot(cert, aes(x = completed_repetitions, y = running_false_rate)) +
  geom_line(color = "#4472C4", linewidth = 0.8) +
  geom_hline(yintercept = summary$lipschitz_delta[[1]],
             linetype = "dashed", color = "#C00000") +
  coord_cartesian(ylim = c(0, max(0.03, cert$running_false_rate * 1.15))) +
  labs(x = "Completed certificate repetitions",
       y = "Cumulative false-certificate rate") +
  theme_minimal(base_size = 12)
save_both(p_running, "running_false_certificate_rate")

cat(sprintf("Wrote plots to %s\n", plots_dir))

