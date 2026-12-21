#!/usr/bin/env Rscript

## ========================== SETTINGS (ALL_CAPS) ============================
K                  <- 0.1
ESS2               <- 2
SEED               <- 1
NUM_TRIALS         <- 50000
JULIA_NUM_WORKERS  <- "8"
OUT_PDF            <- NULL
PDF_WIDTH          <- 12
PDF_HEIGHT         <- 6.5
RECOMPUTE          <- FALSE
## ===========================================================================

`%||%` <- function(a, b) if (is.null(a)) b else a

this_file <- (function() {
  args <- commandArgs(FALSE)
  hit <- grep("^--file=", args, value = TRUE)
  if (length(hit)) return(normalizePath(sub("^--file=", "", hit[1])))
  if (!is.null(sys.frame(1)$ofile)) return(normalizePath(sys.frame(1)$ofile))
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      tryCatch(rstudioapi::isAvailable(), error = function(e) FALSE)) {
    path <- tryCatch(rstudioapi::getSourceEditorContext()$path,
                     error = function(e) "")
    if (nzchar(path)) return(normalizePath(path))
  }
  # Walk up from getwd(), at each level also trying code/... and */code/... below it.
  rel <- "supplementary/ap_pstar_distribution_plot/analyze"
  for (d in local({ v <- character(0); d <- normalizePath(getwd(), mustWork = FALSE)
    repeat { v <- c(v, d); up <- dirname(d); if (up == d) break; d <- up }; v }))
    for (s in c(".", rel, file.path("code", rel), file.path("*", "code", rel)))
      for (cand in Sys.glob(file.path(d, s, "ap_pstar_distribution_plot.R")))
        return(normalizePath(cand))
  stop("cannot locate ap_pstar_distribution_plot.R from ", getwd())
})()

HERE        <- dirname(this_file)
PROJECT_DIR <- dirname(HERE)
RENDER_JL   <- file.path(PROJECT_DIR, "experiments", "render_pstar.jl")
PLOT_FUN    <- file.path(PROJECT_DIR, "functions", "pstar_plot.R")
# The raw p* sample is a cache: it is written to results/generated/ and reused
# from there unless RECOMPUTE is TRUE. It is not shipped (~12 MB), so the first
# run recomputes it (or slurm/ap_pstar_distribution_plot.sh does). The figure
# goes to plots/, the summary of the sample to results/generated/<stem>_summary.csv.
RESULTS_DIR <- file.path(PROJECT_DIR, "results", "generated")
PLOTS_DIR   <- file.path(PROJECT_DIR, "plots")
JULIA_BIN   <- {
  julia <- Sys.which("julia")
  if (nzchar(julia)) unname(julia) else path.expand("~/.juliaup/bin/julia")
}

dir.create(RESULTS_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(PLOTS_DIR, recursive = TRUE, showWarnings = FALSE)
stem <- sprintf("ap_pstar_k%.1f_ess%d_nt%d_seed%d",
                K, as.integer(ESS2), as.integer(NUM_TRIALS), as.integer(SEED))
out_csv <- file.path(RESULTS_DIR, paste0(stem, ".csv"))
out_pdf <- OUT_PDF %||% file.path(PLOTS_DIR, paste0(stem, ".pdf"))

if (isTRUE(RECOMPUTE) || !file.exists(out_csv)) {
  message("[1/2] Simulating the AP allocation distributions …")
  args <- c(
    shQuote(RENDER_JL),
    format(K, nsmall = 1),
    as.character(as.integer(ESS2)),
    shQuote(out_csv),
    as.character(as.integer(SEED)),
    as.character(as.integer(NUM_TRIALS))
  )
  output <- system2(
    JULIA_BIN,
    args = args,
    env = c("LD_LIBRARY_PATH=",
            paste0("JULIA_NUM_WORKERS=", JULIA_NUM_WORKERS)),
    stdout = TRUE,
    stderr = TRUE
  )
  status <- attr(output, "status")
  if ((!is.null(status) && status != 0) || !file.exists(out_csv)) {
    stop("Julia call failed (exit ", status %||% "?", "):\n",
         paste(tail(output, 40), collapse = "\n"))
  }
} else {
  message("[1/2] Using existing raw data: ", out_csv)
}

source(PLOT_FUN)
df <- read.csv(out_csv, stringsAsFactors = FALSE)
p <- make_ap_pstar_plot(df, k = K, ess2 = ESS2)

# Share of trials with p* < 0.5 (fewer than half of the patients on the superior
# arm), per scenario and pooled over the three scenarios as in the plot subtitle.
summarise_pstar <- function(d, scenario) {
  data.frame(scenario = scenario, n_trials = nrow(d), mean_p_star = mean(d$p_star),
             share_below_half = mean(d$p_star < 0.5),
             reference_p_star = unique(d$reference_p_star))
}
summary_df <- rbind(
  do.call(rbind, lapply(split(df, factor(df$scenario, levels = unique(df$scenario))),
                        function(d) summarise_pstar(d, d$scenario[1]))),
  summarise_pstar(df, "pooled"))
out_summary <- file.path(RESULTS_DIR, paste0(stem, "_summary.csv"))
write.csv(summary_df, out_summary, row.names = FALSE)
print(summary_df, row.names = FALSE)

message("[2/2] Exporting PDF: ", out_pdf)
ggplot2::ggsave(out_pdf, p, width = PDF_WIDTH, height = PDF_HEIGHT,
                units = "in", device = grDevices::cairo_pdf)
if (interactive()) print(p)
message("Done: ", normalizePath(out_pdf))
