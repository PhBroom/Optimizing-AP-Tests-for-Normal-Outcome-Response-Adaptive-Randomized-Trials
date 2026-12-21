# alpha_inflation_misspec_analyze.R
#
# Loads alpha_inflation_misspec.csv (produced by
# experiments/alpha_inflation_misspec.jl) and renders a publication-style
# LaTeX table (booktabs) of type I error and power for the AP test and the
# randomization test (written to ../tables/alpha_inflation_misspec_table.tex),
# restricted to every second shift of the k = -1:0.1:1 grid (u in the paper),
# i.e. k = -1.0, -0.8, ..., 0.8, 1.0.
#
# Usage:
#   cd .../alpha_inflation_misspec
#   Rscript analyze/alpha_inflation_misspec_analyze.R

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
})

# --- Resolve paths robustly (Rscript / source() / RStudio Run) -------------
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  m <- grep("^--file=", args)
  if (length(m) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", args[m]))))
  }
  frames <- sys.frames()
  for (f in frames) {
    if (!is.null(f$ofile)) {
      return(dirname(normalizePath(f$ofile)))
    }
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path,
                  error = function(e) "")
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  # Shift+Enter in VS Code sets none of the markers above: walk up from
  # getwd(), at each level also trying code/<rel> and */code/<rel>.
  rel <- "supplementary/alpha_inflation_misspec/analyze"
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel)))
      for (cand in Sys.glob(file.path(d, s)))
        if (file.exists(file.path(cand, "alpha_inflation_misspec_analyze.R"))) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) return(NULL)
    d <- up
  }
}

script_dir <- get_script_dir()
if (is.null(script_dir)) script_dir <- getwd()

csv_path <- normalizePath(file.path(script_dir, "..", "results", "delivered",
                                     "alpha_inflation_misspec.csv"))

# --- Simulation parameters (must match experiments/alpha_inflation_misspec.jl)
# Paper notation: sigma, T=Tsize, ESS_0=PRIOR_ESS_2 (control),
# ESS_1=PRIOR_ESS_1 (treatment), m_{0,1}=TREATMENT_SHIFT, N_init, c=tp, alpha.
TRUE_SIGMA  <- 0.9
TSIZE       <- 140
ESS_0       <- 10
ESS_1       <- 2
M01         <- 0
N_INIT      <- 4
C_TP        <- 1
ALPHA_LEVEL <- 0.025

# --- Load & restrict to every second scenario (k = -1:0.2:1) ---------------
cat("Reading CSV:", csv_path, "\n")
df <- read_csv(csv_path, show_col_types = FALSE)

k_keep <- seq(-1, 1, by = 0.2)
tbl <- df %>%
  filter(sapply(k, function(x) any(abs(x - k_keep) < 1e-9))) %>%
  arrange(k)

fmt <- function(x) sprintf("%.4f", x)

# --- Build LaTeX (booktabs) -------------------------------------------------
caption <- sprintf(
  paste0("Observed type I error and power of the AP and randomization tests ",
         "when both true arm means are shifted by $u\\sigma$ from the ",
         "calibration null ($\\sigma = %s$, $T = %d$, $ESS_0 = %d$, ",
         "$ESS_1 = %d$, $m_{0,1} = %d$, $N_{init} = %d$, $c = %d$, ",
         "$\\alpha = %s$)."),
  format(TRUE_SIGMA), TSIZE, ESS_0, ESS_1, M01, N_INIT, C_TP,
  format(ALPHA_LEVEL)
)

body_rows <- sprintf(
  "%s & %s & %s & %s & %s \\\\",
  sprintf("%.1f", tbl$k),
  fmt(tbl$alpha_AP), fmt(tbl$power_AP),
  fmt(tbl$alpha_randomization_test), fmt(tbl$power_randomization_test)
)

latex_lines <- c(
  "\\begin{table}[h]",
  "\\centering",
  sprintf("\\caption{%s}", caption),
  "\\label{tab:alpha-inflation-misspec}",
  "\\begin{tabular}{lrrrr}",
  "\\toprule",
  " & \\multicolumn{2}{c}{AP test} & \\multicolumn{2}{c}{Randomization test} \\\\",
  "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
  "$u$ & Type I error & Power & Type I error & Power \\\\",
  "\\midrule",
  body_rows,
  "\\bottomrule",
  "\\end{tabular}",
  "\\end{table}"
)

cat("\n--- LaTeX table (requires \\usepackage{booktabs}) ---\n")
cat(paste(latex_lines, collapse = "\n"), "\n")

out_dir <- file.path(script_dir, "..", "tables")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
out_tex <- file.path(out_dir, "alpha_inflation_misspec_table.tex")
writeLines(latex_lines, out_tex)
cat("Saved:", normalizePath(out_tex), "\n")
