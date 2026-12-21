# plot_gl_vs_ws_by_ess.R
#
# Reads results_gl_vs_ws_by_ess.csv (long format with columns ESS,
# Variance_Regime, Method, Max_Error, RMS_Error, Time_us) and produces a
# 2x3 facet ggplot (Fig. S1): top row Max_Error, bottom row Time_us, both
# against the prior ESS of each arm, one column per variance regime.
#
# Usage:
#   cd code/supplementary/ws_approximation_benchmarks
#   Rscript analyze/plot_gl_vs_ws_by_ess.R

suppressPackageStartupMessages({
  library(ggplot2)
  library(readr)
  library(dplyr)
  library(tidyr)
})

# --- Resolve paths robustly (Rscript / source() / RStudio Run / Ctrl+Enter) -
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
  rel <- "supplementary/ws_approximation_benchmarks/analyze"
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel)))
      for (cand in Sys.glob(file.path(d, s)))
        if (file.exists(file.path(cand, "plot_gl_vs_ws_by_ess.R"))) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) return(NULL)
    d <- up
  }
}

resolve_csv <- function() {
  candidates <- character()
  sd <- get_script_dir()
  # The shipped production run is in results/delivered/. A re-run of the
  # benchmark lands in results/generated/ and is used only if delivered is gone.
  if (!is.null(sd)) {
    candidates <- c(
      candidates,
      file.path(sd, "..", "results", "delivered", "results_gl_vs_ws_by_ess.csv"),
      file.path(sd, "..", "results", "generated", "results_gl_vs_ws_by_ess.csv"))
  }
  candidates <- c(
    candidates,
    file.path(getwd(), "../results/delivered/results_gl_vs_ws_by_ess.csv"),
    file.path(getwd(), "results_gl_vs_ws_by_ess.csv")
  )
  for (p in candidates) {
    if (file.exists(p)) return(normalizePath(p))
  }
  stop(
    "CSV 'results_gl_vs_ws_by_ess.csv' not found. ",
    "Set the working directory to the repo root or the experiments/ folder. ",
    "Searched paths:\n  ",
    paste(candidates, collapse = "\n  ")
  )
}

csv_path <- resolve_csv()
# Figure -> plots/, derived summary table -> analyze/tables/, both siblings of
# the topic root rather than of the input CSV.
topic_dir  <- normalizePath(file.path(dirname(csv_path), "..", ".."), mustWork = TRUE)
plots_dir  <- file.path(topic_dir, "plots")
tables_dir <- file.path(topic_dir, "analyze", "tables")
dir.create(plots_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(plots_dir, "plot_gl_vs_ws_by_ess.pdf")
cat("Reading CSV:", csv_path, "\n")

# --- Load data and reshape to long form for faceting -----------------------
df <- read_csv(csv_path, show_col_types = FALSE) %>%
  distinct(ESS, Variance_Regime, Method, .keep_all = TRUE)

method_levels <- c("Welch-Satterthwaite", "GL n=4", "GL n=16", "GL n=32")
regime_levels <- c("equal", "ref_smaller", "ref_larger")
# Arm 2 of the benchmark is the control arm 0 of the supplement.
regime_labels <- c(
  equal       = "paste('Equal variances (', sigma[list(true, 0)]^2 == 0.81, ')')",
  ref_smaller = "paste('Smaller control variance (', sigma[list(true, 0)]^2 == 0.2025, ')')",
  ref_larger  = "paste('Larger control variance (', sigma[list(true, 0)]^2 == 3.24, ')')"
)

df_long <- df %>%
  mutate(
    Method          = factor(Method, levels = method_levels),
    Variance_Regime = factor(Variance_Regime, levels = regime_levels)
  ) %>%
  pivot_longer(
    cols      = c(Max_Error, Time_us),
    names_to  = "Metric",
    values_to = "Value"
  ) %>%
  mutate(
    Metric = recode_factor(
      Metric,
      Max_Error = "Maximum absolute error",
      Time_us   = "Median runtime (µs)"
    ),
    Value = pmax(Value, 1e-16)  # log axis cannot handle zeros
  )

method_colors <- c(
  "Welch-Satterthwaite" = "#D62728",
  "GL n=4"              = "#FF7F0E",
  "GL n=16"             = "#2CA02C",
  "GL n=32"             = "#1F77B4"
)

p <- ggplot(df_long, aes(x = ESS, y = Value, color = Method)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 1.4, alpha = 0.55) +
  facet_grid(
    Metric ~ Variance_Regime,
    scales   = "free_y",
    labeller = labeller(Variance_Regime = as_labeller(regime_labels,
                                                      default = label_parsed))
  ) +
  scale_y_log10() +
  scale_color_manual(values = method_colors) +
  labs(
    x     = "Prior ESS (each arm)",
    y     = NULL,
    color = "Method"
  ) +
  theme_bw(base_size = 22) +
  theme(
    legend.position  = "bottom",
    axis.title       = element_text(size = 26),
    axis.title.x     = element_text(size = 26, margin = margin(t = 12)),
    axis.text        = element_text(size = 20),
    legend.title     = element_text(size = 24, face = "bold"),
    legend.text      = element_text(size = 22),
    strip.background = element_rect(fill = "grey92"),
    strip.text       = element_text(face = "bold", size = 22)
  )

p

ggsave(out_path, p, width = 19, height = 16, device = cairo_pdf)
cat("Plot saved:", normalizePath(out_path), "\n")

# --- Summary: runtime and accuracy vs. Welch-Satterthwaite ----------------
ws_ref <- df %>%
  filter(Method == "Welch-Satterthwaite") %>%
  select(ESS, Variance_Regime,
         WS_Time_us = Time_us, WS_Max_Error = Max_Error)

speedup_df <- df %>%
  inner_join(ws_ref, by = c("ESS", "Variance_Regime")) %>%
  mutate(Speedup_vs_WS = Time_us / WS_Time_us)

summary_tbl <- speedup_df %>%
  group_by(Method) %>%
  summarise(
    Median_Time_us       = median(Time_us),
    Mean_Time_us         = mean(Time_us),
    Median_Max_Error     = median(Max_Error),
    Mean_Max_Error       = mean(Max_Error),
    Mean_Speedup_vs_WS   = mean(Speedup_vs_WS),
    Median_Speedup_vs_WS = median(Speedup_vs_WS),
    .groups = "drop"
  ) %>%
  arrange(factor(Method, levels = method_levels))

cat("\n--- Runtime & accuracy summary (aggregated over all ESS and regimes) ---\n")
summary_pretty <- summary_tbl %>%
  mutate(
    Median_Time_us       = sprintf("%.2f", Median_Time_us),
    Mean_Time_us         = sprintf("%.2f", Mean_Time_us),
    Median_Max_Error     = formatC(Median_Max_Error, format = "e", digits = 2),
    Mean_Max_Error       = formatC(Mean_Max_Error,   format = "e", digits = 2),
    Mean_Speedup_vs_WS   = sprintf("%.2fx", Mean_Speedup_vs_WS),
    Median_Speedup_vs_WS = sprintf("%.2fx", Median_Speedup_vs_WS)
  )
print(as.data.frame(summary_pretty), row.names = FALSE)

# Headline: speedup AND error ratio of each GL method vs. WS
ws_mean_err <- summary_tbl %>%
  filter(Method == "Welch-Satterthwaite") %>%
  pull(Mean_Max_Error)

speedup_tbl <- summary_tbl %>%
  filter(Method != "Welch-Satterthwaite") %>%
  transmute(
    Method,
    `Mean Speedup vs WS`     = sprintf("%.1fx", Mean_Speedup_vs_WS),
    `Mean Error Ratio GL/WS` = sprintf(
      "%sx",
      formatC(Mean_Max_Error / ws_mean_err, digits = 3, format = "g")
    )
  )

cat("\nWelch-Satterthwaite vs. GL methods (averaged over all ESS and regimes):\n")
print(as.data.frame(speedup_tbl), row.names = FALSE)
cat(sprintf(
  "Reference: WS mean max error = %.2e (Error Ratio GL/WS > 1 => WS more accurate).\n",
  ws_mean_err
))

summary_path <- file.path(tables_dir, "summary_gl_vs_ws_by_ess.csv")
write_csv(summary_tbl, summary_path)
cat("Summary saved:", normalizePath(summary_path), "\n")

# --- LaTeX table (booktabs) ----------------------------------------------
gl_summary <- summary_tbl %>%
  filter(Method != "Welch-Satterthwaite") %>%
  mutate(
    n         = sub("GL n=", "", Method),
    Speedup   = sprintf("$%.1f\\times$", Mean_Speedup_vs_WS),
    Err_Ratio = sprintf("$%s\\times$",
                        formatC(Mean_Max_Error / ws_mean_err,
                                digits = 3, format = "g"))
  )

ws_err_tex <- {
  parts <- strsplit(formatC(ws_mean_err, format = "e", digits = 2), "e")[[1]]
  sprintf("%s \\cdot 10^{%d}", parts[1], as.integer(parts[2]))
}

latex_lines <- c(
  "\\begin{table}[h]",
  "\\centering",
  sprintf(
    paste0("\\caption{Runtime and accuracy of Gauss-Legendre quadrature ",
           "relative to Welch-Satterthwaite, averaged over all ESS values ",
           "and variance regimes. Reference: WS mean max error $= %s$. ",
           "An error ratio $> 1$ indicates WS is more accurate.}"),
    ws_err_tex
  ),
  "\\label{tab:gl-vs-ws}",
  "\\begin{tabular}{lrr}",
  "\\toprule",
  "Method & Mean speedup vs.\\ WS & Mean error ratio (GL/WS) \\\\",
  "\\midrule",
  sprintf("GL $n=%s$ & %s & %s \\\\",
          gl_summary$n, gl_summary$Speedup, gl_summary$Err_Ratio),
  "\\bottomrule",
  "\\end{tabular}",
  "\\end{table}"
)

cat("\n--- LaTeX table (requires \\usepackage{booktabs}) ---\n")
cat(paste(latex_lines, collapse = "\n"), "\n")

latex_path <- file.path(tables_dir, "summary_gl_vs_ws_by_ess.tex")
writeLines(latex_lines, latex_path)
cat("LaTeX saved:", normalizePath(latex_path), "\n")
