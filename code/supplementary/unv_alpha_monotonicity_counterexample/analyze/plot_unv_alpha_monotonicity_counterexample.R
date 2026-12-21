# plot_unv_alpha_monotonicity_counterexample.R
#
# Supplement figure: reads results/delivered/unv_alpha_monotonicity_counterexample.csv
# (columns u, center, alpha) from experiments/unv_alpha_monotonicity_counterexample.jl
# and plots alpha(u) of the AP test under unknown variance with prior ESS_1 = 2
# (treatment) and ESS_0 = 3 (control). The curve is unimodal with an interior
# maximum, a counterexample to monotonicity of alpha in the shift u.
#
# Runnable both in RStudio (source) and from the command line:
#   Rscript plot_unv_alpha_monotonicity_counterexample.R

suppressPackageStartupMessages({
  library(ggplot2)
  library(readr)
  library(dplyr)
})

NOMINAL_ALPHA <- 0.025
ESS_1         <- 2   # treatment-arm prior ESS (paper notation: subscript 1)
ESS_0         <- 3   # control-arm prior ESS   (paper notation: subscript 0)
TRUE_SIGMA    <- 0.9

# ── Locate this script's directory (works in RStudio, source(), Rscript) ──────
# Falls back through several strategies because "Run Selection" in some
# editors (e.g. VS Code's R extension) sets none of the usual markers (no
# `--file=` arg, no sys.frames() ofile, rstudioapi unavailable or wrong IDE).
# Then getwd() alone may not be this script's folder, so repo-relative
# candidate paths are tried as a last resort.
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0)
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  if (!is.null(sys.frames()[[1]]$ofile))
    return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) "")
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  # Shift+Enter in VS Code sets none of the markers above: walk up from
  # getwd(), at each level also trying code/<rel> and */code/<rel>.
  rel <- "supplementary/unv_alpha_monotonicity_counterexample/analyze"
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel)))
      for (cand in Sys.glob(file.path(d, s)))
        if (file.exists(file.path(cand, "plot_unv_alpha_monotonicity_counterexample.R"))) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) return(NULL)
    d <- up
  }
}

resolve_csv <- function() {
  csv_name <- "unv_alpha_monotonicity_counterexample.csv"
  sd <- get_script_dir()
  candidates <- character()
  # The shipped production run lives in results/delivered/. A re-run of the
  # experiment lands in results/generated/ and is picked up only if the
  # delivered file is absent.
  if (!is.null(sd)) candidates <- c(
    candidates,
    file.path(sd, "..", "results", "delivered", csv_name),
    file.path(sd, "..", "results", "generated", csv_name)
  )
  candidates <- c(
    candidates,
    file.path(getwd(), "results", "delivered", csv_name),
    file.path(getwd(), "..", "results", "delivered", csv_name),
    file.path(getwd(),
              "supplementary/unv_alpha_monotonicity_counterexample/results/delivered",
              csv_name),
    file.path(getwd(), csv_name)
  )
  for (p in candidates) if (file.exists(p)) return(normalizePath(p))
  stop(
    "CSV '", csv_name, "' not found. Tried:\n",
    paste("  -", candidates, collapse = "\n"),
    "\nSet the working directory to this script's analyze/ folder, or to the repo root."
  )
}

csv_path   <- resolve_csv()
# Figures go to the topic's plots/ folder, never next to the input CSV.
plots_dir  <- normalizePath(file.path(dirname(csv_path), "..", "..", "plots"),
                            mustWork = FALSE)
dir.create(plots_dir, recursive = TRUE, showWarnings = FALSE)

df <- read_csv(csv_path, show_col_types = FALSE)
if (!"u" %in% names(df)) {
  stop("Loaded CSV has no 'u' column (found: ", paste(names(df), collapse = ", "),
       "). Loaded from: ", csv_path,
       ". This likely means a stale/older CSV (with column 'k') is being read -- ",
       "rerun experiments/unv_alpha_monotonicity_counterexample.jl to regenerate it.")
}

imax  <- which.max(df$alpha)
u_max <- df$u[imax]
a_max <- df$alpha[imax]

col_curve <- "#1E88E5"
col_max   <- "#E91E63"
col_ref   <- "#52514E"

# Axis and legend text use Unicode characters (α, subscripts ₀ and ₁) instead
# of plotmath expression() labels. With the ragg/systemfonts text shaper of the
# server, rotated plotmath expressions render with overlapping glyphs, plain
# Unicode strings shape and rotate correctly.
alpha_u   <- "α(u)"
ess1_lab  <- "ESS₁"
ess0_lab  <- "ESS₀"

theme_base <- theme_bw() +
  theme(
    panel.grid.major = element_line(color = "grey90"),
    panel.grid.minor = element_line(color = "grey95"),
    aspect.ratio      = 0.55,
    axis.title.x      = element_text(size = 20, margin = margin(t = 10)),
    axis.title.y      = element_text(size = 20, margin = margin(r = 10)),
    axis.text         = element_text(size = 17),
    legend.text       = element_text(size = 16),
    legend.title      = element_blank(),
    legend.position   = "bottom",
    plot.title        = element_text(hjust = 0.5, size = 18),
    plot.subtitle     = element_text(hjust = 0.5, size = 14, color = col_ref),
    plot.caption      = element_text(hjust = 0, size = 10.5, color = col_ref,
                                      margin = margin(t = 12)),
    plot.caption.position = "plot"
  )

curve_label <- sprintf("%s, MC (20k trials)", alpha_u)
max_label   <- sprintf("Maximum %.3f at u=%.1f", a_max, u_max)


p <- ggplot(df, aes(x = u, y = alpha)) +
  geom_hline(yintercept = NOMINAL_ALPHA, linetype = "dashed", color = col_ref) +
  geom_vline(xintercept = 0, linetype = "dotted", color = col_ref) +
  geom_line(aes(color = curve_label), linewidth = 1) +
  geom_point(aes(color = curve_label), size = 1.3) +
  geom_point(data = df[imax, ],
             aes(x = u, y = alpha, shape = max_label),
             color = col_max, size = 4, inherit.aes = FALSE) +
  scale_color_manual(values = setNames(col_curve, curve_label)) +
  scale_shape_manual(values = setNames(18, max_label)) +
  labs(
    x        = "u (shift, in units of σ)",
    y        = alpha_u,
    title    = "Unknown-Variance AP-Test: α(u) is unimodal",
    subtitle = sprintf("Prior ESS: %s = %d, %s = %d",
                        ess1_lab, ESS_1, ess0_lab, ESS_0)
  ) +
  theme_base
p


out_pdf <- file.path(plots_dir, "unv_alpha_monotonicity_counterexample.pdf")

ggsave(out_pdf, plot = p, width = 9, height = 7.1, units = "in", device = cairo_pdf)

cat(sprintf("Maximum alpha=%.4f at u=%.1f (alpha(0)=%.4f, nominal=%.3f)\n",
            a_max, u_max, df$alpha[which.min(abs(df$u))], NOMINAL_ALPHA))
cat("Saved:", out_pdf, "\n")
