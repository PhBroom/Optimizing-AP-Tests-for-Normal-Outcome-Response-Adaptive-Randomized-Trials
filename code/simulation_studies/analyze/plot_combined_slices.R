# ---- plot_combined_slices.R ----
# Two-panel paper figures from the c study: (a) type I error, (b) power and p*,
# side by side with one legend, as in main.tex Figure combined-typeI-power
# (x = c) and supplement Figure combined-m (x = m_{0,i}).
#
# The panels come from plot_slices_tp_m_n.R itself: its text is evaluated once
# per panel with the parameter lines below substituted, so the figures use
# exactly its data filters, labels and styles (it also saves each panel as
# plot_<type>_<x>.pdf/.png). Output: ../plots/<FIGURE>.pdf
#
# Run: select everything and press Shift+Enter, or Rscript plot_combined_slices.R

library(ggplot2)
library(patchwork)

# ---- Parameters ----
# ALPHA_MAX: upper limit of the type I error axis. The Welch t-test reaches 0.053
# in the rerun, above the slice script's default 0.05.
FIGURES <- list(   # output name -> slice parameters (see plot_slices_tp_m_n.R)
  plot_combined_tp = list(x_axis = "tp", tp_value = 1.0, m_value = 1.125, n_value = 2, ALPHA_MAX = 0.06),
  plot_combined_m  = list(x_axis = "m",  tp_value = 1.0, m_value = 1.125, n_value = 2, ALPHA_MAX = 0.06)
)
WIDTH_IN  <- 20   # the original paper figures are 1440 x 504 pt
HEIGHT_IN <- 7
TEXT_SIZE <- 22   # axis and legend text in the two-panel layout (the panels' own default is 16)
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

# ---- Locate script dir (Rscript, source(), RStudio, Shift+Enter selection) ----
resolves <- function(d) {
  !is.null(d) && length(d) == 1 && !is.na(d) && nzchar(d) &&
    file.exists(file.path(d, "plot_combined_slices.R")) &&
    file.exists(file.path(d, "plot_slices_tp_m_n.R"))
}
get_script_dir <- function() {
  cands <- character(0)
  f <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(f)) cands <- c(cands, dirname(normalizePath(sub("^--file=", "", f[1]))))
  of <- tryCatch(sys.frames()[[1]]$ofile, error = function(e) NULL)
  if (!is.null(of)) cands <- c(cands, dirname(normalizePath(of)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) "")
    if (nzchar(p)) cands <- c(cands, dirname(p))
  }
  cands <- c(cands, SCRIPT_DIR_DEFAULT)
  for (d in cands) if (resolves(d)) return(normalizePath(d))
  # Walk up from getwd(), at each level also trying code/... and */code/... below it.
  suffixes <- c(".", "analyze", "simulation_studies/analyze",
                "code/simulation_studies/analyze", "*/code/simulation_studies/analyze")
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in suffixes) for (cand in Sys.glob(file.path(d, s)))
      if (resolves(cand)) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) break
    d <- up
  }
  stop("Could not locate the analyze/ directory - set SCRIPT_DIR_DEFAULT.")
}
script_dir <- get_script_dir()
slice_lines <- readLines(file.path(script_dir, "plot_slices_tp_m_n.R"))

# Evaluate plot_slices_tp_m_n.R with its parameter lines replaced, returning its plot.
slice_panel <- function(params, plot_type) {
  params$plot_type <- plot_type
  params$SCRIPT_DIR_DEFAULT <- script_dir
  lines <- slice_lines
  for (name in names(params)) {
    hit <- grep(paste0("^", name, "\\s*<-"), lines)
    if (length(hit) != 1) stop("parameter line not found exactly once: ", name)
    lines[hit] <- paste(name, "<-", deparse(params[[name]]))
  }
  env <- new.env(parent = globalenv())
  eval(parse(text = lines), envir = env)
  get("plot_result", envir = env)
}

plot_dir <- normalizePath(file.path(script_dir, "..", "plots"), mustWork = FALSE)
dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)
for (figure in names(FIGURES)) {
  params <- FIGURES[[figure]]
  p_alpha <- slice_panel(params, "alpha") + guides(color = "none")
  p_power <- slice_panel(params, "power")
  combined <- (p_alpha | p_power) +
    plot_layout(guides = "collect") +
    plot_annotation(tag_levels = "a") &
    theme(legend.position = "bottom", aspect.ratio = NULL,
          axis.text = element_text(size = TEXT_SIZE), axis.title = element_text(size = TEXT_SIZE + 2),
          legend.text = element_text(size = TEXT_SIZE), plot.tag = element_text(size = TEXT_SIZE + 6, face = "bold"))
  out_pdf <- file.path(plot_dir, paste0(figure, ".pdf"))
  ggsave(out_pdf, combined, width = WIDTH_IN, height = HEIGHT_IN, units = "in", device = "pdf")
  cat("Saved:", out_pdf, "\n")
}
