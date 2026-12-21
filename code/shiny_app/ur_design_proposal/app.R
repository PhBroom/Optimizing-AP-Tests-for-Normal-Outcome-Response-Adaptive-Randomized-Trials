################################################################################
# app.R: main version of the app in the corporate design of
#          Universität Regensburg · Fakultät für Informatik und Data Science
#
# Standalone, fully functional main version (Julia and CSV backed output). The
# interface and the comments are English, except the official names
# "Universität Regensburg" and "Fakultät für Informatik und Data Science".
#
# ARCHITECTURE
#   The complete logic (data loading, server, tab UIs, and plot helpers such as
#   make_plotly_power_ens) lives in this one file. The Julia renderers it calls
#   are in ../experiments/.
#
# RUN, either way:
#   - in the editor: select everything (Ctrl+A) and send it to the R console
#     (Ctrl+Enter / Shift+Enter). The last line starts the app.
#   - from the directory shiny_app/:
#     Rscript -e 'shiny::runApp("ur_design_proposal", launch.browser=TRUE)'
# How the app finds its files is described at CODE_ROOT below.
#
# CORPORATE DESIGN (from the faculty website)
#   - FIDS corporate color (red): #da3c43 (bar in header and footer, logo fill)
#   - UR blue (structure):    #174872   (dominant UR web color, headings)
#   - Font:                  Inter (system fallback)
#   - Logos:                 www/logo-fids-header.svg, www/logo-ur-seal.svg
#
# Series colours (#1f78b4 AP, #d95f02 randomization t-test, #1b9e77 Welch,
#   #e7298a p*) are unchanged: colour-blind safe and as in the paper figures.
################################################################################

# ---- Packages ----
library(shiny)
library(dplyr)
library(readr)
library(stringr)
library(plotly)
library(bslib)

`%||%` <- function(a, b) if (is.null(a)) b else a

################################################################################
# ── Corporate design (theme, CSS, header, footer, logos) ─────────────────────────
################################################################################

# ── bs_theme: Bootstrap 5 in UR/FIDS colours ───────────────────────────────────
ur_theme <- bs_theme(
  version          = 5,
  bg               = "#ffffff",
  fg               = "#1c2733",
  primary          = "#da3c43",   # FIDS-Rot
  secondary        = "#174872",   # UR-Blau
  info             = "#174872",
  success          = "#1b9e77",
  warning          = "#d95f02",
  danger           = "#bf002a",
  "border-radius"  = "0.6rem",
  "enable-shadows" = TRUE
)

# ── CSS finishing touches ───────────────────────────────────────────────────────────
ur_css <- "
:root{
  --fids-red:      #da3c43;
  --fids-red-dark: #bf002a;
  --fids-red-soft: #fbe9ea;
  --ur-blue:       #174872;
  --ur-blue-soft:  #e0e7f4;
  --ink:           #1c2733;
  --muted:         #5a6673;
  --line:          #e4e7ec;
  --surface:       #ffffff;
  --bg:            #f4f6f8;
}

body{
  font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  background:var(--bg);
  color:var(--ink);
}
.container-fluid{ max-width:1500px; }

/* Signature: narrow red color bar at the top */
.ur-topbar{ height:10px; width:100%; background:var(--fids-red); }

/* Header area */
.ur-header{
  display:flex; align-items:center; gap:26px; flex-wrap:wrap;
  background:var(--surface);
  border:1px solid var(--line); border-top:none;
  border-radius:0 0 16px 16px;
  padding:18px 28px 20px 28px;
  margin:0 0 22px 0;
  box-shadow:0 6px 20px rgba(23,72,114,.07);
}
.ur-header__logo{ height:64px; width:auto; max-width:100%; display:block; flex:0 0 auto; }
.ur-header__uni{ display:flex; align-items:center; gap:11px; flex:0 0 auto; }
.ur-header__seal{ height:64px; width:auto; display:block; flex:0 0 auto; }
.ur-header__uni-name{
  font-weight:700; color:var(--ur-blue); font-size:.92rem; line-height:1.25; white-space:nowrap;
}
.ur-header__rule{ align-self:stretch; width:1px; background:var(--line); margin:2px 0; }
.ur-header__titles{ flex:1 1 320px; min-width:280px; }
.ur-header__titles h1{
  font-size:1.55rem; font-weight:800; letter-spacing:.2px;
  color:var(--ur-blue); margin:0 0 4px 0; line-height:1.15;
}
.ur-header__titles h1 .accent{ color:var(--fids-red); }
.ur-header__subtitle{ color:var(--muted); font-size:.95rem; margin:0 0 8px 0; }

/* Tabs */
.nav-tabs{ border-bottom:2px solid var(--line); gap:4px; margin-bottom:18px; }
.nav-tabs .nav-link{
  color:var(--muted); font-weight:600; border:none; border-radius:9px 9px 0 0; padding:10px 20px;
}
.nav-tabs .nav-link i{ margin-right:7px; }
.nav-tabs .nav-link:hover{ color:var(--fids-red); background:var(--fids-red-soft); }
.nav-tabs .nav-link.active{
  color:var(--ur-blue); background:var(--surface); box-shadow:inset 0 -3px 0 var(--fids-red);
}

/* Cards */
.well, .sidebar,
.html-widget-output, .shiny-image-output, .plotly.html-widget, .shiny-plot-output{
  background:var(--surface) !important;
  border:1px solid var(--line) !important;
  border-radius:13px !important;
  box-shadow:0 2px 12px rgba(23,72,114,.05) !important;
}
.well, .sidebar{ padding:16px 18px !important; }
.html-widget-output, .shiny-image-output, .plotly.html-widget{ padding:6px; }
.well, .sidebar{ position:relative; overflow:hidden; }
.well::before, .sidebar::before{
  content:''; position:absolute; top:0; left:0; right:0; height:3px; background:var(--fids-red);
}

/* Headings */
h4{ color:var(--ur-blue); font-weight:700; font-size:1.06rem; margin:.15rem 0 .6rem 0; }
h5{ color:var(--ur-blue); font-weight:700; }
h5 i{ color:var(--fids-red); margin-right:6px; }

/* Buttons */
.btn-primary{
  background:var(--fids-red); border-color:var(--fids-red); font-weight:600;
  border-radius:9px; box-shadow:0 2px 8px rgba(218,60,67,.28);
}
.btn-primary:hover, .btn-primary:focus{ background:var(--fids-red-dark); border-color:var(--fids-red-dark); }

/* Status and verbatim boxes */
pre{
  background:#f6f8fa; border:1px solid var(--line); border-left:3px solid var(--fids-red);
  border-radius:9px; color:#2b3a4a; font-size:.82rem; padding:9px 12px;
}

/* Inputs */
.form-control, .selectize-input, .form-select{ border-radius:9px; }
.form-control:focus, .selectize-input.focus, .form-select:focus{
  border-color:var(--fids-red); box-shadow:0 0 0 .18rem rgba(218,60,67,.18);
}
.help-block, .shiny-input-container .help-block{ color:var(--muted); font-size:.85rem; }

/* Badges */
.badge-soft{
  display:inline-block; margin:2px 6px 0 0; padding:3px 10px; border-radius:999px;
  font-size:.78rem; font-weight:600; color:var(--ur-blue); background:var(--ur-blue-soft);
}

/* Tables */
table.shiny-table{ font-size:.86rem; }
table.shiny-table th{ color:var(--ur-blue); border-bottom:2px solid var(--fids-red); }

/* Footer */
.ur-footer{ margin:26px 0 0 0; }
.ur-footer__note{ text-align:center; color:var(--muted); font-size:.82rem; padding:14px 16px 12px; }
.ur-footer__note strong{ color:var(--ur-blue); }
.ur-footer__bar{ height:10px; width:100%; background:var(--fids-red); border-radius:2px; }
"

# ── Locate code/ (repo code root) independently of the working directory ─────
# When the file is sent to the console from the editor, R does not know its
# path, so the search starts at getwd() and walks up. At every level it tries the
# folder itself, code/ and */code, and inside the home directory also */*/code and
# */*/*/code, so that it succeeds from ~ (deeper globs above ~ would reach other
# users' folders and /proc). A folder counts only if it holds this app. Two
# different hits on one level stop with a message instead of picking one
# silently, and the copy nearest to the working directory wins. If the walk finds
# nothing (e.g. from / or /tmp), the file open in the editor is used when
# rstudioapi can name it. Every other path of the app derives from CODE_ROOT.
CODE_ROOT_DEFAULT <- ""  # optional absolute override, empty = search (never commit a path)
CODE_MARKER <- file.path("shiny_app", "ur_design_proposal", "app.R")
CODE_ROOT <- local({
  if (nzchar(CODE_ROOT_DEFAULT)) {
    if (!file.exists(file.path(CODE_ROOT_DEFAULT, CODE_MARKER)))
      stop("CODE_ROOT_DEFAULT (", CODE_ROOT_DEFAULT, ") does not contain ", CODE_MARKER,
           "; set it to the repository's code/ folder or leave it empty.")
    return(normalizePath(CODE_ROOT_DEFAULT))
  }
  home <- normalizePath("~", mustWork = FALSE)
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    deep <- if (d == home || startsWith(d, paste0(home, "/"))) c("*", "*/*", "*/*/*") else "*"
    cands <- c(d, file.path(d, "code"), Sys.glob(file.path(d, deep, "code")))
    hit <- unique(normalizePath(Filter(function(c) file.exists(file.path(c, CODE_MARKER)), cands)))
    if (length(hit) > 1)
      stop("several copies of the app found below ", d, ":\n  ", paste(hit, collapse = "\n  "),
           "\nsetwd() into the one to use, or set CODE_ROOT_DEFAULT at the top of app.R.")
    if (length(hit) == 1) return(hit)
    up <- dirname(d)
    if (up == d) break
    d <- up
  }
  editor <- if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
    tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) NULL)
  if (is.character(editor) && length(editor) == 1 && nzchar(editor)) {
    cand <- normalizePath(file.path(dirname(editor), "..", ".."), mustWork = FALSE)
    if (file.exists(file.path(cand, CODE_MARKER))) return(cand)
  }
  stop("cannot find the app (code/", CODE_MARKER, ") from ", getwd(),
       "; setwd() into the repository or set CODE_ROOT_DEFAULT at the top of app.R.")
})

# ── Embed logos robustly: inline SVG instead of <img src> ─────────────────────
embed_svg <- function(filename, css_class, aria_label) {
  cands <- c(
    file.path(CODE_ROOT, "shiny_app", "ur_design_proposal", "www", filename)
  )
  hit <- cands[file.exists(cands)]
  if (length(hit) == 0) return(NULL)
  svg <- paste(readLines(hit[1], warn = FALSE), collapse = "\n")
  svg <- sub("<svg ",
             sprintf('<svg class="%s" role="img" aria-label="%s" ', css_class, aria_label),
             svg, fixed = TRUE)
  HTML(svg)
}

ur_seal_svg <- embed_svg("logo-ur-seal.svg", "ur-header__seal", "University of Regensburg")
ur_fids_logo_svg <- embed_svg("logo-fids-header.svg", "ur-header__logo",
                               "Faculty of Informatics and Data Science, University of Regensburg")

# ── header (official names in German) ─────────────────────────────────────────
ur_header <- tagList(
  div(class = "ur-topbar"),
  div(
    class = "ur-header",
    div(
      class = "ur-header__uni",
      ur_seal_svg %||% tags$span(class = "ur-header__seal"),
      div(class = "ur-header__uni-name", "Universität", tags$br(), "Regensburg")
    ),
    div(class = "ur-header__rule"),
    ur_fids_logo_svg %||% tags$img(
      class = "ur-header__logo", src = "logo-fids-header.svg",
      alt = "Fakultät für Informatik und Data Science"
    ),
    div(class = "ur-header__rule"),
    div(
      class = "ur-header__titles",
      h1(HTML("Adaptive Trial Designs")),
      div(class = "ur-header__subtitle",
          "Optimized Scenarios & Broad Simulation Study: Bayesian Adaptive Allocation"),
      div(
        span(class = "badge-soft", "AP test"),
        span(class = "badge-soft", "Randomization test"),
        span(class = "badge-soft", "Thompson Sampling"),
        span(class = "badge-soft", "NIG prior")
      )
    )
  )
)

# ── footer (official name in German) ──────────────────────────────────────────
ur_footer <- div(
  class = "ur-footer",
  div(class = "ur-footer__note",
      HTML(paste0("<strong>Universität Regensburg</strong> &middot; ",
                  "Fakultät für Informatik und Data Science"))),
  div(class = "ur-footer__bar")
)

################################################################################
# ── PART 1: Optimized Scenarios (App 1) ─────────────────────────────────────
################################################################################

# These paths serve tab 2 only (render_apstat.jl and its sample cache). The AP
# plots moved to the certification grid (CERT_CSV / render_certcell.jl /
# render_certgrid.jl below). render_kgrid.jl, which lives in
# supplementary/alpha_sweep_plot/, is not read by this app.
#
# APP_DIR is the shiny_app/ topic folder itself: render_apstat.jl and the cached
# sample CSVs live inside the package, so no path may leave it.
APP_DIR      <- file.path(CODE_ROOT, "shiny_app")
FIG_DIR      <- file.path(APP_DIR, "results", "generated", "figures")
# Prefix of every cache file name. The AP statistic is on the log-odds scale
# since the 2026-10 rerun. Caches written before carry no prefix and are not reused.
CACHE_TAG    <- "lo"

# Julia binary:
JULIA_BIN <- {
  j <- Sys.which("julia")
  if (nzchar(j)) unname(j) else path.expand("~/.juliaup/bin/julia")
}
# Workers per Julia call (adjust for the machine):
JULIA_NUM_WORKERS <- "8"

# Upper limits for one alpha(u) sweep, so that a mistyped |u| max or step cannot
# block the app for many minutes (the defaults need 51 points x 10,000 trials).
MAX_GRID_POINTS  <- 101
MAX_SWEEP_TRIALS <- 5e6

# Grid inputs are rounded to 6 decimals, the precision to which the renderers
# round their grids, and used in this form everywhere (cache name, Julia call).
grid_in <- function(x) round(as.numeric(x), 6)

# Number of points of the grid the renderer will build: -umax:ustep:umax plus the
# points it forces in (0 for the study sweep, and 0, ±k and u* for the certified
# sweep), rounded to 6 decimals and deduplicated as in render_certgrid.jl and
# render_scengrid.jl.
sweep_points <- function(umax, ustep, forced) {
  n_seq <- floor(2 * umax / ustep + 1e-9) + 1
  # far too many points already: refuse without building the grid
  if (n_seq > MAX_GRID_POINTS) return(n_seq)
  length(unique(round(c(-umax + (seq_len(n_seq) - 1) * ustep, forced), 6)))
}

sweep_too_large <- function(umax, ustep, ntrials, forced = 0) {
  n_pts <- sweep_points(umax, ustep, forced)
  if (n_pts > MAX_GRID_POINTS || n_pts * ntrials > MAX_SWEEP_TRIALS) {
    sprintf(paste0("Sweep too large: %s grid points x %s trials. Allowed are at most %d points ",
                   "and %s trials in total. Raise u step or lower |u| max or the trials."),
            format(n_pts, big.mark = ",", scientific = FALSE),
            format(ntrials, big.mark = ","), MAX_GRID_POINTS,
            format(MAX_SWEEP_TRIALS, big.mark = ",", scientific = FALSE))
  } else NULL
}

# Grid settings enter cache file names with all their (6) decimals, so that two
# different settings can never share a file.
fmt_exact <- function(x) format(grid_in(x), digits = 15, trim = TRUE)

dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

# ── Certification grid (Lipschitz certificate) ───────────────────────────────
# All plots of tab 1 draw the certified designs of CERT_CSV. The "Critical value"
# radio selects the fixed threshold:
#   q_3pt  = crit_discrete_diagnostic, the maximum of the H0 quantiles over the
#            three discrete centres [0, ±kσ] (the three-point rule)
#   q_cert = crit_cert, the Lipschitz-certified threshold, certified over the
#            whole interval |u| ≤ k rather than calibrated at three points.
# Both thresholds come from the SAME production run, so switching the radio
# changes only the threshold rule, not the design.
.CERT_CSV_REL    <- file.path("Optimization", "results",
                              "delivered", "method_comparison_ap.csv")
.CERTGRID_JL_REL <- file.path("experiments", "render_certgrid.jl")
.CERTCELL_JL_REL <- file.path("experiments", "render_certcell.jl")

CERT_CSV <- file.path(CODE_ROOT, .CERT_CSV_REL)

# shiny_app/ holds the render scripts and the cache dir.
RENDER_CERTGRID_JL <- file.path(APP_DIR, .CERTGRID_JL_REL)
RENDER_CERTCELL_JL <- file.path(APP_DIR, .CERTCELL_JL_REL)
CERT_FIG_DIR       <- file.path(APP_DIR, "results", "generated", "figures")
dir.create(CERT_FIG_DIR, recursive = TRUE, showWarnings = FALSE)

# Plot types: key "<test>|<kind>" -> (label, CSV, file name prefix)
#
# ALL plots read the SAME results file, CERT_CSV. That file carries both
# critical values per cell, so the "Critical value" radio switches the threshold
# without changing the design, so the comparison is like for like. The entries are
# rendered by render_certcell.jl / render_certgrid.jl.
PLOT_TYPES <- list(
  "ap|h0"    = list(label = "AP — H0 distributions vs. critical threshold", csv = CERT_CSV, prefix = "ap_h0"),
  "ap|h0ha"  = list(label = "AP — H0 vs. H1 (power view)",                csv = CERT_CSV, prefix = "ap_h0ha"),
  "ap|ens"   = list(label = "AP — p* distribution",                         csv = CERT_CSV, prefix = "ap_ens"),
  "ap|kgrid" = list(label = "AP — α(u) sweep around optimized design [-kσ, kσ]", csv = CERT_CSV, prefix = "ap_kgrid")
)

# AP plots whose picture depends on the critical value. "ap|ens" is deliberately
# absent: allocation does not depend on the threshold (ens = mean(N1) in
# worst_case_backend.jl :: power_benefit), so its p* distribution is identical
# under both rules and the app hides the switch for it.
CRIT_RULE_KINDS <- c("h0", "h0ha", "kgrid")

# Column of CERT_CSV holding the threshold for a given rule.
crit_rule_col <- function(rule) {
  if (identical(rule, "3pt")) "crit_discrete_diagnostic" else "crit_cert"
}
crit_rule_label <- function(rule) {
  if (identical(rule, "3pt")) "q_3pt (three-point rule)" else "q_cert (certified)"
}

safe_read_csv <- function(path) {
  if (file.exists(path)) tryCatch(read.csv(path, stringsAsFactors = FALSE),
                                  error = function(e) NULL) else NULL
}

# Available (k, ess2) cells in a CSV
cells_of <- function(csv) {
  df <- safe_read_csv(csv)
  if (is.null(df) || !all(c("k", "prior_ess_2") %in% names(df))) return(NULL)
  unique(df[, c("k", "prior_ess_2")])
}

# Cache path for the α(u) sweep. Filename convention "<prefix>_k…_ess…" plus
# the seed: unlike the three-point sweep the seed selects an independent
# re-measurement block of the certificate (see render_certgrid.jl, assumption V3).
certgrid_data_path <- function(k, ess2, umax, ustep, ntrials, seed, rule) {
  file.path(CERT_FIG_DIR,
            sprintf("%s_ap_certgrid_%s_k%.1f_ess%d_umax%s_ustep%s_nt%d_s%d.csv",
                    CACHE_TAG, rule, as.numeric(k), as.integer(ess2), fmt_exact(umax),
                    fmt_exact(ustep), as.integer(ntrials), as.integer(seed)))
}

# PNG cache path for the certified cell plots. The seed is part of the name:
# it selects an independent re-measurement block of the
# certificate, so a cached PNG from another seed is a different picture, not the
# same one.
cert_fig_path <- function(prefix, k, ess2, seed, rule) {
  file.path(CERT_FIG_DIR, sprintf("%s_%s_%s_k%.1f_ess%d_s%d.png", CACHE_TAG, prefix, rule,
                                  as.numeric(k), as.integer(ess2), as.integer(seed)))
}

# Invokes render_certcell.jl (PNG, drawn for the design of CERT_CSV against the
# threshold selected by `rule`).
run_certcell <- function(kind, k, ess2, seed, rule, outpath, force = FALSE) {
  if (!force && file.exists(outpath)) {
    return(list(ok = TRUE, msg = paste0("From cache: ", basename(outpath))))
  }
  # A forced run must write a new file: an old one would pass as success.
  if (file.exists(outpath)) file.remove(outpath)
  if (!file.exists(RENDER_CERTCELL_JL)) {
    return(list(ok = FALSE, msg = paste0("Render script not found:\n", RENDER_CERTCELL_JL)))
  }
  # Positional: <kind> <k> <ess2> <outpath> <seed> <num_trials> <crit_rule>.
  # num_trials keeps the script default of 50000, so it is passed explicitly
  # only to reach the crit_rule slot.
  args <- c(shQuote(RENDER_CERTCELL_JL), kind,
            format(k, nsmall = 1), as.character(as.integer(ess2)), shQuote(outpath),
            as.character(as.integer(seed)), "50000", rule)
  out <- tryCatch(
    # GKSwstype=100: GR draws headless, no display needed.
    system2(JULIA_BIN, args = args,
            env = c("LD_LIBRARY_PATH=", "GKSwstype=100",
                    paste0("JULIA_NUM_WORKERS=", JULIA_NUM_WORKERS)),
            stdout = TRUE, stderr = TRUE),
    error = function(e) structure(paste("ERROR calling Julia:", conditionMessage(e)), status = 127L)
  )
  status <- attr(out, "status")
  if ((!is.null(status) && status != 0) || !file.exists(outpath)) {
    list(ok = FALSE,
         msg = paste0("Julia error (exit ", status %||% "?", "):\n",
                      paste(tail(out, 30), collapse = "\n")))
  } else {
    list(ok = TRUE, msg = paste0("Recomputed: ", basename(outpath)))
  }
}

# Invokes render_certgrid.jl and caches the raw CSV. LD_LIBRARY_PATH is
# cleared (R's libstdc++ would segfault Julia).
run_certgrid <- function(k, ess2, seed, umax, ustep, ntrials, rule, outpath, force = FALSE) {
  if (!force && file.exists(outpath)) {
    return(list(ok = TRUE, msg = paste0("From cache: ", basename(outpath))))
  }
  # A forced run must write a new file: an old one would pass as success.
  if (file.exists(outpath)) file.remove(outpath)
  if (!file.exists(RENDER_CERTGRID_JL)) {
    return(list(ok = FALSE, msg = paste0("Render script not found:\n", RENDER_CERTGRID_JL)))
  }
  args <- c(shQuote(RENDER_CERTGRID_JL),
            format(k, nsmall = 1), as.character(as.integer(ess2)), shQuote(outpath),
            as.character(as.integer(seed)), as.character(umax), as.character(ustep),
            as.character(as.integer(ntrials)), rule)
  out <- tryCatch(
    system2(JULIA_BIN, args = args,
            env = c("LD_LIBRARY_PATH=", paste0("JULIA_NUM_WORKERS=", JULIA_NUM_WORKERS)),
            stdout = TRUE, stderr = TRUE),
    error = function(e) structure(paste("ERROR calling Julia:", conditionMessage(e)), status = 127L)
  )
  status <- attr(out, "status")
  if ((!is.null(status) && status != 0) || !file.exists(outpath)) {
    list(ok = FALSE,
         msg = paste0("Julia error (exit ", status %||% "?", "):\n",
                      paste(tail(out, 30), collapse = "\n")))
  } else {
    list(ok = TRUE, msg = paste0("Recomputed: ", basename(outpath)))
  }
}

# render_certgrid.jl writes descriptive column names (a cached file that called
# its threshold "crit_combined" would be actively misleading). This maps them
# onto the schema make_kgrid_plotly expects:
#   u -> k, crit_ref -> crit_combined, alpha_target -> alpha_level,
#   is_boundary -> is_calib (the ±k marks: the calibration centres of the
#   three-point rule and the ends of the certified interval, the same points).
# crit_ref is the threshold alpha_hat was actually evaluated against, i.e. it
# already reflects the selected rule.
certgrid_as_kgrid <- function(df) {
  if (is.null(df) || nrow(df) == 0) return(df)
  data.frame(k             = df$u,
             alpha_hat     = df$alpha_hat,
             is_calib      = df$is_boundary,
             crit_combined = df$crit_ref,
             alpha_level   = df$alpha_target)
}

# Interactive alpha(u) sweep chart (df with columns k, alpha_hat, is_calib,
# crit_combined, alpha_level, where k holds u). The calibration points are a
# separate, highlighted trace over the main line. Hover shows the shift,
# alpha_hat and the deviation from the nominal alpha.
#
# num_trials: H0 simulations per u point (constant for this sweep). Used only
# for the 95% MC error bars (binomial SE = sqrt(p(1-p)/n)), computed from
# alpha_hat without a backend call, so it also applies to cached CSVs.
#
# title_txt / calib_name: the certified sweep ("ap|certgrid") feeds the same
# schema through certgrid_as_kgrid() and only relabels the headline and the
# highlighted ±k points. Everything else (axes, MC bars, nominal-α line,
# dotted verticals at ±k) is deliberately identical, so the two dropdown
# entries differ visually only in the curve.
make_kgrid_plotly <- function(df, subtitle_txt = NULL, num_trials = NULL,
                              title_txt = "AP test — &#945;(u) sweep around optimized design",
                              calib_name = "calibrated (from CSV)") {
  validate(need(!is.null(df) && nrow(df) > 0, "No data."))
  df <- df[order(df$k), ]
  alpha_level <- df$alpha_level[1]
  crit_ref    <- df$crit_combined[1]
  df$diff     <- df$alpha_hat - alpha_level
  has_ci <- !is.null(num_trials) && is.finite(num_trials) && num_trials > 0
  if (has_ci) {
    df$se <- sqrt(pmax(df$alpha_hat * (1 - df$alpha_hat), 0) / num_trials)
    df$ci <- 1.96 * df$se
    # Multi-field hover as a list column (one numeric vector per row), not as a
    # multi-column data.frame. Otherwise plotly's internal tibble reconstruction
    # treats the column count (2) as the row count and fails when rendering with a
    # size mismatch.
    df$hover_cd <- lapply(seq_len(nrow(df)), function(i) c(df$diff[i], df$ci[i]))
  } else {
    df$ci <- NA_real_
    df$hover_cd <- df$diff
  }
  calib <- df[df$is_calib == 1, , drop = FALSE]

  # Paper notation: the sweep variable is the standardized common-null shift
  # u (in σ), the type I error curve is α(u) = P_u(𝒯_θ > q). The CSV column is named
  # "k" for compatibility but carries the u values here.
  if (!is.null(subtitle_txt)) title_txt <- paste0(title_txt, "<br><sub>", subtitle_txt, "</sub>")

  # Vertical dotted lines at the calibration points (u = ±k from the
  # CSV cell), purely visual, derived from calib$k, no new backend run.
  calib_vlines <- lapply(calib$k, function(kc) {
    list(type = "line", x0 = kc, x1 = kc, y0 = 0, y1 = 1, yref = "paper",
         line = list(color = "#20303f", width = 1.5, dash = "dot"))
  })

  main_trace <- plot_ly(df, source = "src_kgrid") %>%
    add_trace(
      x = ~k, y = ~alpha_hat, type = "scatter", mode = "lines+markers",
      name = "&#945;&#770;(u)",
      line = list(color = "#1f78b4", width = 2),
      marker = list(color = "#1f78b4", size = 6),
      error_y = if (has_ci) list(type = "data", array = ~ci, color = "#1f78b4",
                                  thickness = 1.5, width = 4) else NULL,
      customdata = ~hover_cd,
      hovertemplate = if (has_ci) {
        paste0("u = %{x:.2f}<br>&#945;&#770;(u) = %{y:.4f} ± %{customdata[1]:.4f} (95% MC CI)",
               "<br>Δ to nominal = %{customdata[0]:+.4f}<extra></extra>")
      } else {
        paste0("u = %{x:.2f}<br>&#945;&#770;(u) = %{y:.4f}",
               "<br>Δ to nominal = %{customdata:+.4f}<extra></extra>")
      }
    )

  main_trace %>%
    add_trace(
      data = calib, x = ~k, y = ~alpha_hat, type = "scatter", mode = "markers",
      name = calib_name,
      marker = list(color = "#20303f", size = 11, symbol = "diamond",
                    line = list(color = "#ffffff", width = 1)),
      hovertemplate = "calibrated at u = %{x:.2f}<br>&#945;&#770;(u) = %{y:.4f}<extra></extra>"
    ) %>%
    layout(
      title = list(text = title_txt),
      legend = list(orientation = "h", x = 0.02, y = -0.15),
      margin = list(l = 60, r = 30, b = 80, t = 70),
      xaxis = list(title = "u (standardized common-null shift, in σ)"),
      yaxis = list(title = "&#945;&#770;(u) at fixed critical value q", rangemode = "tozero"),
      hovermode = "x unified",
      shapes = c(
        list(list(type = "line", x0 = 0, x1 = 1, xref = "paper",
                  y0 = alpha_level, y1 = alpha_level,
                  line = list(color = "#8a97a3", width = 2, dash = "dash"))),
        calib_vlines
      ),
      annotations = list(list(
        x = 1, y = alpha_level, xref = "paper", yref = "y", xanchor = "right", yanchor = "bottom",
        text = sprintf("nominal α = %.3f", alpha_level), showarrow = FALSE,
        font = list(color = "#5a6c7d", size = 11)
      ))
    )
}

# ── Histograms of the AP test statistic (H0/H1) for a study scenario ────────
# Used in tab 2 (study): clicking a point makes render_apstat.jl compute the
# H0 and H1 distributions of the AP test statistic for the chosen (tp, m, n, N_init).
RENDER_APSTAT_JL <- file.path(APP_DIR, "experiments", "render_apstat.jl")

# Cache path for H0/H1 samples (CSV). Julia computes serially without plots
# (fast). R draws the histogram, so num_trials has a noticeable effect.
apstat_data_path <- function(tp, m, ess2, N_init, nsim, seed) {
  file.path(FIG_DIR, sprintf("%s_apstat_tp%.2f_m%+.3f_ess%d_ninit%d_nt%d_s%d.csv",
            CACHE_TAG, as.numeric(tp), as.numeric(m), as.integer(ess2),
            as.integer(N_init), as.integer(nsim), as.integer(seed)))
}

# Invokes render_apstat.jl serially (JULIA_NUM_WORKERS=0) and caches the sample CSV.
run_apstat <- function(tp, m, ess2, N_init, nsim, seed, outpath, force = FALSE) {
  if (!force && file.exists(outpath)) {
    return(list(ok = TRUE, msg = paste0("From cache: ", basename(outpath))))
  }
  # A forced run must write a new file: an old one would pass as success.
  if (file.exists(outpath)) file.remove(outpath)
  args <- c(shQuote(RENDER_APSTAT_JL),
            as.character(tp), as.character(m),
            as.character(as.integer(ess2)), as.character(as.integer(N_init)),
            as.character(as.integer(nsim)), as.character(as.integer(seed)),
            shQuote(outpath))
  out <- tryCatch(
    # Clear LD_LIBRARY_PATH (see tab 1), otherwise Julia loads R's libstdc++.
    # JULIA_NUM_WORKERS=0 -> serial, no worker spawn (faster for a single run).
    system2(JULIA_BIN, args = args,
            env = c("LD_LIBRARY_PATH=", "JULIA_NUM_WORKERS=0"),
            stdout = TRUE, stderr = TRUE),
    error = function(e) structure(paste("ERROR calling Julia:", conditionMessage(e)), status = 127L)
  )
  status <- attr(out, "status")
  if ((!is.null(status) && status != 0) || !file.exists(outpath)) {
    list(ok = FALSE,
         msg = paste0("Julia error (exit ", status %||% "?", "):\n",
                      paste(tail(out, 30), collapse = "\n")))
  } else {
    list(ok = TRUE, msg = paste0("Computed: ", basename(outpath)))
  }
}

# Interactive H0/H1 histogram from the samples (df with columns h0 and ha).
# Critical threshold = 0.975 quantile of the H0 sample, power = HA exceedance rate.
# The threshold is the 0.975 quantile of the SAME H0 sample, so the rejection rate
# under H0 is 0.025 by construction (in-sample) and is not shown as an estimate.
make_apstat_plotly <- function(df, scenario_txt = "") {
  validate(need(!is.null(df) && nrow(df) > 0, "No samples."))
  crit  <- as.numeric(quantile(df$h0, 0.975, names = FALSE, na.rm = TRUE))
  power <- mean(df$ha > crit, na.rm = TRUE)
  plot_ly() %>%
    add_histogram(x = df$h0, name = "H<sub>0</sub> (no effect)",
                  marker = list(color = "rgba(31,119,180,0.55)"),
                  histnorm = "probability density", nbinsx = 60) %>%
    add_histogram(x = df$ha, name = "H<sub>1</sub> (treatment effect −0.5, lower is better)",
                  marker = list(color = "rgba(214,39,40,0.55)"),
                  histnorm = "probability density", nbinsx = 60) %>%
    layout(
      barmode = "overlay",
      title = list(text = sprintf(paste0("AP test statistic &#119827;<sub>&#952;</sub>: H<sub>0</sub> vs H<sub>1</sub>",
                                         "<br><sub>%s<br>q = %.2f (0.975 quantile of these H<sub>0</sub> samples, ",
                                         "in-sample α = 0.025)   power = %.3f   (N<sub>sim</sub> = %d)</sub>"),
                                  scenario_txt, crit, power, nrow(df))),
      xaxis = list(title = "AP test statistic &#119827;<sub>&#952;</sub> (log-odds of AP<sub>T</sub><sup>next</sup>)"),
      yaxis = list(title = "Density"),
      legend = list(orientation = "h", x = 0.02, y = -0.15),
      margin = list(l = 60, r = 30, b = 80, t = 60),
      shapes = list(list(type = "line", x0 = crit, x1 = crit, y0 = 0, y1 = 1,
                         yref = "paper", line = list(color = "black", width = 3))),
      annotations = list(list(x = crit, y = 1, yref = "paper",
                              text = sprintf("crit. = %.2f", crit),
                              showarrow = FALSE, xanchor = "left", yanchor = "top"))
    )
}

# ── Deviation sweep α(u) for ONE scenario of the simulation study ────────────
# The same picture as the α(u) sweep in tab 1, but for a cell of the broad
# simulation study rather than a cell of the certification grid. Such a cell has
# no CSV row and no certified threshold, so render_scengrid.jl rebuilds the
# design from the four scenario parameters (c, m_{0,i}, ESS_0, N_init) and
# calibrates the way the STUDY itself calibrates the AP test: q = (1-α) quantile
# of the H0 statistic at the assumed centre u = 0 (functions_unkv_new_new.jl ::
# run_multiple_trials_all_tests_dist_faster_2). α(0), measured on samples
# independent of the calibration, sits at the nominal level up to Monte Carlo
# error, and the curve is the deviation the test incurs once the true common
# null moves away from that centre.
RENDER_SCENGRID_JL <- file.path(APP_DIR, "experiments", "render_scengrid.jl")

# Cache path for the sweep. As for the certified sweep the seed is part of the
# name: it selects the whole seed_base block, so another seed is a different
# measurement, not the same one.
scengrid_data_path <- function(tp, m, ess2, N_init, umax, ustep, ntrials, seed) {
  file.path(FIG_DIR,
            sprintf("%s_scengrid_tp%.2f_m%+.3f_ess%d_ninit%d_umax%s_ustep%s_nt%d_s%d.csv",
                    CACHE_TAG, as.numeric(tp), as.numeric(m), as.integer(ess2),
                    as.integer(N_init), fmt_exact(umax), fmt_exact(ustep),
                    as.integer(ntrials), as.integer(seed)))
}

# Invokes render_scengrid.jl and caches the raw CSV. Same call convention as
# run_certgrid(): LD_LIBRARY_PATH cleared (R's libstdc++ would segfault Julia).
# Unlike run_apstat() this one keeps the workers: the sweep is a few hundred
# thousand trials, so the spawn cost pays for itself.
run_scengrid <- function(tp, m, ess2, N_init, seed, umax, ustep, ntrials,
                         outpath, force = FALSE) {
  if (!force && file.exists(outpath)) {
    return(list(ok = TRUE, msg = paste0("From cache: ", basename(outpath))))
  }
  # A forced run must write a new file: an old one would pass as success.
  if (file.exists(outpath)) file.remove(outpath)
  if (!file.exists(RENDER_SCENGRID_JL)) {
    return(list(ok = FALSE, msg = paste0("Render script not found:\n", RENDER_SCENGRID_JL)))
  }
  args <- c(shQuote(RENDER_SCENGRID_JL),
            as.character(tp), as.character(m),
            as.character(as.integer(ess2)), as.character(as.integer(N_init)),
            shQuote(outpath), as.character(as.integer(seed)),
            as.character(umax), as.character(ustep),
            as.character(as.integer(ntrials)))
  out <- tryCatch(
    system2(JULIA_BIN, args = args,
            env = c("LD_LIBRARY_PATH=", paste0("JULIA_NUM_WORKERS=", JULIA_NUM_WORKERS)),
            stdout = TRUE, stderr = TRUE),
    error = function(e) structure(paste("ERROR calling Julia:", conditionMessage(e)), status = 127L)
  )
  status <- attr(out, "status")
  if ((!is.null(status) && status != 0) || !file.exists(outpath)) {
    list(ok = FALSE,
         msg = paste0("Julia error (exit ", status %||% "?", "):\n",
                      paste(tail(out, 30), collapse = "\n")))
  } else {
    list(ok = TRUE, msg = paste0("Recomputed: ", basename(outpath)))
  }
}

# render_scengrid.jl writes descriptive column names. This maps them onto the
# schema make_kgrid_plotly expects (same idea as certgrid_as_kgrid above).
# is_calib marks the single calibration centre u = 0 instead of the ±k pair.
scengrid_as_kgrid <- function(df) {
  if (is.null(df) || nrow(df) == 0) return(df)
  data.frame(k             = df$u,
             alpha_hat     = df$alpha_hat,
             is_calib      = df$is_calib,
             crit_combined = df$crit_ref,
             alpha_level   = df$alpha_target)
}

# Sidebar block of the deviation sweep. Identical in both study sub-tabs, the
# suffix keeps the input ids apart. The controls mirror the α(u) sweep of tab 1.
scengrid_sidebar_ui <- function(suffix) {
  tagList(
    tags$hr(),
    h5(icon("chart-line"), HTML("Deviation sweep &#945;(u)")),
    strong("Selected scenario: as above"),
    # Defaults: one standard deviation to each side, in steps of 0.1 σ (21
    # grid points). The certified sweep in tab 1 keeps its wider ±5 σ range,
    # where the point is the tail behaviour far outside the certified interval.
    numericInput(paste0("umax_", suffix),  HTML("|u| max (&#963;)"),
                 value = 1.0, min = 0.5, step = 0.5),
    numericInput(paste0("ustep_", suffix), HTML("u step (&#963;)"),
                 value = 0.1, min = 0.05, step = 0.05),
    sliderInput(paste0("ntrials_", suffix), "Trials per u point",
                min = 1000, max = 200000, value = 10000, step = 1000),
    numericInput(paste0("seed_", suffix), "Seed", value = 1, min = 1, step = 1),
    checkboxInput(paste0("force_grid_", suffix), "Recompute (ignore cache)", FALSE),
    actionButton(paste0("go_scengrid_", suffix), "Compute sweep", class = "btn-primary"),
    verbatimTextOutput(paste0("scengrid_status_", suffix)),
    helpText("Click a point in the left plot → 'Compute sweep'.",
             "The threshold is calibrated at u = 0 on 50,000 trials, exactly as the",
             "study calibrates the AP test. The curve is the type I error once the",
             "true common null leaves that centre.",
             "~20 s at the defaults (21 points), then cached. The cost scales with",
             "trials per point and with the number of grid points.")
  )
}

# Main-panel row of the deviation sweep: full width under the two plots above,
# so the sweep keeps its horizontal resolution.
scengrid_main_ui <- function(suffix) {
  fluidRow(
    column(12,
           h4(HTML("Deviation sweep: &#945;(u) for the selected scenario")),
           plotlyOutput(paste0("scengrid_plot_", suffix), height = "520px"))
  )
}

# Server logic of the deviation sweep, shared by both study sub-tabs. `sel` is
# the reactive that resolves the clicked point to a scenario, the same one the
# H0/H1 histogram uses, so both plots always describe the same cell.
scengrid_server <- function(input, output, session, suffix, sel) {
  rv <- reactiveValues(df = NULL, ntrials = NULL, row = NULL,
                       msg = "Select a scenario and click 'Compute sweep'.")

  observeEvent(input[[paste0("go_scengrid_", suffix)]], {
    s <- sel()
    if (is.null(s)) {
      rv$df <- NULL; rv$msg <- "No scenario selected (click a point on the left)."
      return(invisible())
    }
    umax  <- grid_in(req(input[[paste0("umax_", suffix)]]))
    ustep <- grid_in(req(input[[paste0("ustep_", suffix)]]))
    nt    <- req(input[[paste0("ntrials_", suffix)]])
    seed  <- req(input[[paste0("seed_", suffix)]])
    too_large <- sweep_too_large(umax, ustep, nt)
    if (!is.null(too_large)) {
      rv$df <- NULL; rv$msg <- too_large
      return(invisible())
    }
    outp  <- scengrid_data_path(s$tp, s$m, s$n, s$N_init, umax, ustep, nt, seed)
    withProgress(message = "Julia computing (α(u) sweep)…", value = NULL, {
      r <- run_scengrid(s$tp, s$m, s$n, s$N_init, seed, umax, ustep, nt, outp,
                        force = isTRUE(input[[paste0("force_grid_", suffix)]]))
    })
    raw          <- if (r$ok) safe_read_csv(outp) else NULL
    rv$msg       <- r$msg
    rv$df        <- scengrid_as_kgrid(raw)
    rv$row       <- if (!is.null(raw) && nrow(raw) > 0) raw[1, ] else NULL
    rv$ntrials   <- if (!is.null(raw) && nrow(raw) > 0) {
      suppressWarnings(as.numeric(raw$num_trials[1]))
    } else NULL
  })

  output[[paste0("scengrid_status_", suffix)]] <- renderText({ rv$msg })

  output[[paste0("scengrid_plot_", suffix)]] <- renderPlotly({
    validate(need(!is.null(rv$df) && nrow(rv$df) > 0, "No plot yet."))
    row <- rv$row
    # N_init comes back from the CSV because the backend rounds it to an even
    # value. Showing the effective one keeps the subtitle honest.
    subtitle_txt <- if (!is.null(row)) {
      sprintf(paste0("<i>c</i>=%s  <i>m</i><sub>0,i</sub>=%s  ESS<sub>0</sub>=%s  ",
                     "<i>N</i><sub>init</sub>=%s  q=%.4f (calibrated at u=0 on %s trials)  ",
                     "(n=%s trials/point)"),
              format(suppressWarnings(as.numeric(row[["tp"]]))),
              format(suppressWarnings(as.numeric(row[["m"]]))),
              format(row[["prior_ess_2"]]),
              format(row[["N_init"]]),
              suppressWarnings(as.numeric(row[["crit_ref"]])),
              format(suppressWarnings(as.numeric(row[["crit_trials"]])),
                     big.mark = ",", decimal.mark = "."),
              format(rv$ntrials %||% NA, big.mark = ",", decimal.mark = "."))
    } else NULL
    make_kgrid_plotly(
      rv$df, subtitle_txt, num_trials = rv$ntrials,
      title_txt = "AP test — &#945;(u) sweep for the selected study scenario",
      calib_name = "calibration centre (u = 0)"
    )
  })
}

# UI component for Tab 1
opt_scenarios_tab_ui <- function() {
  sidebarLayout(
    sidebarPanel(
      width = 3,
      selectInput("kind", "Plot type",
                  choices = setNames(names(PLOT_TYPES), vapply(PLOT_TYPES, `[[`, character(1), "label"))),
      uiOutput("k_ui"),
      uiOutput("ess_ui"),
      # One results file, two critical values per cell. Switching the rule keeps
      # the design fixed and moves only the threshold. Hidden for "ap|ens"
      # (allocation does not depend on it).
      conditionalPanel(
        condition = paste0("input.kind == 'ap|", CRIT_RULE_KINDS, "'", collapse = " || "),
        radioButtons("crit_rule", "Critical value",
                     choiceNames = list(HTML("<i>q</i><sub>cert</sub>: certified (Lipschitz)"),
                                        HTML("<i>q</i><sub>3pt</sub>: three-point rule")),
                     choiceValues = c("cert", "3pt"),
                     selected = "cert")
      ),
      numericInput("seed", "Seed", value = 1, min = 1, step = 1),
      conditionalPanel(
        condition = "input.kind == 'ap|kgrid'",
        numericInput("kmax_grid", "|u| max (σ)", value = 5.0, min = 0.5, step = 0.5),
        numericInput("kstep_grid", "u step (σ)", value = 0.2, min = 0.05, step = 0.05),
        sliderInput("ntrials_grid", "Trials per u point", min = 1000, max = 200000,
                    value = 10000, step = 1000)
      ),
      checkboxInput("force", "Recompute (ignore cache)", value = FALSE),
      actionButton("go", "Compute / Show", class = "btn-primary"),
      tags$hr(),
      helpText("The plots come from the certification grid via render_certcell.jl /",
               "render_certgrid.jl. The first run",
               "of a cell takes a while, then it is cached in results/generated/figures.")
    ),
    mainPanel(
      width = 9,
      h4(textOutput("plot_title")),
      div(style = "color:#b35900; font-weight:600;", textOutput("sel_hint")),
      verbatimTextOutput("status"),
      uiOutput("plot_area"),
      tags$hr(),
      h4("Optimized parameters (from CSV)"),
      tableOutput("meta_tbl")
    )
  )
}

# server logic for Tab 1
opt_scenarios_server <- function(input, output, session) {

  pt <- reactive({ req(input$kind); PLOT_TYPES[[input$kind]] })

  # k selection from the CSV of the selected plot type
  output$k_ui <- renderUI({
    cl <- cells_of(pt()$csv)
    validate(need(!is.null(cl), "CSV not found / no k column."))
    selectInput("k", "k (robustness radius, σ)", choices = sort(unique(cl$k)))
  })

  # ESS_0 selection for the chosen k
  output$ess_ui <- renderUI({
    req(input$k)
    cl <- cells_of(pt()$csv); validate(need(!is.null(cl), ""))
    esss <- sort(unique(cl$prior_ess_2[cl$k == as.numeric(input$k)]))
    selectInput("ess", HTML("ESS<sub>0</sub> (control)"), choices = esss)
  })

  # Active critical-value rule. The radio only exists for the AP kinds that
  # depend on it. Everywhere else the value is irrelevant and pinned to "cert"
  # so cache names stay stable.
  crit_rule <- reactive({
    parts <- strsplit(req(input$kind), "|", fixed = TRUE)[[1]]
    if (identical(parts[1], "ap") && parts[2] %in% CRIT_RULE_KINDS) {
      input$crit_rule %||% "cert"
    } else {
      "cert"
    }
  })

  # Raw selection (test and kind from the key)
  sel <- reactive({
    req(input$kind, input$k, input$ess, input$seed)
    parts <- strsplit(input$kind, "|", fixed = TRUE)[[1]]
    rule  <- crit_rule()
    path <- if (identical(parts[2], "kgrid")) {
      req(input$kmax_grid, input$kstep_grid, input$ntrials_grid)
      certgrid_data_path(input$k, input$ess, grid_in(input$kmax_grid), grid_in(input$kstep_grid),
                         input$ntrials_grid, input$seed, rule)
    } else {
      cert_fig_path(pt()$prefix, input$k, input$ess, input$seed, rule)
    }
    list(test = parts[1], kind = parts[2], rule = rule,
         k = as.numeric(input$k), ess = as.integer(input$ess),
         path = path)
  })

  # The plot, its title, the sweep subtitle and the parameter table all describe
  # the selection that was last computed ("shown"). A changed selection takes
  # effect only with 'Compute / Show'. Until then a hint says so. Before the
  # first computation they follow the current selection (there is no plot yet).
  # PNG paths and sweep data are kept apart, so a sweep CSV can never reach the
  # image output.
  rv <- reactiveValues(shown = NULL, img_path = NULL, kgrid_df = NULL, kgrid_ntrials = NULL,
                       msg = "Please select a cell and click 'Compute / Show'.")
  shown_sel <- reactive({ rv$shown %||% sel() })

  # CSV row of a cell. cell_row() is the shown one, used by meta_tbl and the kgrid subtitle.
  row_of <- function(k, ess) {
    df <- safe_read_csv(CERT_CSV)
    if (is.null(df)) return(NULL)
    row <- df[df$k == k & df$prior_ess_2 == ess, , drop = FALSE]
    if (nrow(row) == 0) NULL else row[1, ]
  }
  cell_row <- reactive({ s <- shown_sel(); row_of(s$k, s$ess) })

  clear_plot <- function(msg) {
    rv$shown <- NULL; rv$img_path <- NULL; rv$kgrid_df <- NULL; rv$kgrid_ntrials <- NULL
    rv$msg <- msg
  }

  observeEvent(input$go, {
    s <- sel()

    # The certificate's own seed would replay its sample instead of drawing an
    # independent one (assumption V3), so it is refused before calling Julia.
    row <- row_of(s$k, s$ess)
    if (!is.null(row) && isTRUE(as.integer(input$seed) == as.integer(row$certificate_seed))) {
      clear_plot(sprintf(paste0("Seed %d was used for this cell's certificate. Choose any other ",
                                "seed for an independent re-measurement."), as.integer(input$seed)))
      return(invisible())
    }

    # α(u) sweep: CSV raw data instead of PNG, plotted in R afterwards. The
    # trial count comes back from the CSV itself, so a cached file keeps the MC
    # error bars it was computed with even if the slider has moved since.
    if (identical(s$kind, "kgrid")) {
      req(input$kmax_grid, input$kstep_grid, input$ntrials_grid)
      umax <- grid_in(input$kmax_grid); ustep <- grid_in(input$kstep_grid)
      forced <- if (is.null(row)) 0 else c(0, -s$k, s$k, row$c_star / row$true_sigma)
      too_large <- sweep_too_large(umax, ustep, input$ntrials_grid, forced)
      if (!is.null(too_large)) { clear_plot(too_large); return(invisible()) }
      withProgress(message = "Julia computing (α(u) sweep)…", value = NULL, {
        r <- run_certgrid(s$k, s$ess, input$seed, umax, ustep,
                          input$ntrials_grid, s$rule, s$path, force = isTRUE(input$force))
      })
      raw <- if (r$ok) safe_read_csv(s$path) else NULL
      if (is.null(raw) || nrow(raw) == 0) { clear_plot(r$msg); return(invisible()) }
      rv$kgrid_df      <- certgrid_as_kgrid(raw)
      rv$kgrid_ntrials <- suppressWarnings(as.numeric(raw$num_trials[1]))
      rv$img_path      <- NULL
      rv$shown         <- s
      rv$msg           <- r$msg
      return(invisible())
    }

    # Remaining AP plots: PNG from render_certcell.jl on the design of CERT_CSV.
    # h0/h0ha draw the selected threshold, ens carries none (see plot_cert_ens).
    withProgress(message = "Julia computing (AP distributions)…", value = NULL, {
      r <- run_certcell(s$kind, s$k, s$ess, input$seed, s$rule, s$path,
                        force = isTRUE(input$force))
    })
    if (!r$ok) { clear_plot(r$msg); return(invisible()) }
    rv$img_path      <- s$path
    rv$kgrid_df      <- NULL
    rv$kgrid_ntrials <- NULL
    rv$shown         <- s
    rv$msg           <- r$msg
  })

  output$plot_title <- renderText({
    s <- shown_sel()
    base <- sprintf("%s   (k = %s, ESS₀ = %d)", PLOT_TYPES[[paste(s$test, s$kind, sep = "|")]]$label,
                    format(s$k), s$ess)
    if (s$kind %in% CRIT_RULE_KINDS) {
      paste0(base, "   —   ", crit_rule_label(s$rule))
    } else base
  })

  # The cache path encodes every setting of a selection, so equal paths mean
  # that the shown plot is the current selection.
  output$sel_hint <- renderText({
    if (!is.null(rv$shown) && !identical(rv$shown$path, sel()$path)) {
      "Selection changed: click 'Compute / Show' to update plot, title and table."
    } else ""
  })

  output$status <- renderText({ rv$msg })

  output$plot_area <- renderUI({
    s <- rv$shown
    if (is.null(s)) return(NULL)
    if (identical(s$kind, "kgrid")) plotlyOutput("kgrid_plotly", height = "600px")
    else imageOutput("plot_img", height = "auto")
  })

  output$plot_img <- renderImage({
    p <- rv$img_path
    validate(need(!is.null(rv$shown) && !identical(rv$shown$kind, "kgrid") && !is.null(p) &&
                    grepl("\\.png$", p) && file.exists(p), "No plot yet."))
    list(src = normalizePath(p), contentType = "image/png", width = 900, alt = basename(p))
  }, deleteFile = FALSE)

  output$kgrid_plotly <- renderPlotly({
    validate(need(identical(rv$shown$kind, "kgrid") && !is.null(rv$kgrid_df) &&
                    nrow(rv$kgrid_df) > 0, "No plot yet."))
    rule <- rv$shown$rule
    row  <- cell_row()
    is_cert <- !identical(rule, "3pt")
    subtitle_txt <- if (!is.null(row)) {
      sprintf("<i>m</i><sub>0,i</sub>=%.3f  <i>N</i><sub>init</sub>=%s  <i>c</i>=%.3f  q=%.4f  (n=%s trials/point)",
              suppressWarnings(as.numeric(row[["best_mu_prior_tuned"]])),
              row[["best_N_init"]],
              suppressWarnings(as.numeric(row[["best_tp"]])),
              suppressWarnings(as.numeric(row[[crit_rule_col(rule)]])),
              format(rv$kgrid_ntrials %||% NA, big.mark = ",", decimal.mark = "."))
    } else NULL
    make_kgrid_plotly(
      rv$kgrid_df, subtitle_txt, num_trials = rv$kgrid_ntrials,
      title_txt = if (is_cert) {
        "AP test — &#945;(u) sweep at the certified threshold <i>q</i><sub>cert</sub>"
      } else {
        "AP test — &#945;(u) sweep at the three-point threshold <i>q</i><sub>3pt</sub>"
      },
      # ±k are the calibration centres of the three-point rule AND the ends of
      # the certified interval, the same two points, named for the active rule.
      calib_name = if (is_cert) "certified interval ends (±k)" else "calibration centres (±k)"
    )
  })

  # Paper notation for the "Optimized parameters" box. HTML labels, rendered
  # with sanitize.text.function = identity below. The CSV column names stay,
  # only the display uses the paper notation.
  META_LABELS <- c(
    best_mu_prior_tuned   = "<i>m</i><sub>0,i</sub>",           # prior location
    best_N_init           = "<i>N</i><sub>init</sub>",          # burn-in
    best_tp               = "<i>c</i>",                          # Thall-Wathen tuning
    best_avg_ens          = "<i>p</i>* (= ENS / T)",             # patient benefit
    best_min_power        = "worst-case power (min<sub>u</sub>)",
    crit_combined         = "<i>q</i> (critical value)",
    best_max_alpha        = "&#945;<sub>max</sub>",              # max type-I error
    treatment_prior_shift = "treatment prior shift",
    Tsize                 = "<i>T</i>",
    run_in                = "run-in (adaptation start)",
    scenario_centers      = "scenario shifts <i>u</i>",
    scenario_powers       = "power per scenario",
    scenario_alphas       = "&#945; per scenario",
    # Certification grid (all plots). Both thresholds are listed side by side
    # so the box shows what the radio is switching between. Absent columns are
    # dropped below.
    crit_discrete_diagnostic  = "<i>q</i><sub>3pt</sub> (three-point rule)",
    crit_cert                 = "<i>q</i><sub>cert</sub> (certified, Lipschitz)",
    CERT                      = "CERT (bound on sup<sub>|<i>u</i>| &#8804; <i>k</i></sub> &#945;(<i>u</i>))",
    power_discrete_diagnostic = "worst-case power at <i>q</i><sub>3pt</sub>",
    final_min_power           = "worst-case power at <i>q</i><sub>cert</sub>",
    final_avg_ens             = "<i>p</i>* (= ENS / T)",
    screen_crit               = "<i>q</i><sub>end</sub> (threshold set by the search)",
    c_star                    = "<i>u</i>* (certificate worst-case shift, in &#963;)"
  )

  # Columns shown as p* = ENS / T instead of raw ENS.
  ENS_COLS <- c("best_avg_ens", "final_avg_ens")

  output$meta_tbl <- renderTable({
    row <- cell_row()
    if (is.null(row)) return(data.frame(Note = "No CSV row for this cell"))
    cols <- names(META_LABELS)
    cols <- cols[cols %in% names(row)]

    Tsize_val <- suppressWarnings(as.numeric(row[["Tsize"]]))
    labels <- unname(META_LABELS[cols])
    values <- vapply(cols, function(c) {
      if (c %in% ENS_COLS) {
        v <- suppressWarnings(as.numeric(row[[c]]))
        if (is.na(v) || is.na(Tsize_val) || Tsize_val == 0) as.character(row[[c]])
        else as.character(round(v / Tsize_val, 4))
      } else if (c == "c_star" && "true_sigma" %in% names(row)) {
        # c_star is stored in raw units, the paper's shift u is in units of sigma
        as.character(round(as.numeric(row[[c]]) / as.numeric(row[["true_sigma"]]), 4))
      } else {
        as.character(row[[c]])
      }
    }, character(1))
    data.frame(Parameter = labels, Value = values, row.names = NULL)
  }, sanitize.text.function = function(x) x)
}

################################################################################
# ── PART 2: Broad Simulation Study (App 2) ─────────────────────────────────
################################################################################

# ---- Config ----
# Both CSVs ship inside the package under simulation_studies/results/delivered/.
.RESULTS_MAIN_REL <- file.path("simulation_studies", "results", "delivered",
                               "simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new.csv")
.RESULTS_BURN_REL <- file.path("simulation_studies", "results", "delivered",
                               "simulation_prior_differences_unkv_burn_in_new_new.csv")

csv_path_main <- file.path(CODE_ROOT, .RESULTS_MAIN_REL)
csv_path_burn <- file.path(CODE_ROOT, .RESULTS_BURN_REL)

T_TOTAL   <- 140
ENS_MAX   <- 1.0
POWER_MAX <- 1.0

# ---- Helpers ----
ensure_tpp <- function(df) {
  if (!("tpp" %in% names(df))) {
    tpp_parsed <- str_match(df$Scenario_name %||% "", "tpp_([01])")[,2]
    df$tpp <- suppressWarnings(as.integer(tpp_parsed))
  }
  df$tpp[is.na(df$tpp)] <- 0L
  df$tpp <- as.integer(df$tpp)
  df
}
num <- function(x) suppressWarnings(as.numeric(x))
# Paper notation: prior location = m_{0,i} (italic Latin m, NOT μ).
MU_LABEL_HTML <- "<i>m</i><sub>0,i</sub>"
mu_filter_label <- function() HTML(paste0(MU_LABEL_HTML, " (filter):"))

# ---- Load ----
df_main_raw <- read_csv(csv_path_main, show_col_types = FALSE)
df_burn_raw <- read_csv(csv_path_burn, show_col_types = FALSE)

df_main_raw <- ensure_tpp(df_main_raw)
df_burn_raw <- ensure_tpp(df_burn_raw)
if ("MCSE_Power_Arlo" %in% names(df_burn_raw) && !("MCSE_Power_Allo" %in% names(df_burn_raw))) {
  df_burn_raw <- df_burn_raw %>% rename(MCSE_Power_Allo = MCSE_Power_Arlo)
}

# Upper end of the alpha axes: the largest upper end of a 95% MC interval
# (alpha + 1.96 MCSE) of any test in either study, rounded up to 0.001, so that no
# estimate or error bar is cut off (the Welch t-test exceeds 0.05).
ALPHA_PAIRS <- list(c("Alpha_Randomization_t", "MCSE_Alpha_Rand"), c("Alpha_Allo", "MCSE_Alpha_Allo"),
                    c("Alpha_TTest", "MCSE_Alpha_TTest"))
ALPHA_MAX <- ceiling(1000 * max(unlist(lapply(list(df_main_raw, df_burn_raw), function(d)
  lapply(ALPHA_PAIRS, function(pr) num(d[[pr[1]]]) + 1.96 * num(d[[pr[2]]])))), na.rm = TRUE)) / 1000
ALPHA_NOMINAL <- 0.025

# ---- Clean main dataset (Tab 1) ----
df_clean <- df_main_raw %>%
  mutate(
    tp = num(tp),
    m  = num(m),
    n  = num(n),
    ENS_HA = num(ENS_HA),
    pstar  = num(ENS_HA) / T_TOTAL,
    Power_Randomization_t = num(Power_Randomization_t),
    Power_TTest           = num(Power_TTest),
    Power_Allo            = num(Power_Allo),
    tpp = as.integer(tpp),
    Alpha_Randomization_t = num(Alpha_Randomization_t),
    Alpha_Allo            = num(Alpha_Allo),
    Alpha_TTest           = num(Alpha_TTest),
    MCSE_Power_Rand       = num(MCSE_Power_Rand),
    MCSE_Alpha_Rand       = num(MCSE_Alpha_Rand),
    MCSE_Power_TTest      = num(MCSE_Power_TTest),
    MCSE_Alpha_TTest      = num(MCSE_Alpha_TTest),
    MCSE_Power_Allo       = num(MCSE_Power_Allo),
    MCSE_Alpha_Allo       = num(MCSE_Alpha_Allo)
  )

tp_choices <- sort(unique(df_clean$tp))
m_choices  <- sort(unique(df_clean$m))
n_choices  <- sort(unique(df_clean$n))

# ---- Clean burn-in dataset (Tab 2) ----
df_burn_clean <- df_burn_raw %>%
  mutate(
    tp       = num(tp),
    m        = num(m),
    n        = num(n),
    N_init   = num(N_init),
    ENS_HA   = num(ENS_HA),
    pstar    = num(ENS_HA) / T_TOTAL,
    Power_Randomization_t = num(Power_Randomization_t),
    Power_TTest           = num(Power_TTest),
    Power_Allo            = num(Power_Allo),
    tpp      = as.integer(tpp),
    Alpha_Randomization_t = num(Alpha_Randomization_t),
    Alpha_Allo            = num(Alpha_Allo),
    Alpha_TTest           = num(Alpha_TTest),
    MCSE_Power_Rand       = num(MCSE_Power_Rand),
    MCSE_Alpha_Rand       = num(MCSE_Alpha_Rand),
    MCSE_Power_TTest      = num(MCSE_Power_TTest),
    MCSE_Alpha_TTest      = num(MCSE_Alpha_TTest),
    MCSE_Power_Allo       = num(MCSE_Power_Allo),
    MCSE_Alpha_Allo       = num(MCSE_Alpha_Allo)
  )

Ninit_choices <- sort(unique(df_burn_clean$N_init))

# Lower end of the p* axes: the smallest p* in either study, rounded down to 0.01
# (adverse priors push p* slightly below 0.5).
PSTAR_MIN <- floor(100 * min(df_clean$pstar, df_burn_clean$pstar, na.rm = TRUE)) / 100
m_choices_b   <- sort(unique(df_burn_clean$m))
n_choices_b   <- sort(unique(df_burn_clean$n))

# ---- Plot helpers ----
make_plotly_power_ens <- function(dat, x_var, x_lab, subtitle_txt, show_ttest = TRUE, src = NULL) {
  validate(need(nrow(dat) > 0, "No data for this selection."))
  dat <- dat %>%
    mutate(
      CI_Power_Rand  = 1.96 * MCSE_Power_Rand,
      CI_Power_TTest = 1.96 * MCSE_Power_TTest,
      CI_Power_Allo  = 1.96 * MCSE_Power_Allo
    )
  x <- dat[[x_var]]
  p <- if (is.null(src)) plot_ly() else plot_ly(source = src)

  p <- p %>% add_trace(data=dat, x=~x, y=~Power_Randomization_t,
                       type="scatter", mode="lines+markers",
                       name="Randomization test",
                       line=list(color="#d95f02"),
                       marker=list(color="#d95f02", size=5),
                       error_y=list(type="data",
                                    array=~CI_Power_Rand,
                                    color="#d95f02", thickness=2, width=4),
                       hovertemplate=paste0(x_lab,": %{x}<br>Randomization test: %{y:.3f}<extra></extra>"),
                       legendgroup="prt", yaxis="y1")

  if (show_ttest) {
    p <- p %>% add_trace(data=dat, x=~x, y=~Power_TTest,
                         type="scatter", mode="lines+markers",
                         name="Welch t-test",
                         line=list(color="#1b9e77", dash="dash"),
                         marker=list(color="#1b9e77", size=5),
                         error_y=list(type="data",
                                      array=~CI_Power_TTest,
                                      color="#1b9e77", thickness=2, width=4),
                         hovertemplate=paste0(x_lab,": %{x}<br>Welch t-test: %{y:.3f}<extra></extra>"),
                         legendgroup="ttest", yaxis="y1")
  }

  p <- p %>% add_trace(data=dat, x=~x, y=~Power_Allo,
                       type="scatter", mode="lines+markers",
                       name="AP test",
                       line=list(color="#1f78b4", dash="dot"),
                       marker=list(color="#1f78b4", size=5),
                       error_y=list(type="data",
                                    array=~CI_Power_Allo,
                                    color="#1f78b4", thickness=2, width=4),
                       hovertemplate=paste0(x_lab,": %{x}<br>AP test: %{y:.3f}<extra></extra>"),
                       legendgroup="allo", yaxis="y1")

  p <- p %>% add_trace(data=dat, x=~x, y=~pstar,
                       type="scatter", mode="lines+markers",
                       name="p*",
                       line=list(color="#e7298a"),
                       marker=list(color="#e7298a", size=5),
                       hovertemplate=paste0(x_lab,": %{x}<br>p*: %{y:.3f}<extra></extra>"),
                       legendgroup="ens", yaxis="y2")

  p %>% layout(
    title=list(text=paste0("Power and p*<br><sub>", subtitle_txt, "</sub>")),
    legend=list(orientation="h", x=0.02, y=-0.15),
    margin=list(l=60,r=60,b=80,t=60),
    xaxis=list(title=x_lab),
    yaxis=list(title="Power", range=c(0, POWER_MAX)),
    yaxis2=list(title="p*", overlaying="y", side="right", range=c(PSTAR_MIN, ENS_MAX), dtick=0.05, tickformat=".2f")
  )
}

# --- Type I error plot (no p*, no power) ---
make_plotly_alpha_only <- function(dat, x_var, x_lab, subtitle_txt, show_ttest = TRUE) {
  validate(need(nrow(dat) > 0, "No data for this selection."))
  dat <- dat %>%
    mutate(
      CI_Alpha_Rand  = 1.96 * MCSE_Alpha_Rand,
      CI_Alpha_Allo  = 1.96 * MCSE_Alpha_Allo,
      CI_Alpha_TTest = 1.96 * MCSE_Alpha_TTest
    )
  x <- dat[[x_var]]
  p <- plot_ly()

  p <- p %>% add_trace(
    data=dat, x=~x, y=~Alpha_Randomization_t,
    type="scatter", mode="lines+markers",
    name="Randomization test",
    line=list(color="#d95f02"),
    marker=list(color="#d95f02", size=5),
    error_y=list(type="data",
                 array=~CI_Alpha_Rand,
                 color="#d95f02", thickness=2, width=4),
    hovertemplate=paste0(x_lab,": %{x}<br>Randomization test: %{y:.4f}<extra></extra>"),
    legendgroup="a_randomization_test"
  )

  p <- p %>% add_trace(
    data=dat, x=~x, y=~Alpha_Allo,
    type="scatter", mode="lines+markers",
    name="AP test",
    line=list(color="#1f78b4", dash="dash"),
    marker=list(color="#1f78b4", size=5),
    error_y=list(type="data",
                 array=~CI_Alpha_Allo,
                 color="#1f78b4", thickness=2, width=4),
    hovertemplate=paste0(x_lab,": %{x}<br>AP test: %{y:.4f}<extra></extra>"),
    legendgroup="a_allo"
  )

  if (show_ttest) {
    p <- p %>% add_trace(
      data=dat, x=~x, y=~Alpha_TTest,
      type="scatter", mode="lines+markers",
      name="Welch t-test",
      line=list(color="#1b9e77", dash="dot"),
      marker=list(color="#1b9e77", size=5),
      error_y=list(type="data",
                   array=~CI_Alpha_TTest,
                   color="#1b9e77", thickness=2, width=4),
      hovertemplate=paste0(x_lab,": %{x}<br>Welch t-test: %{y:.4f}<extra></extra>"),
      legendgroup="a_ttest"
    )
  }

  p %>% layout(
    title=list(text=paste0("Type I error (all tests)<br><sub>", subtitle_txt, "</sub>")),
    legend=list(orientation="h", x=0.02, y=-0.15),
    margin=list(l=60,r=60,b=80,t=60),
    xaxis=list(title=x_lab),
    yaxis=list(title="Type I error", range=c(0, ALPHA_MAX)),
    shapes=list(list(type="line", x0=0, x1=1, xref="paper", y0=ALPHA_NOMINAL, y1=ALPHA_NOMINAL,
                     line=list(color="#8a97a3", width=2, dash="dash"))),
    annotations=list(list(x=1, y=ALPHA_NOMINAL, xref="paper", yref="y", xanchor="right",
                          yanchor="bottom", text=sprintf("nominal α = %.3f", ALPHA_NOMINAL),
                          showarrow=FALSE, font=list(color="#5a6c7d", size=11)))
  )
}

# Plain-text names for the verbatim info boxes (renderPrint shows no HTML).
PLAIN_X_LABEL <- c(tp = "c", m = "m_0,i", n = "ESS_0", N_init = "N_init")

make_slice_info <- function(dat, which_x, label_x) {
  rng <- function(v) paste0(range(v, na.rm=TRUE), collapse=" — ")
  cat("Rows:", nrow(dat), "\n",
      paste0(PLAIN_X_LABEL[[which_x]], " range: "), rng(dat[[which_x]]), "\n",
      "Randomization test power: [",
      sprintf("%.3f", min(dat$Power_Randomization_t, na.rm=TRUE)), ", ",
      sprintf("%.3f", max(dat$Power_Randomization_t, na.rm=TRUE)), "]\n",
      "Welch t-test power: [",
      sprintf("%.3f", min(dat$Power_TTest, na.rm=TRUE)), ", ",
      sprintf("%.3f", max(dat$Power_TTest, na.rm=TRUE)), "]\n",
      "AP test power: [",
      sprintf("%.3f", min(dat$Power_Allo, na.rm=TRUE)), ", ",
      sprintf("%.3f", max(dat$Power_Allo, na.rm=TRUE)), "]\n",
      "p*: [",
      sprintf("%.3f", min(dat$pstar, na.rm=TRUE)), ", ",
      sprintf("%.3f", max(dat$pstar, na.rm=TRUE)), "]\n", sep="")
}

# UI component for tab 2 (nested tabs)
sim_study_tab_ui <- function() {
  tabsetPanel(
    id = "tabs",

    # Sub-tab: power and p* (randomization t-test vs Welch t-test)
    tabPanel(
      title = tagList(icon("sliders"), HTML("<i>c</i>, <i>m</i><sub>0,i</sub>, ESS<sub>0</sub>")),
      sidebarLayout(
        sidebarPanel(
          radioButtons("x_axis", "X-axis:",
                       choiceNames=list(HTML("<i>c</i>"), HTML(MU_LABEL_HTML), HTML("ESS<sub>0</sub>")),
                       choiceValues=c("tp", "m", "n"),
                       selected="tp", inline=TRUE),
          conditionalPanel(
            "input.x_axis == 'tp'",
            selectInput("m_filter_tp", mu_filter_label(), choices=m_choices, selected=m_choices[1]),
            selectInput("n_filter_tp", HTML("ESS<sub>0</sub> (filter):"), choices=n_choices, selected=n_choices[1])
          ),
          conditionalPanel(
            "input.x_axis == 'm'",
            selectInput("tp_filter_m", HTML("<i>c</i> (filter):"), choices=tp_choices, selected=tp_choices[1]),
            selectInput("n_filter_m",  HTML("ESS<sub>0</sub> (filter):"),  choices=n_choices, selected=n_choices[1])
          ),
          conditionalPanel(
            "input.x_axis == 'n'",
            selectInput("tp_filter_n", HTML("<i>c</i> (filter):"), choices=tp_choices, selected=tp_choices[1]),
            selectInput("m_filter_n",  mu_filter_label(), choices=m_choices,  selected=m_choices[1])
          ),
          tags$hr(),
          checkboxInput("show_ttest", "Show t-test", TRUE),
          helpText("p* on the right axis."),
          tags$hr(),
          h5(icon("chart-bar"), "AP test statistic: H0 vs H1"),
          strong("Selected scenario:"),
          verbatimTextOutput("apstat_sel_tmn"),
          selectInput("nsim_tmn", "Simulations",
                      choices = c(1000, 2000, 5000, 10000, 25000, 50000),
                      selected = 10000),
          checkboxInput("force_tmn", "Recompute (ignore cache)", FALSE),
          actionButton("go_apstat_tmn", "Compute", class = "btn-primary"),
          verbatimTextOutput("apstat_status_tmn"),
          helpText("Click a point in the left plot → 'Compute'.",
                   "Serial, no plots (~6 s at 1000, ~10 s at 50000), then cached."),
          scengrid_sidebar_ui("tmn")
        ),
        mainPanel(
          fluidRow(
            column(6, h4("Power & p*"),
                   plotlyOutput("plt_tpp0", height = "540px"), br(),
                   verbatimTextOutput("info_tpp0")),
            column(6, h4("AP test statistic: H0 vs H1 (selected scenario)"),
                   plotlyOutput("apstat_plot_tmn", height = "540px"))
          ),
          scengrid_main_ui("tmn")
        )
      )
    ),

    # Sub-tab: alpha (all tests)
    tabPanel(
      title = tagList(icon("percent"), "Alpha"),
      sidebarLayout(
        sidebarPanel(
          radioButtons("x_axis_a", "X-axis:",
                       choiceNames=list(HTML("<i>c</i>"), HTML(MU_LABEL_HTML), HTML("ESS<sub>0</sub>")),
                       choiceValues=c("tp", "m", "n"),
                       selected="tp", inline=TRUE),
          conditionalPanel(
            "input.x_axis_a == 'tp'",
            selectInput("m_filter_tp_a", mu_filter_label(), choices=m_choices, selected=m_choices[1]),
            selectInput("n_filter_tp_a", HTML("ESS<sub>0</sub> (filter):"), choices=n_choices, selected=n_choices[1])
          ),
          conditionalPanel(
            "input.x_axis_a == 'm'",
            selectInput("tp_filter_m_a", HTML("<i>c</i> (filter):"), choices=tp_choices, selected=tp_choices[1]),
            selectInput("n_filter_m_a",  HTML("ESS<sub>0</sub> (filter):"),  choices=n_choices, selected=n_choices[1])
          ),
          conditionalPanel(
            "input.x_axis_a == 'n'",
            selectInput("tp_filter_n_a", HTML("<i>c</i> (filter):"), choices=tp_choices, selected=tp_choices[1]),
            selectInput("m_filter_n_a",  mu_filter_label(), choices=m_choices,  selected=m_choices[1])
          ),
          tags$hr(),
          checkboxInput("show_ttest_a", "Show t-test", TRUE),
        ),
        mainPanel(
          fluidRow(
            column(12, plotlyOutput("plt_alpha_tpp0", height="520px"))
          )
        )
      )
    ),

    # Sub-tab: burn-in (power and p*, randomization t-test vs Welch t-test)
    tabPanel(
      title = tagList(icon("hourglass-half"), HTML("<i>N</i><sub>init</sub>")),
      sidebarLayout(
        sidebarPanel(
          radioButtons(
            inputId  = "x_axis_b",
            label    = "X-axis:",
            choiceNames  = list(HTML(MU_LABEL_HTML), HTML("ESS<sub>0</sub>"), HTML("<i>N</i><sub>init</sub>")),
            choiceValues = c("m", "n", "Burn_in"),
            selected = "m",
            inline   = TRUE
          ),
          conditionalPanel(
            condition = "input.x_axis_b == 'm'",
            selectInput("n_filter_m_b",     HTML("ESS<sub>0</sub> (filter):"), choices=n_choices_b, selected=n_choices_b[1]),
            selectInput("Ninit_filter_m_b", HTML("<i>N</i><sub>init</sub> (filter):"), choices=Ninit_choices, selected=Ninit_choices[1])
          ),
          conditionalPanel(
            condition = "input.x_axis_b == 'n'",
            selectInput("m_filter_n_b",     mu_filter_label(), choices=m_choices_b, selected=m_choices_b[1]),
            selectInput("Ninit_filter_n_b", HTML("<i>N</i><sub>init</sub> (filter):"), choices=Ninit_choices, selected=Ninit_choices[1])
          ),
          conditionalPanel(
            condition = "input.x_axis_b == 'Burn_in'",
            selectInput("m_filter_Ninit_b", mu_filter_label(), choices=m_choices_b, selected=m_choices_b[1]),
            selectInput("n_filter_Ninit_b", HTML("ESS<sub>0</sub> (filter):"), choices=n_choices_b, selected=n_choices_b[1])
          ),
          tags$hr(),
          checkboxInput("show_ttest_b", "Show t-test", value = TRUE),
          helpText("p* on the right axis."),
          tags$hr(),
          h5(icon("chart-bar"), "AP test statistic: H0 vs H1"),
          strong("Selected scenario:"),
          verbatimTextOutput("apstat_sel_burn"),
          selectInput("nsim_burn", "Simulations",
                      choices = c(1000, 2000, 5000, 10000, 25000, 50000),
                      selected = 10000),
          checkboxInput("force_burn", "Recompute (ignore cache)", FALSE),
          actionButton("go_apstat_burn", "Compute", class = "btn-primary"),
          verbatimTextOutput("apstat_status_burn"),
          helpText("Click a point in the left plot → 'Compute'.",
                   "c is fixed = 1 here (as in the N_init study)."),
          scengrid_sidebar_ui("burn")
        ),
        mainPanel(
          fluidRow(
            column(6, h4("Power & p*"),
                   plotlyOutput("power_plot_b_tpp0", height = "540px"), br(),
                   verbatimTextOutput("slice_info_b_tpp0")),
            column(6, h4("AP test statistic: H0 vs H1 (selected scenario)"),
                   plotlyOutput("apstat_plot_burn", height = "540px"))
          ),
          scengrid_main_ui("burn")
        )
      )
    ),

    # Sub-tab: type I error, burn-in
    tabPanel(
      title = tagList(icon("percent"), HTML("Alpha (<i>N</i><sub>init</sub>)")),
      sidebarLayout(
        sidebarPanel(
          radioButtons(
            inputId  = "x_axis_ab",
            label    = "X-axis:",
            choiceNames  = list(HTML(MU_LABEL_HTML), HTML("ESS<sub>0</sub>"), HTML("<i>N</i><sub>init</sub>")),
            choiceValues = c("m", "n", "Burn_in"),
            selected = "m",
            inline   = TRUE
          ),
          conditionalPanel(
            condition = "input.x_axis_ab == 'm'",
            selectInput("n_filter_m_ab",     HTML("ESS<sub>0</sub> (filter):"), choices=n_choices_b, selected=n_choices_b[1]),
            selectInput("Ninit_filter_m_ab", HTML("<i>N</i><sub>init</sub> (filter):"), choices=Ninit_choices, selected=Ninit_choices[1])
          ),
          conditionalPanel(
            condition = "input.x_axis_ab == 'n'",
            selectInput("m_filter_n_ab",     mu_filter_label(), choices=m_choices_b, selected=m_choices_b[1]),
            selectInput("Ninit_filter_n_ab", HTML("<i>N</i><sub>init</sub> (filter):"), choices=Ninit_choices, selected=Ninit_choices[1])
          ),
          conditionalPanel(
            condition = "input.x_axis_ab == 'Burn_in'",
            selectInput("m_filter_Ninit_ab", mu_filter_label(), choices=m_choices_b, selected=m_choices_b[1]),
            selectInput("n_filter_Ninit_ab", HTML("ESS<sub>0</sub> (filter):"), choices=n_choices_b, selected=n_choices_b[1])
          ),
          tags$hr(),
          checkboxInput("show_ttest_ab", "Show t-test", value = TRUE),
        ),
        mainPanel(
          fluidRow(
            column(12, plotlyOutput("alpha_plot_ab_tpp0", height="520px"))
          )
        )
      )
    )
  )
}

# server logic for Tab 2
sim_study_server <- function(input, output, session) {

  # ---- tp,m,n slices (power and p*) ----
  slices <- reactive({
    base <- df_clean %>%
      select(tp, m, n, tpp, pstar,
             Power_Randomization_t, Power_TTest, Power_Allo,
             MCSE_Power_Rand, MCSE_Power_TTest, MCSE_Power_Allo)

    if (input$x_axis == "tp") {
      base <- base %>% filter(m == input$m_filter_tp, n == input$n_filter_tp) %>% arrange(tp)
      list(x="tp", xlab="c",
           sub=paste0(MU_LABEL_HTML, " = ", input$m_filter_tp,
                      ", ESS<sub>0</sub> = ", input$n_filter_tp,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    } else if (input$x_axis == "m") {
      base <- base %>% filter(tp == input$tp_filter_m, n == input$n_filter_m) %>% arrange(m)
      list(x="m", xlab=MU_LABEL_HTML,
           sub=paste0("c = ", input$tp_filter_m,
                      ", ESS<sub>0</sub> = ", input$n_filter_m,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    } else {
      base <- base %>% filter(tp == input$tp_filter_n, m == input$m_filter_n) %>% arrange(n)
      list(x="n", xlab="ESS<sub>0</sub>",
           sub=paste0("c = ", input$tp_filter_n,
                      ", ", MU_LABEL_HTML, " = ", input$m_filter_n,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    }
  })

  output$plt_tpp0 <- renderPlotly({
    s <- slices()
    make_plotly_power_ens(s$d0, s$x, s$xlab, s$sub, show_ttest=input$show_ttest, src="src_tmn")
  })

  output$info_tpp0 <- renderPrint({
    s <- slices(); if (nrow(s$d0)==0) return(invisible()); make_slice_info(s$d0, s$x, s$xlab)
  })

  # ---- Alpha slices (all tests) ----
  slices_alpha <- reactive({
    base <- df_clean %>%
      select(tp, m, n, tpp,
             Alpha_Randomization_t, Alpha_Allo, Alpha_TTest,
             MCSE_Alpha_Rand, MCSE_Alpha_Allo, MCSE_Alpha_TTest)

    if (input$x_axis_a == "tp") {
      base <- base %>% filter(m == input$m_filter_tp_a, n == input$n_filter_tp_a) %>% arrange(tp)
      list(x="tp", xlab="c",
           sub=paste0(MU_LABEL_HTML, " = ", input$m_filter_tp_a,
                      ", ESS<sub>0</sub> = ", input$n_filter_tp_a,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    } else if (input$x_axis_a == "m") {
      base <- base %>% filter(tp == input$tp_filter_m_a, n == input$n_filter_m_a) %>% arrange(m)
      list(x="m", xlab=MU_LABEL_HTML,
           sub=paste0("c = ", input$tp_filter_m_a,
                      ", ESS<sub>0</sub> = ", input$n_filter_m_a,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    } else {
      base <- base %>% filter(tp == input$tp_filter_n_a, m == input$m_filter_n_a) %>% arrange(n)
      list(x="n", xlab="ESS<sub>0</sub>",
           sub=paste0("c = ", input$tp_filter_n_a,
                      ", ", MU_LABEL_HTML, " = ", input$m_filter_n_a,
                      ", ESS<sub>1</sub> = 2, N<sub>init</sub> = 4, T = 140"),
           d0=filter(base, tpp==0L))
    }
  })

  output$plt_alpha_tpp0 <- renderPlotly({
    s <- slices_alpha()
    make_plotly_alpha_only(s$d0, s$x, s$xlab, s$sub, show_ttest=input$show_ttest_a)
  })

  # ---- Burn-in (power and p*) ----
  make_slices_b <- reactive({
    base <- df_burn_clean %>%
      select(N_init, m, n, tpp, pstar,
             Power_Randomization_t, Power_TTest, Power_Allo,
             MCSE_Power_Rand, MCSE_Power_TTest, MCSE_Power_Allo)

    if (input$x_axis_b == "m") {
      base <- base %>%
        filter(n == input$n_filter_m_b, N_init == input$Ninit_filter_m_b) %>%
        arrange(m)
      list(
        x="m", xlab=MU_LABEL_HTML,
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ESS<sub>0</sub> = ", input$n_filter_m_b,
                   ", ESS<sub>1</sub> = 2, N<sub>init</sub> = ", input$Ninit_filter_m_b,
                   ", T = 140")
      )
    } else if (input$x_axis_b == "n") {
      base <- base %>%
        filter(m == input$m_filter_n_b, N_init == input$Ninit_filter_n_b) %>%
        arrange(n)
      list(
        x="n", xlab="ESS<sub>0</sub>",
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ", MU_LABEL_HTML, " = ", input$m_filter_n_b,
                   ", ESS<sub>1</sub> = 2, N<sub>init</sub> = ", input$Ninit_filter_n_b,
                   ", T = 140")
      )
    } else {
      base <- base %>%
        filter(m == input$m_filter_Ninit_b, n == input$n_filter_Ninit_b) %>%
        arrange(N_init)
      list(
        x="N_init", xlab="N<sub>init</sub>",
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ", MU_LABEL_HTML, " = ", input$m_filter_Ninit_b,
                   ", ESS<sub>0</sub> = ", input$n_filter_Ninit_b,
                   ", ESS<sub>1</sub> = 2, T = 140")
      )
    }
  })

  output$power_plot_b_tpp0 <- renderPlotly({
    s <- make_slices_b()
    make_plotly_power_ens(s$d0, s$x, s$xlab, s$sub, show_ttest=input$show_ttest_b, src="src_burn")
  })

  output$slice_info_b_tpp0 <- renderPrint({
    s <- make_slices_b(); dat <- s$d0
    if (nrow(dat) == 0) return(invisible())
    make_slice_info(dat, s$x, s$xlab)
  })

  # ---- Alpha Burn-in ----
  make_slices_ab <- reactive({
    base <- df_burn_clean %>%
      select(N_init, m, n, tpp,
             Alpha_Randomization_t, Alpha_Allo, Alpha_TTest,
             MCSE_Alpha_Rand, MCSE_Alpha_Allo, MCSE_Alpha_TTest)

    if (input$x_axis_ab == "m") {
      base <- base %>%
        filter(n == input$n_filter_m_ab, N_init == input$Ninit_filter_m_ab) %>%
        arrange(m)
      list(
        x="m", xlab=MU_LABEL_HTML,
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ESS<sub>0</sub> = ", input$n_filter_m_ab,
                   ", ESS<sub>1</sub> = 2, N<sub>init</sub> = ", input$Ninit_filter_m_ab,
                   ", T = 140")
      )
    } else if (input$x_axis_ab == "n") {
      base <- base %>%
        filter(m == input$m_filter_n_ab, N_init == input$Ninit_filter_n_ab) %>%
        arrange(n)
      list(
        x="n", xlab="ESS<sub>0</sub>",
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ", MU_LABEL_HTML, " = ", input$m_filter_n_ab,
                   ", ESS<sub>1</sub> = 2, N<sub>init</sub> = ", input$Ninit_filter_n_ab,
                   ", T = 140")
      )
    } else {
      base <- base %>%
        filter(m == input$m_filter_Ninit_ab, n == input$n_filter_Ninit_ab) %>%
        arrange(N_init)
      list(
        x="N_init", xlab="N<sub>init</sub>",
        d0=filter(base, tpp==0L),
        sub=paste0("c = 1, ", MU_LABEL_HTML, " = ", input$m_filter_Ninit_ab,
                   ", ESS<sub>0</sub> = ", input$n_filter_Ninit_ab,
                   ", ESS<sub>1</sub> = 2, T = 140")
      )
    }
  })

  output$alpha_plot_ab_tpp0 <- renderPlotly({
    s <- make_slices_ab()
    make_plotly_alpha_only(s$d0, s$x, s$xlab, s$sub, show_ttest=input$show_ttest_ab)
  })

  # ──────────────────────────────────────────────────────────────────────────
  # AP test statistic H0/H1 of the scenario chosen by a Plotly click (tab "tp,m,n")
  # ──────────────────────────────────────────────────────────────────────────
  # A click on the left plot gives the x location, which with the active filters gives
  # (c, m_{0,i}, ESS_0). N_init is fixed at 4 and ESS_1 at 2 in the c study.
  # The scenario is resolved once, at the click, from the axis and filters active
  # then, and cleared as soon as the axis or a filter changes: plotly keeps the
  # last click, and reading it again under a new axis would mix up the values.
  # priority = "event" makes a repeated click on the same point count again.
  apstat_sel_tmn <- reactiveVal(NULL)
  observeEvent(event_data("plotly_click", source = "src_tmn", priority = "event"), {
    ed <- event_data("plotly_click", source = "src_tmn", priority = "event")
    if (is.null(ed) || nrow(ed) == 0) return(invisible())
    xv <- ed$x[1]
    s  <- slices()
    if (!any(abs(s$d0[[s$x]] - xv) < 1e-9)) return(invisible())
    apstat_sel_tmn(if (input$x_axis == "tp") {
      list(tp = as.numeric(xv), m = as.numeric(input$m_filter_tp),
           n = as.integer(input$n_filter_tp), N_init = 4L)
    } else if (input$x_axis == "m") {
      list(tp = as.numeric(input$tp_filter_m), m = as.numeric(xv),
           n = as.integer(input$n_filter_m), N_init = 4L)
    } else {
      list(tp = as.numeric(input$tp_filter_n), m = as.numeric(input$m_filter_n),
           n = as.integer(xv), N_init = 4L)
    })
  })
  observeEvent(list(input$x_axis, input$m_filter_tp, input$n_filter_tp, input$tp_filter_m,
                    input$n_filter_m, input$tp_filter_n, input$m_filter_n),
               apstat_sel_tmn(NULL), ignoreInit = TRUE)

  output$apstat_sel_tmn <- renderText({
    s <- apstat_sel_tmn()
    if (is.null(s)) return("(none yet — click a point on the left)")
    sprintf("c=%s, m_{0,i}=%s, ESS_0=%d, ESS_1=2, N_init=%d",
            format(s$tp), format(s$m), s$n, s$N_init)
  })

  rv_tmn <- reactiveValues(df = NULL, scen = "", msg = "Select a scenario and click 'Compute'.")

  observeEvent(input$go_apstat_tmn, {
    s <- apstat_sel_tmn()
    if (is.null(s)) {
      rv_tmn$df <- NULL; rv_tmn$msg <- "No scenario selected (click a point on the left)."
      return(invisible())
    }
    outp <- apstat_data_path(s$tp, s$m, s$n, s$N_init, input$nsim_tmn, 1)
    withProgress(message = "Julia computing H0/H1…", value = NULL, {
      r <- run_apstat(s$tp, s$m, s$n, s$N_init, input$nsim_tmn, 1, outp,
                      force = isTRUE(input$force_tmn))
    })
    rv_tmn$msg  <- r$msg
    rv_tmn$scen <- sprintf("c = %s, m_0,i = %s, ESS_0 = %d, ESS_1 = 2, N_init = %d", format(s$tp), format(s$m), s$n, s$N_init)
    rv_tmn$df   <- if (r$ok) tryCatch(read_csv(outp, show_col_types = FALSE),
                                      error = function(e) NULL) else NULL
  })

  output$apstat_status_tmn <- renderText({ rv_tmn$msg })
  output$apstat_plot_tmn <- renderPlotly({
    validate(need(!is.null(rv_tmn$df), "No plot yet."))
    make_apstat_plotly(rv_tmn$df, rv_tmn$scen)
  })

  # ──────────────────────────────────────────────────────────────────────────
  # AP test statistic H0/H1 of the scenario chosen by a Plotly click (tab "Burn-in").
  # c is fixed at 1 here, N_init comes from the axis or filter.
  # ──────────────────────────────────────────────────────────────────────────
  # Same rule as in the c / m / ESS_0 tab: resolved at the click, cleared when the
  # axis or a filter changes.
  apstat_sel_burn <- reactiveVal(NULL)
  observeEvent(event_data("plotly_click", source = "src_burn", priority = "event"), {
    ed <- event_data("plotly_click", source = "src_burn", priority = "event")
    if (is.null(ed) || nrow(ed) == 0) return(invisible())
    xv <- ed$x[1]
    s  <- make_slices_b()
    if (!any(abs(s$d0[[s$x]] - xv) < 1e-9)) return(invisible())
    apstat_sel_burn(if (input$x_axis_b == "m") {
      list(tp = 1, m = as.numeric(xv), n = as.integer(input$n_filter_m_b),
           N_init = as.integer(input$Ninit_filter_m_b))
    } else if (input$x_axis_b == "n") {
      list(tp = 1, m = as.numeric(input$m_filter_n_b), n = as.integer(xv),
           N_init = as.integer(input$Ninit_filter_n_b))
    } else {  # x_axis_b == "Burn_in" -> x is N_init
      list(tp = 1, m = as.numeric(input$m_filter_Ninit_b),
           n = as.integer(input$n_filter_Ninit_b), N_init = as.integer(xv))
    })
  })
  observeEvent(list(input$x_axis_b, input$n_filter_m_b, input$Ninit_filter_m_b, input$m_filter_n_b,
                    input$Ninit_filter_n_b, input$m_filter_Ninit_b, input$n_filter_Ninit_b),
               apstat_sel_burn(NULL), ignoreInit = TRUE)

  output$apstat_sel_burn <- renderText({
    s <- apstat_sel_burn()
    if (is.null(s)) return("(none yet — click a point on the left)")
    sprintf("c=1, m_{0,i}=%s, ESS_0=%d, ESS_1=2, N_init=%d", format(s$m), s$n, s$N_init)
  })

  rv_burn <- reactiveValues(df = NULL, scen = "", msg = "Select a scenario and click 'Compute'.")

  observeEvent(input$go_apstat_burn, {
    s <- apstat_sel_burn()
    if (is.null(s)) {
      rv_burn$df <- NULL; rv_burn$msg <- "No scenario selected (click a point on the left)."
      return(invisible())
    }
    outp <- apstat_data_path(s$tp, s$m, s$n, s$N_init, input$nsim_burn, 1)
    withProgress(message = "Julia computing H0/H1…", value = NULL, {
      r <- run_apstat(s$tp, s$m, s$n, s$N_init, input$nsim_burn, 1, outp,
                      force = isTRUE(input$force_burn))
    })
    rv_burn$msg  <- r$msg
    rv_burn$scen <- sprintf("c = %s, m_0,i = %s, ESS_0 = %d, ESS_1 = 2, N_init = %d", format(s$tp), format(s$m), s$n, s$N_init)
    rv_burn$df   <- if (r$ok) tryCatch(read_csv(outp, show_col_types = FALSE),
                                       error = function(e) NULL) else NULL
  })

  output$apstat_status_burn <- renderText({ rv_burn$msg })
  output$apstat_plot_burn <- renderPlotly({
    validate(need(!is.null(rv_burn$df), "No plot yet."))
    make_apstat_plotly(rv_burn$df, rv_burn$scen)
  })

  # ──────────────────────────────────────────────────────────────────────────
  # Deviation sweep α(u), one per study sub-tab, fed by the same scenario
  # selection as the H0/H1 histogram above, so histogram and sweep can never
  # describe different cells.
  # ──────────────────────────────────────────────────────────────────────────
  scengrid_server(input, output, session, "tmn",  apstat_sel_tmn)
  scengrid_server(input, output, session, "burn", apstat_sel_burn)
}

################################################################################
# ── UI in the UR design plus combined server ─────────────────────────────────
################################################################################
# opt_scenarios_tab_ui() and sim_study_tab_ui() provide the controls and plots.
# Here only the UR frame is added around them.
ui <- fluidPage(
  theme = ur_theme,
  tags$head(tags$style(HTML(ur_css))),
  ur_header,
  tabsetPanel(
    id = "top_tabs",
    tabPanel(tagList(icon("bullseye"), "Optimized Scenarios"), opt_scenarios_tab_ui()),
    tabPanel(tagList(icon("chart-line"), "Simulation Study"),  sim_study_tab_ui())
  ),
  ur_footer
)

server <- function(input, output, session) {
  opt_scenarios_server(input, output, session)
  sim_study_server(input, output, session)
}

shinyApp(ui, server)
