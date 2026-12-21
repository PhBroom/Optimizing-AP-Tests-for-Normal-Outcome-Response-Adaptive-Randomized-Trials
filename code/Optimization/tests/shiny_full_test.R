################################################################################
# shiny_full_test.R: functional test of the whole Shiny app
#
# Drives code/shiny_app/ur_design_proposal/app.R through shiny::testServer with a
# complete input state and checks every output and the effect of every user
# parameter, one parameter at a time from a base state, numerically against the
# delivered CSVs. Covers the Julia-backed outputs (certified-cell PNGs, alpha(u)
# sweeps, H0/H1 histograms, deviation sweeps) and the plot-click selection. The
# purely CSV-based study plots are only rendered here for the visual review.
#
# Every PNG and every plotly payload is copied to OUT_DIR for the visual review.
# Cache files the run adds to the app's figure cache are moved to OUT_DIR at the
# end, so the app's cache is left as it was.
#
# Run (Julia renderers use the app's 8 workers): via SLURM,
#   cd code/Optimization && sbatch tests/slurm_shiny_full_test.sh
################################################################################

## ---- Parameters -------------------------------------------------------------
BASE_K        <- 0.1          # base certified cell
BASE_ESS      <- 2
EXTRA_CELLS   <- list(c(1.0, 10), c(0.5, 6))   # further cells for the PNG kinds
SEED_ALT      <- 2            # second seed: an independent re-measurement
KGRID_SMALL   <- list(umax = 1.0, ustep = 0.5, nt = 2000)    # cheap sweep for parameter effects
KGRID_DEFAULT <- list(umax = 5.0, ustep = 0.2, nt = 10000)   # the app's defaults
NSIM_VALUES   <- c(1000, 2000)                               # H0/H1 histogram sizes
SCEN_SMALL    <- list(umax = 0.5, ustep = 0.25, nt = 2000, seed = 1)
SCEN_ALT_SEED <- 2
ALPHA         <- 0.025

# jsonlite and tools are used with their prefix only: attaching jsonlite would mask
# shiny::validate() (jsonlite::validate(txt)) for the app's own code.
suppressPackageStartupMessages({ library(shiny); library(plotly) })
fromJSON <- jsonlite::fromJSON; toJSON <- jsonlite::toJSON; md5sum <- tools::md5sum

args_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
REPO    <- normalizePath(file.path(dirname(normalizePath(args_file[1])), "..", "..", ".."))
APP     <- file.path(REPO, "code", "shiny_app", "ur_design_proposal")
OUT_DIR <- file.path(REPO, "code", "shiny_app", "results", "generated", "full_test")
unlink(OUT_DIR, recursive = TRUE); dir.create(OUT_DIR, recursive = TRUE)
setwd(APP)

env <- new.env()
suppressMessages(sys.source("app.R", envir = env))
FIG_DIR <- env$CERT_FIG_DIR
cache_before <- list.files(FIG_DIR)
cert <- read.csv(env$CERT_CSV, stringsAsFactors = FALSE)
cert_row <- function(k, ess) cert[abs(cert$k - k) < 1e-9 & cert$prior_ess_2 == ess, ][1, ]

## ---- Result log -------------------------------------------------------------
results <- data.frame(area = character(), check = character(), status = character(),
                      detail = character(), stringsAsFactors = FALSE)
rec <- function(area, check, ok, detail = "") {
  status <- if (isTRUE(ok)) "PASS" else "FAIL"
  results[nrow(results) + 1, ] <<- list(area, check, status, as.character(detail))
  cat(sprintf("%s  [%s] %s  %s\n", status, area, check, detail))
}
try_out <- function(expr) tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "test_error"))
is_err  <- function(x) inherits(x, "test_error")

widget <- function(x) {                      # plotly payload -> list(data, layout)
  if (is_err(x)) return(NULL)
  w <- fromJSON(x, simplifyVector = FALSE)$x
  list(data = w$data, layout = w$layout, raw = x)
}
num_vec <- function(v) as.numeric(unlist(v))
title_of <- function(w) w$layout$title$text %||% ""
save_widget <- function(w, name) if (!is.null(w)) writeLines(w$raw, file.path(OUT_DIR, paste0(name, ".json")))
html_of <- function(x) if (is.list(x)) as.character(x$html) else as.character(x)
option_values <- function(html) as.numeric(regmatches(html, gregexpr('(?<=value=")[^"]+', html, perl = TRUE))[[1]])
`%||%` <- function(a, b) if (is.null(a)) b else a

app <- shinyAppDir(APP)

################################################################################
# Tab 1: Optimized Scenarios
################################################################################
testServer(app, {
  A <- "tab1"
  session$setInputs(kind = "ap|h0", seed = 1, force = FALSE, crit_rule = "cert",
                    kmax_grid = KGRID_SMALL$umax, kstep_grid = KGRID_SMALL$ustep,
                    ntrials_grid = KGRID_SMALL$nt)

  # -- k and ESS_0 selectors: choices come from the certification CSV ----------
  k_vals <- option_values(html_of(output$k_ui))
  rec(A, "k selector lists the 10 radii of the CSV", identical(k_vals, sort(unique(cert$k))),
      paste(k_vals, collapse = " "))
  ess_ok <- TRUE
  for (k in sort(unique(cert$k))) {
    session$setInputs(k = as.character(k))
    e <- option_values(html_of(output$ess_ui))
    ess_ok <- ess_ok && isTRUE(all.equal(e, as.numeric(sort(unique(cert$prior_ess_2[abs(cert$k - k) < 1e-9])))))
  }
  rec(A, "ESS_0 selector follows k (9 values for each of the 10 radii)", ess_ok)

  # -- parameter table for all 90 cells ----------------------------------------
  meta_ok <- 0; meta_bad <- character()
  for (i in seq_len(nrow(cert))) {
    r <- cert[i, ]
    session$setInputs(k = as.character(r$k), ess = as.character(r$prior_ess_2))
    h <- output$meta_tbl
    want <- c(as.character(r$crit_cert), as.character(r$crit_discrete_diagnostic),
              as.character(r$CERT), as.character(r$best_N_init),
              as.character(round(r$final_avg_ens / r$Tsize, 4)))
    if (all(vapply(want, function(w) grepl(w, h, fixed = TRUE), logical(1)))) meta_ok <- meta_ok + 1
    else meta_bad <- c(meta_bad, sprintf("k=%s/ESS=%s", r$k, r$prior_ess_2))
  }
  rec(A, "parameter table shows the CSV row of each of the 90 cells (q_cert, q_3pt, CERT, N_init, p*)",
      meta_ok == nrow(cert), sprintf("%d/%d %s", meta_ok, nrow(cert), paste(head(meta_bad, 5), collapse = " ")))
  r0 <- cert_row(cert$k[nrow(cert)], cert$prior_ess_2[nrow(cert)])
  h <- output$meta_tbl
  rec(A, "parameter table lists q_end (screen_crit) and u* = c*/sigma",
      grepl("<sub>end</sub>", h, fixed = TRUE) && grepl(as.character(r0$screen_crit), h, fixed = TRUE) &&
        grepl(as.character(round(r0$c_star / r0$true_sigma, 4)), h, fixed = TRUE) &&
        !grepl("sup<sub>c</sub>", h, fixed = TRUE))

  # -- titles for every plot type and rule --------------------------------------
  session$setInputs(k = as.character(BASE_K), ess = as.character(BASE_ESS))
  for (kind in names(env$PLOT_TYPES)) {
    for (rule in c("cert", "3pt")) {
      session$setInputs(kind = kind, crit_rule = rule)
      t <- output$plot_title
      kd <- strsplit(kind, "|", fixed = TRUE)[[1]][2]
      has_rule <- kd %in% env$CRIT_RULE_KINDS
      expect_rule <- if (has_rule) env$crit_rule_label(rule) else NA
      ok <- grepl(env$PLOT_TYPES[[kind]]$label, t, fixed = TRUE) &&
        (if (has_rule) grepl(expect_rule, t, fixed = TRUE) else !grepl("q_", t, fixed = TRUE))
      rec(A, sprintf("title for %s / rule %s", kind, rule), ok, t)
    }
  }

  # -- PNG kinds: h0, h0ha, ens ---------------------------------------------------
  run_png <- function(kind, k, ess, rule, seed = 1, force = FALSE) {
    session$setInputs(kind = kind, k = as.character(k), ess = as.character(ess),
                      crit_rule = rule, seed = seed, force = force)
    session$setInputs(go = (input$go %||% 0) + 1)
    img <- try_out(output$plot_img)        # testServer returns the image inline (data URI)
    kd <- strsplit(kind, "|", fixed = TRUE)[[1]][2]
    rule_eff <- if (kd %in% env$CRIT_RULE_KINDS) rule else "cert"
    path <- env$cert_fig_path(env$PLOT_TYPES[[kind]]$prefix, k, ess, seed, rule_eff)
    list(status = output$status, img = img,
         path = if (!is_err(img) && file.exists(path)) path else NA_character_)
  }
  md5 <- function(p) if (!is.na(p) && file.exists(p)) unname(md5sum(p)) else NA_character_
  keep_png <- function(r, name) if (!is.na(r$path) && file.exists(r$path))
    file.copy(r$path, file.path(OUT_DIR, paste0(name, ".png")), overwrite = TRUE)

  png <- list()
  for (kind in c("ap|h0", "ap|h0ha", "ap|ens")) {
    for (rule in c("cert", "3pt")) {
      r <- run_png(kind, BASE_K, BASE_ESS, rule)
      tag <- sprintf("%s_%s_k%s_ess%s", sub("ap\\|", "", kind), rule, BASE_K, BASE_ESS)
      png[[tag]] <- r; keep_png(r, tag)
      rec(A, sprintf("%s rule %s renders a PNG (k=%s, ESS=%s)", kind, rule, BASE_K, BASE_ESS),
          !is.na(r$path) && file.exists(r$path) && file.size(r$path) > 10000,
          paste(r$status, basename(r$path)))
    }
  }
  rec(A, "h0: switching the rule changes the picture (threshold line moves)",
      md5(png$h0_cert_k0.1_ess2$path) != md5(png$h0_3pt_k0.1_ess2$path))
  rec(A, "h0ha: switching the rule changes the picture",
      md5(png$h0ha_cert_k0.1_ess2$path) != md5(png$h0ha_3pt_k0.1_ess2$path))
  rec(A, "ens: the rule is ignored (same file under both rules; allocation does not depend on it)",
      identical(png$ens_cert_k0.1_ess2$path, png$ens_3pt_k0.1_ess2$path))

  # cache and force (the forced run overwrites the file, so keep its first hash)
  md5_h0_cert <- md5(png$h0_cert_k0.1_ess2$path)
  r_cache <- run_png("ap|h0", BASE_K, BASE_ESS, "cert")
  rec(A, "second request is served from the cache", grepl("From cache", r_cache$status), r_cache$status)
  r_force <- run_png("ap|h0", BASE_K, BASE_ESS, "cert", force = TRUE)
  rec(A, "'Recompute' forces a new Julia run with the same picture (same seed)",
      grepl("Recomputed", r_force$status) && md5(r_force$path) == md5_h0_cert,
      r_force$status)

  # seed
  r_seed <- run_png("ap|h0", BASE_K, BASE_ESS, "cert", seed = SEED_ALT)
  keep_png(r_seed, sprintf("h0_cert_k%s_ess%s_seed%d", BASE_K, BASE_ESS, SEED_ALT))
  rec(A, "another seed gives another file and another sample",
      !identical(r_seed$path, png$h0_cert_k0.1_ess2$path) &&
        md5(r_seed$path) != md5_h0_cert, basename(r_seed$path))
  cs <- as.integer(cert_row(BASE_K, BASE_ESS)$certificate_seed)
  r_guard <- run_png("ap|h0", BASE_K, BASE_ESS, "cert", seed = cs)
  rec(A, "the certificate's own seed is refused with a plain message, no plot",
      grepl("certificate", r_guard$status) && !grepl("ERROR", r_guard$status) && is_err(r_guard$img),
      substr(r_guard$status, 1, 160))

  # further cells
  for (cell in EXTRA_CELLS) {
    for (kind in c("ap|h0ha", "ap|ens")) {
      r <- run_png(kind, cell[1], cell[2], "cert")
      tag <- sprintf("%s_cert_k%s_ess%s", sub("ap\\|", "", kind), cell[1], cell[2])
      keep_png(r, tag)
      rec(A, sprintf("%s renders for k=%s, ESS=%s", kind, cell[1], cell[2]),
          !is.na(r$path) && file.exists(r$path), r$status)
    }
  }

  # -- alpha(u) sweep: every parameter ------------------------------------------
  run_grid <- function(rule, umax, ustep, nt, seed = 1, force = FALSE, k = BASE_K, ess = BASE_ESS) {
    session$setInputs(kind = "ap|kgrid", k = as.character(k), ess = as.character(ess),
                      crit_rule = rule, seed = seed, force = force,
                      kmax_grid = umax, kstep_grid = ustep, ntrials_grid = nt)
    session$setInputs(go = (input$go %||% 0) + 1)
    list(status = output$status, w = widget(try_out(output$kgrid_plotly)))
  }
  check_grid <- function(g, rule, umax, ustep, nt, label, k = BASE_K, ess = BASE_ESS) {
    r <- cert_row(k, ess)
    if (is.null(g$w)) { rec(A, paste(label, "renders"), FALSE, g$status); return(invisible()) }
    save_widget(g$w, gsub("[^A-Za-z0-9_.]", "_", label))
    x <- num_vec(g$w$data[[1]]$x); y <- num_vec(g$w$data[[1]]$y)
    expect_x <- sort(unique(round(c(seq(-umax, umax, by = ustep), 0, -k, k,
                                    r$c_star / r$true_sigma), 6)))
    rec(A, paste(label, ": u grid follows |u| max and step (plus 0, ±k, c*)"),
        isTRUE(all.equal(sort(x), expect_x, tolerance = 1e-6)), sprintf("%d points", length(x)))
    q <- if (rule == "3pt") r$crit_discrete_diagnostic else r$crit_cert
    rec(A, paste(label, ": subtitle shows the threshold of the selected rule"),
        grepl(sprintf("q=%.4f", q), title_of(g$w), fixed = TRUE), sprintf("q=%.4f", q))
    rec(A, paste(label, ": title names the rule"),
        grepl(if (rule == "3pt") "three-point" else "certified", title_of(g$w), fixed = TRUE))
    ci <- num_vec(g$w$data[[1]]$error_y$array)
    rec(A, paste(label, ": MC error bars = 1.96 sqrt(a(1-a)/n) with n = trials per point"),
        isTRUE(all.equal(ci, 1.96 * sqrt(y * (1 - y) / nt), tolerance = 1e-6)))
    rec(A, paste(label, ": subtitle shows n"),
        grepl(format(nt, big.mark = ","), title_of(g$w), fixed = TRUE))
    calib <- g$w$data[[2]]
    rec(A, paste(label, ": ±k markers named for the rule"),
        identical(calib$name, if (rule == "3pt") "calibration centres (±k)" else "certified interval ends (±k)") &&
          isTRUE(all.equal(sort(num_vec(calib$x)), c(-k, k))), calib$name)
    invisible(list(x = x, y = y))
  }
  g_cert <- run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt)
  a_cert <- check_grid(g_cert, "cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt, "sweep cert small")
  g_3pt  <- run_grid("3pt", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt)
  a_3pt  <- check_grid(g_3pt, "3pt", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt, "sweep 3pt small")
  if (!is.null(a_cert) && !is.null(a_3pt))
    rec(A, "sweep: the three-point rule (lower threshold) rejects at least as often on the same sample",
        all(a_3pt$y >= a_cert$y - 1e-12))
  g_step <- run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep / 2, KGRID_SMALL$nt)
  check_grid(g_step, "cert", KGRID_SMALL$umax, KGRID_SMALL$ustep / 2, KGRID_SMALL$nt, "sweep cert half step")
  g_nt <- run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, 2 * KGRID_SMALL$nt)
  check_grid(g_nt, "cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, 2 * KGRID_SMALL$nt, "sweep cert double trials")
  g_cache <- run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt)
  rec(A, "sweep: repeated request served from the cache", grepl("From cache", g_cache$status), g_cache$status)
  g_seed <- run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt, seed = SEED_ALT)
  if (!is.null(g_seed$w) && !is.null(a_cert))
    rec(A, "sweep: another seed gives another sample", !identical(num_vec(g_seed$w$data[[1]]$y), a_cert$y))
  g_def <- run_grid("cert", KGRID_DEFAULT$umax, KGRID_DEFAULT$ustep, KGRID_DEFAULT$nt)
  a_def <- check_grid(g_def, "cert", KGRID_DEFAULT$umax, KGRID_DEFAULT$ustep, KGRID_DEFAULT$nt, "sweep cert app defaults")
  if (!is.null(a_def)) {
    inside <- abs(a_def$x) <= BASE_K + 1e-9
    rec(A, "sweep at the defaults: alpha(u) <= 0.025 + 1.96 MCSE on [-k, k] at q_cert",
        all(a_def$y[inside] <= ALPHA + 1.96 * sqrt(ALPHA * (1 - ALPHA) / KGRID_DEFAULT$nt)),
        sprintf("max %.4f", max(a_def$y[inside])))
  }
  g_def3 <- run_grid("3pt", KGRID_DEFAULT$umax, KGRID_DEFAULT$ustep, KGRID_DEFAULT$nt, k = 1.0, ess = 2)
  check_grid(g_def3, "3pt", KGRID_DEFAULT$umax, KGRID_DEFAULT$ustep, KGRID_DEFAULT$nt, "sweep 3pt app defaults k1",
             k = 1.0, ess = 2)

  # -- fixes of 2026-10-24 ---------------------------------------------------------
  # 2: plot, title and table stay at the computed selection until 'Compute / Show'
  run_png("ap|h0", BASE_K, BASE_ESS, "cert")
  t_before <- output$plot_title
  session$setInputs(k = "0.2", ess = "5")
  rec(A, "changed selection without Compute: title and table stay at the computed cell",
      identical(output$plot_title, t_before) &&
        grepl(as.character(cert_row(BASE_K, BASE_ESS)$crit_cert), output$meta_tbl, fixed = TRUE), t_before)
  rec(A, "changed selection without Compute: a hint is shown", nzchar(output$sel_hint), output$sel_hint)
  session$setInputs(go = input$go + 1)
  rec(A, "after Compute: title and table follow the new cell and the hint disappears",
      grepl("k = 0.2", output$plot_title, fixed = TRUE) && !nzchar(output$sel_hint) &&
        grepl(as.character(cert_row(0.2, 5)$crit_cert), output$meta_tbl, fixed = TRUE), output$plot_title)
  # 3: a shown sweep is never offered as an image
  run_grid("cert", KGRID_SMALL$umax, KGRID_SMALL$ustep, KGRID_SMALL$nt)
  session$setInputs(kind = "ap|h0")
  img <- try_out(output$plot_img)
  rec(A, "sweep shown, plot type switched to h0 without Compute: no image is served",
      is_err(img), if (is_err(img)) img else "image returned")
  rec(A, "... the sweep stays shown, with the hint", !is.null(widget(try_out(output$kgrid_plotly))) &&
        nzchar(output$sel_hint))
  # i: too dense sweeps are refused before Julia starts
  g_big <- run_grid("cert", 10, 0.01, 10000)
  rec(A, "a too dense sweep is refused with a message", grepl("Sweep too large", g_big$status), g_big$status)
  # j: exact grid values in cache names
  n1 <- basename(env$certgrid_data_path(0.1, 2, 1.01, 0.101, 10000, 1, "cert"))
  n2 <- basename(env$certgrid_data_path(0.1, 2, 1.04, 0.104, 10000, 1, "cert"))
  rec(A, "different grid settings give different cache files", n1 != n2, paste(n1, n2))
  # the limit counts the grid the renderer builds, including 0, ±k and u*
  g_edge <- run_grid("cert", 7.5, 0.15, 49000)
  rec(A, "sweep of 104 real points (101 + forced 0, ±k, u*) is refused", grepl("104 grid points", g_edge$status),
      g_edge$status)
  # grid inputs are rounded to 6 decimals before use, so equal computations share a file
  rec(A, "grid inputs equal after rounding to 6 decimals share one cache file",
      identical(env$certgrid_data_path(0.1, 2, 1, 0.5, 2000, 1, "cert"),
                env$certgrid_data_path(0.1, 2, 1 + 1e-9, 0.5, 2000, 1, "cert")))
})

################################################################################
# Tab 2: Simulation Study
################################################################################
main <- env$df_clean; burn <- env$df_burn_clean
click_json <- function(x) toJSON(list(list(curveNumber = 0, pointNumber = 0, x = x, y = 0.5)), auto_unbox = TRUE)

testServer(app, {
  A <- "tab2"
  m1 <- env$m_choices[1]; n1 <- env$n_choices[1]; tp1 <- env$tp_choices[1]
  session$setInputs(
    x_axis = "tp", m_filter_tp = as.character(m1), n_filter_tp = as.character(n1),
    tp_filter_m = as.character(tp1), n_filter_m = as.character(n1),
    tp_filter_n = as.character(tp1), m_filter_n = as.character(m1), show_ttest = TRUE,
    x_axis_a = "tp", m_filter_tp_a = as.character(m1), n_filter_tp_a = as.character(n1),
    tp_filter_m_a = as.character(tp1), n_filter_m_a = as.character(n1),
    tp_filter_n_a = as.character(tp1), m_filter_n_a = as.character(m1), show_ttest_a = TRUE,
    x_axis_b = "Burn_in", m_filter_Ninit_b = as.character(env$m_choices_b[1]),
    n_filter_Ninit_b = as.character(env$n_choices_b[1]),
    n_filter_m_b = as.character(env$n_choices_b[1]), Ninit_filter_m_b = as.character(env$Ninit_choices[1]),
    m_filter_n_b = as.character(env$m_choices_b[1]), Ninit_filter_n_b = as.character(env$Ninit_choices[1]),
    show_ttest_b = TRUE,
    x_axis_ab = "m", n_filter_m_ab = as.character(env$n_choices_b[1]),
    Ninit_filter_m_ab = as.character(env$Ninit_choices[1]),
    m_filter_n_ab = as.character(env$m_choices_b[1]), Ninit_filter_n_ab = as.character(env$Ninit_choices[1]),
    m_filter_Ninit_ab = as.character(env$m_choices_b[1]), n_filter_Ninit_ab = as.character(env$n_choices_b[1]),
    show_ttest_ab = TRUE,
    nsim_tmn = as.character(NSIM_VALUES[1]), force_tmn = FALSE,
    nsim_burn = as.character(NSIM_VALUES[1]), force_burn = FALSE,
    umax_tmn = SCEN_SMALL$umax, ustep_tmn = SCEN_SMALL$ustep, ntrials_tmn = SCEN_SMALL$nt,
    seed_tmn = SCEN_SMALL$seed, force_grid_tmn = FALSE,
    umax_burn = SCEN_SMALL$umax, ustep_burn = SCEN_SMALL$ustep, ntrials_burn = SCEN_SMALL$nt,
    seed_burn = SCEN_SMALL$seed, force_grid_burn = FALSE)

  # -- study plots: render all four for the visual review -----------------------
  for (o in c("plt_tpp0", "plt_alpha_tpp0", "power_plot_b_tpp0", "alpha_plot_ab_tpp0")) {
    w <- widget(try_out(output[[o]]))
    save_widget(w, paste0("study_", o))
    rec(A, sprintf("%s renders", o), !is.null(w) && length(w$data) > 0,
        if (is.null(w)) "error / validate message" else sprintf("%d traces", length(w$data)))
  }

  # -- axes, reference line, names, info box (fixes of 2026-10-24) ---------------
  session$setInputs(x_axis = "tp", x_axis_a = "tp")
  wp <- widget(output$plt_tpp0); wa <- widget(output$plt_alpha_tpp0)
  amax <- max(unlist(lapply(list(main, burn), function(d) c(d$Alpha_Randomization_t + 1.96 * d$MCSE_Alpha_Rand,
                                                            d$Alpha_Allo + 1.96 * d$MCSE_Alpha_Allo,
                                                            d$Alpha_TTest + 1.96 * d$MCSE_Alpha_TTest))), na.rm = TRUE)
  rec(A, "alpha axis ends at the largest alpha + 1.96 MCSE of both studies (rounded up)",
      isTRUE(all.equal(num_vec(wa$layout$yaxis$range)[2], ceiling(1000 * amax) / 1000)),
      sprintf("axis max %s, data %.4f", num_vec(wa$layout$yaxis$range)[2], amax))
  rec(A, "alpha plot has the dashed nominal line at 0.025",
      isTRUE(all.equal(wa$layout$shapes[[1]]$y0, 0.025)))
  pmin <- min(main$pstar, burn$pstar, na.rm = TRUE)
  rec(A, "p* axis starts at the smallest p* of both studies (rounded down)",
      isTRUE(all.equal(num_vec(wp$layout$yaxis2$range)[1], floor(100 * pmin) / 100)),
      sprintf("axis min %s, data %.3f", num_vec(wp$layout$yaxis2$range)[1], pmin))
  nm <- vapply(wp$data, function(t) t$name, "")
  rec(A, "uniform test names", all(c("Randomization test", "Welch t-test", "AP test") %in% nm) &&
        identical(sort(vapply(wa$data, function(t) t$name, "")), sort(c("Randomization test", "AP test", "Welch t-test"))),
      paste(nm, collapse = " | "))
  info <- output$info_tpp0
  rec(A, "info box in plain text", grepl("Randomization test power", info, fixed = TRUE) && !grepl("<", info, fixed = TRUE))

  # -- click selection maps the clicked x to the scenario, for each x-axis -----
  sel_ok <- TRUE
  for (ax in c("tp", "m", "n")) {
    session$setInputs(x_axis = ax)
    w <- widget(output$plt_tpp0)                    # registers the click event
    xs <- num_vec(w$data[[1]]$x); xv <- xs[min(2, length(xs))]
    session$setInputs(`plotly_click-src_tmn` = click_json(xv))
    s <- output$apstat_sel_tmn
    want <- switch(ax, tp = sprintf("c=%s, m_{0,i}=%s, ESS_0=%d", format(xv), format(m1), as.integer(n1)),
                       m  = sprintf("c=%s, m_{0,i}=%s, ESS_0=%d", format(tp1), format(xv), as.integer(n1)),
                       n  = sprintf("c=%s, m_{0,i}=%s, ESS_0=%d", format(tp1), format(m1), as.integer(xv)))
    ok <- startsWith(s, want); sel_ok <- sel_ok && ok
    rec(A, sprintf("click on the c/m/ESS_0 plot (x-axis %s) selects the clicked scenario", ax), ok, s)
  }
  session$setInputs(x_axis = "m")
  rec(A, "changing the x-axis after a click clears the selection (no reinterpretation of the old x)",
      startsWith(output$apstat_sel_tmn, "(none yet"), output$apstat_sel_tmn)

  # -- H0/H1 histogram: nsim, cache, force ----------------------------------------
  session$setInputs(x_axis = "tp"); w <- widget(output$plt_tpp0)
  session$setInputs(`plotly_click-src_tmn` = click_json(1))
  for (ns in NSIM_VALUES) {
    session$setInputs(nsim_tmn = as.character(ns))
    session$setInputs(go_apstat_tmn = (input$go_apstat_tmn %||% 0) + 1)
    h <- widget(try_out(output$apstat_plot_tmn))
    save_widget(h, sprintf("apstat_tmn_nsim%d", ns))
    if (is.null(h)) { rec(A, sprintf("H0/H1 histogram nsim=%d renders", ns), FALSE, output$apstat_status_tmn); next }
    h0 <- num_vec(h$data[[1]]$x); ha <- num_vec(h$data[[2]]$x)
    crit <- as.numeric(quantile(h0, 0.975, names = FALSE))
    rec(A, sprintf("H0/H1 histogram: %d H0 and %d H1 samples for 'Simulations' = %d", length(h0), length(ha), ns),
        length(h0) == ns && length(ha) == ns)
    rec(A, sprintf("H0/H1 histogram nsim=%d: title shows alpha, power and N_sim from the samples", ns),
        grepl(sprintf("N<sub>sim</sub> = %d", ns), title_of(h), fixed = TRUE) &&
          grepl(sprintf("power = %.3f", mean(ha > crit)), title_of(h), fixed = TRUE) &&
          grepl(sprintf("q = %.2f", crit), title_of(h), fixed = TRUE) &&
          grepl("in-sample", title_of(h), fixed = TRUE) &&
          grepl("c = 1, m_0,i = -1.8", title_of(h), fixed = TRUE), title_of(h))
  }
  session$setInputs(go_apstat_tmn = input$go_apstat_tmn + 1)
  rec(A, "H0/H1 histogram: repeated request from the cache", grepl("cache", output$apstat_status_tmn),
      output$apstat_status_tmn)
  session$setInputs(force_tmn = TRUE); session$setInputs(go_apstat_tmn = input$go_apstat_tmn + 1)
  rec(A, "H0/H1 histogram: 'Recompute' runs Julia again", grepl("Computed", output$apstat_status_tmn),
      output$apstat_status_tmn)
  session$setInputs(force_tmn = FALSE)

  # -- deviation sweep (tmn): every parameter --------------------------------------
  run_scen <- function(sfx, umax, ustep, nt, seed, force = FALSE) {
    do.call(session$setInputs, setNames(list(umax, ustep, nt, seed, force),
                                        paste0(c("umax_", "ustep_", "ntrials_", "seed_", "force_grid_"), sfx)))
    btn <- paste0("go_scengrid_", sfx)
    do.call(session$setInputs, setNames(list((input[[btn]] %||% 0) + 1), btn))
    list(status = output[[paste0("scengrid_status_", sfx)]],
         w = widget(try_out(output[[paste0("scengrid_plot_", sfx)]])))
  }
  check_scen <- function(g, umax, ustep, nt, label) {
    if (is.null(g$w)) { rec(A, paste(label, "renders"), FALSE, g$status); return(invisible()) }
    save_widget(g$w, gsub("[^A-Za-z0-9_.]", "_", label))
    x <- num_vec(g$w$data[[1]]$x); y <- num_vec(g$w$data[[1]]$y)
    rec(A, paste(label, ": u grid follows |u| max and step"),
        isTRUE(all.equal(sort(x), seq(-umax, umax, by = ustep), tolerance = 1e-6)), sprintf("%d points", length(x)))
    rec(A, paste(label, ": calibration centre u = 0 marked"),
        identical(g$w$data[[2]]$name, "calibration centre (u = 0)") && isTRUE(all.equal(num_vec(g$w$data[[2]]$x), 0)))
    rec(A, paste(label, ": alpha(0) close to 0.025 (calibrated there on 50,000 trials)"),
        abs(y[which.min(abs(x))] - ALPHA) < 4 * sqrt(ALPHA * (1 - ALPHA) / nt) + 4 * sqrt(ALPHA * (1 - ALPHA) / 50000),
        sprintf("alpha(0) = %.4f", y[which.min(abs(x))]))
    rec(A, paste(label, ": subtitle shows n"), grepl(format(nt, big.mark = ","), title_of(g$w), fixed = TRUE))
    invisible(list(x = x, y = y))
  }
  s1 <- run_scen("tmn", SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, SCEN_SMALL$seed)
  a1 <- check_scen(s1, SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, "deviation sweep tmn small")
  s2 <- run_scen("tmn", 2 * SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, SCEN_SMALL$seed)
  check_scen(s2, 2 * SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, "deviation sweep tmn wider")
  s3 <- run_scen("tmn", SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, SCEN_ALT_SEED)
  if (!is.null(s3$w) && !is.null(a1))
    rec(A, "deviation sweep: another seed gives another sample", !identical(num_vec(s3$w$data[[1]]$y), a1$y))
  s4 <- run_scen("tmn", SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, SCEN_SMALL$seed)
  rec(A, "deviation sweep: repeated request from the cache", grepl("cache", s4$status), s4$status)

  # -- burn-in tab: click with x-axis N_init, histogram, sweep ------------------------
  for (ax in c("m", "n", "Burn_in")) {
    session$setInputs(x_axis_b = ax)
    w <- widget(output$power_plot_b_tpp0)
    xs <- num_vec(w$data[[1]]$x); xv <- xs[min(2, length(xs))]
    session$setInputs(`plotly_click-src_burn` = click_json(xv))
    s <- output$apstat_sel_burn
    want <- switch(ax,
      m = sprintf("c=1, m_{0,i}=%s, ESS_0=%d, ESS_1=2, N_init=%d", format(xv), as.integer(env$n_choices_b[1]), as.integer(env$Ninit_choices[1])),
      n = sprintf("c=1, m_{0,i}=%s, ESS_0=%d, ESS_1=2, N_init=%d", format(env$m_choices_b[1]), as.integer(xv), as.integer(env$Ninit_choices[1])),
      Burn_in = sprintf("c=1, m_{0,i}=%s, ESS_0=%d, ESS_1=2, N_init=%d", format(env$m_choices_b[1]), as.integer(env$n_choices_b[1]), as.integer(xv)))
    rec(A, sprintf("click on the N_init plot (x-axis %s) selects the clicked scenario", ax), identical(s, want), s)
  }
  session$setInputs(go_apstat_burn = 1)
  h <- widget(try_out(output$apstat_plot_burn)); save_widget(h, "apstat_burn")
  rec(A, "burn-in H0/H1 histogram renders for the clicked N_init scenario",
      !is.null(h) && length(num_vec(h$data[[1]]$x)) == NSIM_VALUES[1], output$apstat_status_burn)
  sb <- run_scen("burn", SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, SCEN_SMALL$seed)
  check_scen(sb, SCEN_SMALL$umax, SCEN_SMALL$ustep, SCEN_SMALL$nt, "deviation sweep burn small")
})

################################################################################
# Wrap-up: leave the app's cache as it was, write the log
################################################################################
added <- setdiff(list.files(FIG_DIR), cache_before)
dir.create(file.path(OUT_DIR, "cache_added"), showWarnings = FALSE)
file.copy(file.path(FIG_DIR, added), file.path(OUT_DIR, "cache_added"))
file.remove(file.path(FIG_DIR, added))
write.csv(results, file.path(OUT_DIR, "results.csv"), row.names = FALSE)
cat(sprintf("\n%d checks: %d PASS, %d FAIL; %d cache files moved to %s\n",
            nrow(results), sum(results$status == "PASS"), sum(results$status == "FAIL"),
            length(added), file.path(OUT_DIR, "cache_added")))
