# ---- Packages ----
library(dplyr)
library(readr)
library(stringr)
library(ggplot2)

# ---- Parameters ----
m_value     <- 1.125   # prior location m_{0,i}
n_value     <- 20       # ESS_0
N_init_value <- 4     # N_init
x_axis      <- "N_init" # x axis: "N_init", "m" or "n" (ESS_0)
tpp_value   <- 0       # tpp: 0 or 1
plot_type   <- "power" # "power" (power and p*) or "alpha" (type I error)
include_ttest <- FALSE # include the Welch t-test

# ---- Config ----
CSV_NAME  <- "simulation_prior_differences_unkv_burn_in_new_new.csv"
T_TOTAL   <- 140
ENS_MAX   <- 1.0
PSTAR_MIN <- 0.5
POWER_MAX <- 1.0
ALPHA_MAX <- 0.05
PLOT_DPI  <- 1200
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

# ---- Locate script dir (Rscript, source(), RStudio, Shift+Enter selection) ----
resolves <- function(d) {
  !is.null(d) && length(d) == 1 && !is.na(d) && nzchar(d) &&
    file.exists(file.path(d, "plot_slices_burnin.R"))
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
script_dir    <- get_script_dir()
csv_path_burn <- file.path(script_dir, "..", "results", "delivered", CSV_NAME)
plot_dir      <- normalizePath(file.path(script_dir, "..", "plots"), mustWork = FALSE)
dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)

# ---- Helpers ----
`%||%` <- function(a,b) if (is.null(a)) b else a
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

# ---- Load Data ----
df_burn_raw <- read_csv(csv_path_burn, show_col_types = FALSE)
df_burn_raw <- ensure_tpp(df_burn_raw)
if ("MCSE_Power_Arlo" %in% names(df_burn_raw) && !("MCSE_Power_Allo" %in% names(df_burn_raw))) {
  df_burn_raw <- df_burn_raw %>% rename(MCSE_Power_Allo = MCSE_Power_Arlo)
}

# ---- Clean Dataset ----
df_clean <- df_burn_raw %>%
  mutate(
    tp     = num(tp),
    m      = num(m),
    n      = num(n),
    N_init = num(N_init),
    ENS_HA = num(ENS_HA),
    pstar  = num(ENS_HA) / T_TOTAL,
    Power_Randomization_t = num(Power_Randomization_t),
    Power_TTest           = num(Power_TTest),
    Power_Allo            = num(Power_Allo),
    Alpha_Randomization_t = num(Alpha_Randomization_t),
    Alpha_Allo            = num(Alpha_Allo),
    Alpha_TTest           = num(Alpha_TTest),
    MCSE_Power_Rand       = num(MCSE_Power_Rand),
    MCSE_Alpha_Rand       = num(MCSE_Alpha_Rand),
    MCSE_Power_TTest      = num(MCSE_Power_TTest),
    MCSE_Alpha_TTest      = num(MCSE_Alpha_TTest),
    MCSE_Power_Allo       = num(MCSE_Power_Allo),
    MCSE_Alpha_Allo       = num(MCSE_Alpha_Allo),
    tpp = as.integer(tpp)
  )

# ---- Plot function: power and p* ----
make_power_plot <- function(dat, x_var, x_lab, subtitle_txt, include_ttest = TRUE) {
  if (nrow(dat) == 0) stop("No data available for the selected parameters.")

  dat <- dat %>% mutate(ENS_scaled = (pstar - PSTAR_MIN) / (ENS_MAX - PSTAR_MIN) * POWER_MAX)

  x_rng <- range(dat[[x_var]], na.rm = TRUE)
  err_w <- if (diff(x_rng) > 0) diff(x_rng) * 0.02 else 0.3

  color_values <- c(
    "Randomization T-test" = "#d95f02",
    "Power AP Test" = "#1f78b4",
    "p*" = "#e7298a"
  )
  if (isTRUE(include_ttest)) {
    color_values <- c(color_values, "Welch t-test" = "#1b9e77")
    color_values <- color_values[c("Randomization T-test", "Welch t-test", "Power AP Test", "p*")]
  } else {
    color_values <- color_values[c("Randomization T-test", "Power AP Test", "p*")]
  }

  p <- ggplot(dat, aes(x = .data[[x_var]])) +
    geom_errorbar(aes(ymin = Power_Randomization_t - 1.96 * MCSE_Power_Rand,
                      ymax = Power_Randomization_t + 1.96 * MCSE_Power_Rand,
                      color = "Randomization T-test"),
                  width = err_w, linewidth = 0.8, show.legend = FALSE) +
    geom_errorbar(aes(ymin = Power_Allo - 1.96 * MCSE_Power_Allo,
                      ymax = Power_Allo + 1.96 * MCSE_Power_Allo,
                      color = "Power AP Test"),
                  width = err_w, linewidth = 0.8, show.legend = FALSE) +
    geom_line(aes(y = Power_Randomization_t, color = "Randomization T-test"), linewidth = 0.9) +
    geom_line(aes(y = Power_Allo, color = "Power AP Test"), linetype = "dotted", linewidth = 0.9) +
    geom_line(aes(y = ENS_scaled, color = "p*"), linewidth = 0.9) +
    geom_point(aes(y = Power_Randomization_t, color = "Randomization T-test"),
               size = 2, show.legend = FALSE) +
    geom_point(aes(y = Power_Allo, color = "Power AP Test"),
               size = 2, show.legend = FALSE) +
    geom_point(aes(y = ENS_scaled, color = "p*"),
               size = 2, show.legend = FALSE) +
    scale_y_continuous(
      name = "Power",
      limits = c(0, POWER_MAX),
      sec.axis = sec_axis(~ . * (ENS_MAX - PSTAR_MIN) / POWER_MAX + PSTAR_MIN, name = "p*")
    ) +
    labs(
      x = x_lab,
      color = NULL
    ) +
    scale_color_manual(values = color_values, breaks = names(color_values)) +
    theme_minimal(base_size = 18) +
    theme(
      legend.position = "bottom",
      aspect.ratio = 0.42,
      plot.title = element_text(size = 24),
      plot.subtitle = element_text(size = 18),
      axis.title = element_text(size = 18),
      axis.text = element_text(size = 16),
      legend.title = element_text(size = 16),
      legend.text = element_text(size = 16),
      panel.background = element_rect(fill = "white", color = NA),
      plot.background = element_rect(fill = "white", color = NA),
      panel.grid.major = element_line(color = "grey90"),
      panel.grid.minor = element_line(color = "grey95")
    )

  if (isTRUE(include_ttest)) {
    p <- p +
      geom_errorbar(aes(ymin = Power_TTest - 1.96 * MCSE_Power_TTest,
                        ymax = Power_TTest + 1.96 * MCSE_Power_TTest,
                        color = "Welch t-test"),
                    width = err_w, linewidth = 0.8, show.legend = FALSE) +
      geom_line(aes(y = Power_TTest, color = "Welch t-test"), linetype = "dashed", linewidth = 0.9) +
      geom_point(aes(y = Power_TTest, color = "Welch t-test"),
                 size = 2, show.legend = FALSE)
  }

  p
}

# ---- Plot function: type I error ----
make_alpha_plot <- function(dat, x_var, x_lab, subtitle_txt, include_ttest = TRUE) {
  if (nrow(dat) == 0) stop("No data available for the selected parameters.")

  x_rng <- range(dat[[x_var]], na.rm = TRUE)
  err_w <- if (diff(x_rng) > 0) diff(x_rng) * 0.02 else 0.3

  color_values <- c(
    "Randomization T-test" = "#d95f02",
    "Alpha AP-test" = "#1f78b4"
  )
  if (isTRUE(include_ttest)) {
    color_values <- c(color_values, "Welch t-test" = "#1b9e77")
    color_values <- color_values[c("Randomization T-test", "Welch t-test", "Alpha AP-test")]
  } else {
    color_values <- color_values[c("Randomization T-test", "Alpha AP-test")]
  }

  p <- ggplot(dat, aes(x = .data[[x_var]])) +
    geom_errorbar(aes(ymin = Alpha_Randomization_t - 1.96 * MCSE_Alpha_Rand,
                      ymax = Alpha_Randomization_t + 1.96 * MCSE_Alpha_Rand,
                      color = "Randomization T-test"),
                  width = err_w, linewidth = 0.8, show.legend = FALSE) +
    geom_errorbar(aes(ymin = Alpha_Allo - 1.96 * MCSE_Alpha_Allo,
                      ymax = Alpha_Allo + 1.96 * MCSE_Alpha_Allo,
                      color = "Alpha AP-test"),
                  width = err_w, linewidth = 0.8, show.legend = FALSE) +
    geom_line(aes(y = Alpha_Randomization_t, color = "Randomization T-test"), linewidth = 0.9) +
    geom_line(aes(y = Alpha_Allo, color = "Alpha AP-test"), linetype = "dashed", linewidth = 0.9) +
    geom_point(aes(y = Alpha_Randomization_t, color = "Randomization T-test"),
               size = 2, show.legend = FALSE) +
    geom_point(aes(y = Alpha_Allo, color = "Alpha AP-test"),
               size = 2, show.legend = FALSE) +
    scale_y_continuous(
      name = "Alpha",
      limits = c(0, ALPHA_MAX),
      breaks = seq(0, ALPHA_MAX, by = 0.025)
    ) +
    labs(
      x = x_lab,
      color = NULL
    ) +
    scale_color_manual(values = color_values, breaks = names(color_values)) +
    theme_minimal(base_size = 18) +
    theme(
      legend.position = "bottom",
      aspect.ratio = 0.42,
      plot.title = element_text(size = 24),
      plot.subtitle = element_text(size = 18),
      axis.title = element_text(size = 18),
      axis.text = element_text(size = 16),
      legend.title = element_text(size = 16),
      legend.text = element_text(size = 16),
      panel.background = element_rect(fill = "white", color = NA),
      plot.background = element_rect(fill = "white", color = NA),
      panel.grid.major = element_line(color = "grey90"),
      panel.grid.minor = element_line(color = "grey95")
    )

  if (isTRUE(include_ttest)) {
    p <- p +
      geom_errorbar(aes(ymin = Alpha_TTest - 1.96 * MCSE_Alpha_TTest,
                        ymax = Alpha_TTest + 1.96 * MCSE_Alpha_TTest,
                        color = "Welch t-test"),
                    width = err_w, linewidth = 0.8, show.legend = FALSE) +
      geom_line(aes(y = Alpha_TTest, color = "Welch t-test"), linetype = "dotted", linewidth = 0.9) +
      geom_point(aes(y = Alpha_TTest, color = "Welch t-test"),
                 size = 2, show.legend = FALSE)
  }

  p
}

# ---- Data Summary Function ----
make_slice_info <- function(dat, which_x, label_x) {
  rng <- function(v) paste0(range(v, na.rm=TRUE), collapse=" - ")
  cat("Rows:", nrow(dat), "\n",
      paste0(label_x, " range: "), rng(dat[[which_x]]), "\n", sep="")
  if (plot_type == "power") {
    cat("Power_Randomization_t: [",
        sprintf("%.3f", min(dat$Power_Randomization_t, na.rm=TRUE)), ", ",
        sprintf("%.3f", max(dat$Power_Randomization_t, na.rm=TRUE)), "]\n",
        "Power_TTest: [",
        sprintf("%.3f", min(dat$Power_TTest, na.rm=TRUE)), ", ",
        sprintf("%.3f", max(dat$Power_TTest, na.rm=TRUE)), "]\n",
        "Power_Allo: [",
        sprintf("%.3f", min(dat$Power_Allo, na.rm=TRUE)), ", ",
        sprintf("%.3f", max(dat$Power_Allo, na.rm=TRUE)), "]\n",
        "p*: [",
        sprintf("%.3f", min(dat$pstar, na.rm=TRUE)), ", ",
        sprintf("%.3f", max(dat$pstar, na.rm=TRUE)), "]\n", sep="")
  } else {
    cat("Alpha_Randomization_t: [",
        sprintf("%.4f", min(dat$Alpha_Randomization_t, na.rm=TRUE)), ", ",
        sprintf("%.4f", max(dat$Alpha_Randomization_t, na.rm=TRUE)), "]\n",
        "Alpha_Allo: [",
        sprintf("%.4f", min(dat$Alpha_Allo, na.rm=TRUE)), ", ",
        sprintf("%.4f", max(dat$Alpha_Allo, na.rm=TRUE)), "]\n",
        "Alpha_TTest: [",
        sprintf("%.4f", min(dat$Alpha_TTest, na.rm=TRUE)), ", ",
        sprintf("%.4f", max(dat$Alpha_TTest, na.rm=TRUE)), "]\n", sep="")
  }
}

# ---- Create Plot ----
base <- df_clean %>%
  select(tp, m, n, N_init, tpp, pstar,
         Power_Randomization_t, Power_TTest, Power_Allo,
         Alpha_Randomization_t, Alpha_Allo, Alpha_TTest,
         MCSE_Power_Rand, MCSE_Alpha_Rand,
         MCSE_Power_TTest, MCSE_Alpha_TTest,
         MCSE_Power_Allo, MCSE_Alpha_Allo)

if (x_axis == "N_init") {
  plot_data <- base %>%
    filter(m == m_value, n == n_value, tpp == tpp_value) %>%
    arrange(N_init)
  x_var <- "N_init"
  x_label <- "N_init"
  x_label_plot <- expression(N["init"])
  subtitle <- bquote(
    c == 1 ~ "," ~
    mu["0,i"] == .(m_value) ~ "," ~
    ESS[0] == .(n_value) ~ "," ~
    ESS[1] == 2 ~ ", T = 140"
  )

} else if (x_axis == "m") {
  plot_data <- base %>%
    filter(N_init == N_init_value, n == n_value, tpp == tpp_value) %>%
    arrange(m)
  x_var <- "m"
  x_label <- "mu_{0,i}"
  x_label_plot <- expression(mu["0,i"])
  subtitle <- bquote(
    c == 1 ~ "," ~
    ESS[0] == .(n_value) ~ "," ~
    ESS[1] == 2 ~ "," ~
    N["init"] == .(N_init_value) ~ ", T = 140"
  )

} else if (x_axis == "n") {
  plot_data <- base %>%
    filter(N_init == N_init_value, m == m_value, tpp == tpp_value) %>%
    arrange(n)
  x_var <- "n"
  x_label <- "prior ESS control"
  x_label_plot <- expression(ESS[0])
  subtitle <- bquote(
    c == 1 ~ "," ~
    mu["0,i"] == .(m_value) ~ "," ~
    ESS[1] == 2 ~ "," ~
    N["init"] == .(N_init_value) ~ ", T = 140"
  )
}

if (nrow(plot_data) > 0) {
  cat("Data summary for plotting:\n")
  make_slice_info(plot_data, x_var, x_label)

  if (plot_type == "power") {
    plot_result <- make_power_plot(plot_data, x_var, x_label_plot, subtitle, include_ttest = include_ttest)
  } else {
    plot_result <- make_alpha_plot(plot_data, x_var, x_label_plot, subtitle, include_ttest = include_ttest)
  }

  print(plot_result)

  filename_pdf <- file.path(plot_dir, paste0("plot_burnin_", plot_type, "_", x_axis, ".pdf"))
  filename_png <- file.path(plot_dir, paste0("plot_burnin_", plot_type, "_", x_axis, ".png"))

  cat("Attempting to save plot as:", filename_pdf, "\n")

  tryCatch({
    ggsave(filename_pdf, plot = plot_result, width = 14, height = 6, units = "in", device = "pdf", dpi = PLOT_DPI)
    cat("Plot successfully saved as:", filename_pdf, "\n")
  }, error = function(e) {
    cat("Error saving PDF:", e$message, "\n")
  })

  tryCatch({
    ggsave(filename_png, plot = plot_result, width = 14, height = 6, units = "in", dpi = PLOT_DPI, device = "png")
    cat("Plot saved as PNG:", filename_png, "\n")
  }, error = function(e) {
    cat("Error saving PNG:", e$message, "\n")
  })

} else {
  cat("No data found for the selected parameter combination.\n")
  cat("Available parameter combinations:\n")
  cat("m values:", unique(df_clean$m), "\n")
  cat("n values:", unique(df_clean$n), "\n")
  cat("N_init values:", unique(df_clean$N_init), "\n")
  cat("tpp values:", unique(df_clean$tpp), "\n")
}
