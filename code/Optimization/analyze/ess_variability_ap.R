# ess_variability_ap.R
# ----------------------------------------------------------------------------
# Load the Lipschitz-certified AP test reliability dataset: N_RUNS repeated
# robust-optimization runs of the same cell (fixed k = 0.2 and prior_ess_2 = 5),
# each followed by a prespecified staged Lipschitz certificate. Used to assess how the tuned parameters and the
# resulting (certified) patient benefit vary across runs.
#
# Inputs and outcome columns:
#   - reads ../results/delivered/ess_variability_ap.csv
#   - N_init search range [4, 100] (production bounds)
#   - outcome metrics are the certified columns of
#     experiments/ess_variability_ap.py:
#       p*     <- final_p_star      (= final_avg_ens / Tsize at the certified crit)
#       power  <- final_min_power   (worst-case scenario power at the certified crit)
#
# Runnable both in RStudio (source) and from the command line:
#   Rscript ess_variability_ap.R
#   Rscript ess_variability_ap.R --csv=/path/to/other.csv
# ----------------------------------------------------------------------------

library(dplyr)
library(ggplot2)
library(tidyr)
library(patchwork)

# ── Locate this script's directory ────────────────────────────────────────────
# Works for all three ways of running it: selecting everything in the editor and
# sending it to the console (Shift+Enter), source(), and Rscript. An editor
# selection leaves behind neither --file= nor $ofile, so SCRIPT_DIR_DEFAULT is
# the anchor for that case. A candidate is accepted only once the results folder
# is actually found next to it, so the answer is verified rather than guessed.
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

resolves <- function(dir) {
  is.character(dir) && length(dir) == 1 && !is.na(dir) && nzchar(dir) &&
    dir.exists(dir) && dir.exists(file.path(dir, "..", "results")) &&
    file.exists(file.path(dir, "ess_variability_ap.R"))
}

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    cand <- dirname(normalizePath(sub("^--file=", "", file_arg[1]),
                                  mustWork = FALSE))
    if (resolves(cand)) return(cand)
  }
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- sys.frame(i)$ofile
    if (is.character(ofile) && length(ofile) == 1 && nzchar(ofile)) {
      cand <- dirname(normalizePath(ofile, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    path <- tryCatch(rstudioapi::getSourceEditorContext()$path,
                     error = function(e) NULL)
    if (is.character(path) && length(path) == 1 && nzchar(path)) {
      cand <- dirname(normalizePath(path, mustWork = FALSE))
      if (resolves(cand)) return(cand)
    }
  }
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
  stop("cannot locate the script directory; set SCRIPT_DIR_DEFAULT at the top ",
       "of this script. Working directory: ", getwd(), call. = FALSE)
}
base_dir <- get_script_dir()

# ── Optional --csv= override (defaults to the stable latest output) ───────────
# Only Rscript passes arguments. In an interactive session commandArgs() holds
# the front-end's own flags, which must not be read as a --csv= override.
parse_csv_arg <- function(default) {
  if (interactive()) return(default)
  args <- commandArgs(trailingOnly = TRUE)
  hit  <- grep("^--csv=", args, value = TRUE)
  if (length(hit) > 0) sub("^--csv=", "", tail(hit, 1)) else default
}
csv_path <- parse_csv_arg(
  file.path(base_dir,
            "../results/delivered/ess_variability_ap.csv"))

# ── Load data ─────────────────────────────────────────────────────────────────
df <- read.csv(csv_path, stringsAsFactors = FALSE, check.names = FALSE)
message("Loaded ", nrow(df), " runs from: ", normalizePath(csv_path))

as_bool <- function(x) {
  if (is.logical(x)) return(x)
  tolower(as.character(x)) %in% c("true", "1")
}
# Runs that produced a screen-feasible design (i.e. an optimum to certify).
df$screen_feasible  <- as_bool(df$screen_feasible)
df$certified        <- as_bool(df$certified)

required_power <- c("final_min_power", "final_power_lcb", "power_target")
missing_power <- setdiff(required_power, names(df))
if (length(missing_power) > 0)
  stop("ESS result file lacks: ", paste(missing_power, collapse = ", "))

# Former tolerance rule (diagnostic only, the final power is reported, not used
# to accept a design): p_hat >= target - 1.96*MCSE. Older ESS output
# does not store final_power_threshold directly, but does store the lower bound
# p_hat - 1.96*MCSE, so the MCSE margin is p_hat - final_power_lcb.
df$final_power_threshold <- df$power_target -
  (df$final_min_power - df$final_power_lcb)
df$final_admissible <- df$certified &
  !is.na(df$final_min_power) &
  df$final_min_power >= df$final_power_threshold

n_total      <- nrow(df)
n_feasible   <- sum(df$screen_feasible, na.rm = TRUE)
n_certified  <- sum(df$certified, na.rm = TRUE)
n_admissible <- sum(df$final_admissible, na.rm = TRUE)
message(sprintf(
  "runs: %d total | %d screen-feasible | %d certified | %d with final power >= target - 1.96 MCSE",
  n_total, n_feasible, n_certified, n_admissible))

# Hyperparameter distributions: over runs that yielded a design (screen-feasible).
df_hp <- df |> filter(screen_feasible & !is.na(best_mu_prior_tuned))
# Outcome distributions: over runs where the certificate actually ran (final_*
# populated, i.e. certified or final-power-failed but not skipped/errored).
df_out <- df |> filter(!is.na(final_min_power))
n_hp  <- nrow(df_hp)

if (n_hp == 0)
  stop("no screen-feasible runs with tuned hyperparameters found in: ", csv_path)

# ── Min / max of the optimized columns ────────────────────────────────────────
opt_cols <- c("best_mu_prior_tuned", "best_N_init", "best_tp",
              "final_p_star", "final_min_power")
minmax <- df_out |>
  summarise(across(any_of(opt_cols),
                   list(min = ~min(.x, na.rm = TRUE),
                        max = ~max(.x, na.rm = TRUE)),
                   .names = "{.col}.{.fn}")) |>
  tidyr::pivot_longer(everything(),
                      names_to  = c("column", "stat"),
                      names_sep = "\\.") |>
  tidyr::pivot_wider(names_from = stat, values_from = value)
print(minmax)

# ── Pre-specified Hyperopt search grid ────────────────────────────────────────
# Taken from experiments/ess_variability_ap.py (bounds from production_config.json):
#   mu_prior_tuned : hp.uniform(-4, 4)
#   N_init_raw     : even integers 4, 6, ..., 100, equal weight
#   tp             : hp.uniform(0.01, 2.0)
grid_bounds <- tibble::tribble(
  ~column,                ~grid_min, ~grid_max,
  "best_mu_prior_tuned",      -4.0,      4.0,
  "best_N_init",               4.0,    100.0,
  "best_tp",                   0.01,     2.0
)

# ── Violin plot of the tuned hyperparameters, relative to the search grid ─────
# Facet labels in the paper's notation (parsed as plotmath via label_parsed).
param_labels <- c(
  best_mu_prior_tuned = "atop(italic(m)[list(0, i)], scriptstyle('[-4, 4]'))",
  best_N_init         = "atop(N[init], scriptstyle('[4, 100]'))",
  best_tp             = "atop(italic(c), scriptstyle('[0.01, 2]'))"
)
param_cols <- names(param_labels)

df_params <- df_hp |>
  select(all_of(param_cols)) |>
  pivot_longer(everything(), names_to = "column", values_to = "value") |>
  mutate(parameter = factor(column, levels = param_cols,
                            labels = param_labels[param_cols]))

bounds_long <- grid_bounds |>
  filter(column %in% param_cols) |>
  pivot_longer(c(grid_min, grid_max), names_to = "which", values_to = "value") |>
  mutate(parameter = factor(column, levels = param_cols,
                            labels = param_labels[param_cols]))

# Continuous vs. integer-valued parameters get different geoms: violins for the
# continuous ones, a horizontal lollipop (stem length ∝ #runs) for the discrete
# ones, all in the same faceted plot on a single numeric x-axis in [0, 1].
continuous_cols <- c("best_mu_prior_tuned", "best_tp")
discrete_cols   <- c("best_N_init")

X0      <- 0.05   # common left baseline (count = 0) for the lollipop stems
X_WIDTH <- 0.80   # max stem length: the most frequent value uses ~full width
X_MID   <- 0.50   # x-centre for the continuous-parameter violins

df_cont <- df_params |>
  filter(column %in% continuous_cols) |>
  mutate(x = X_MID)

disc_hist <- df_params |>
  filter(column %in% discrete_cols) |>
  count(parameter, column, value, name = "n") |>
  group_by(parameter) |>
  mutate(w = n / max(n) * X_WIDTH) |>
  ungroup()

disc_base <- grid_bounds |>
  filter(column %in% discrete_cols) |>
  mutate(parameter = factor(column, levels = param_cols,
                            labels = param_labels[param_cols]))

bounds_blank <- bounds_long |> mutate(x = X_MID)

theme_paper <- theme_bw(base_size = 20) +
  theme(strip.background   = element_rect(fill = "grey94", colour = "grey80"),
        strip.text         = element_text(size = 20),
        axis.text          = element_text(size = 17),
        axis.text.x        = element_blank(),
        axis.ticks.x       = element_blank(),
        panel.grid.major.x = element_blank(),
        panel.grid.minor.x = element_blank(),
        panel.grid.minor.y = element_blank(),
        plot.title         = element_text(face = "bold", size = 23),
        plot.subtitle      = element_text(colour = "black", size = 17),
        legend.position    = "none")

p_params <- ggplot(mapping = aes(x = x, y = value)) +
  geom_blank(data = bounds_blank) +
  geom_hline(data = bounds_long, aes(yintercept = value),
             linetype = "dashed", colour = "grey55") +
  geom_violin(data = df_cont, aes(group = parameter), width = 0.7,
              fill = "#92c5de", colour = "grey30", alpha = 0.7,
              trim = FALSE, scale = "width") +
  geom_jitter(data = df_cont, width = 0.04, height = 0, size = 1.7, alpha = 0.4,
              colour = "grey20") +
  geom_segment(data = disc_base, inherit.aes = FALSE,
               aes(x = X0, xend = X0, y = grid_min, yend = grid_max),
               colour = "grey75", linewidth = 0.4) +
  geom_segment(data = disc_hist, inherit.aes = FALSE,
               aes(x = X0, xend = X0 + w, y = value, yend = value),
               colour = "#9ecae1", linewidth = 1.2) +
  geom_point(data = disc_hist, inherit.aes = FALSE,
             aes(x = X0 + w, y = value), colour = "#2166ac", size = 3) +
  geom_text(data = disc_hist, inherit.aes = FALSE,
            aes(x = X0 + w, y = value, label = n),
            hjust = -0.5, size = 4.2, colour = "grey25") +
  facet_wrap(~ parameter, scales = "free_y", nrow = 1, labeller = label_parsed) +
  scale_x_continuous(limits = c(0, 1), expand = expansion(mult = c(0.04, 0.12))) +
  labs(title = "Tuned hyperparameters vs. search grid",
       subtitle = paste0("Dashed lines = search-grid bounds; violin = continuous, ",
                         "lollipop = integer parameter"),
       x = NULL, y = NULL) +
  theme_paper

# ── Separate plot for the outcome metrics (paper notation: p* and power) ───────
# Certified patient benefit p* = final_avg_ens / T and certified worst-case power.
outcome_levels <- c("p_star", "power")
outcome_labels <- c(p_star = "italic(p)^'*'",
                    power  = "plain(power)")

df_outcomes <- df_out |>
  transmute(p_star = final_p_star,
            power  = final_min_power) |>
  pivot_longer(everything(), names_to = "column", values_to = "value") |>
  mutate(metric = factor(column, levels = outcome_levels,
                         labels = outcome_labels[outcome_levels]))

p_outcomes <- ggplot(df_outcomes, aes(x = metric, y = value)) +
  geom_violin(fill = "#fddbc7", colour = "grey30", alpha = 0.8,
              trim = FALSE, scale = "width") +
  geom_jitter(width = 0.06, height = 0, size = 1.7, alpha = 0.4,
              colour = "grey20") +
  facet_wrap(~ metric, scales = "free", nrow = 1, labeller = label_parsed) +
  labs(title = "Resulting certified outcomes",
       subtitle = NULL,
       x = NULL, y = NULL) +
  theme_paper

# ── Combine into one figure: hyperparameters on top, outcomes below ───────────
p_combined <- p_params / p_outcomes +
  plot_layout(heights = c(1, 1)) +
  plot_annotation(
    title = sprintf(
      "Lipschitz-certified AP-Test calibration: variability across %d runs", n_hp),
    subtitle = sprintf("%d/%d runs certified", n_certified, n_total),
    tag_levels = "a",
    theme = theme(plot.title    = element_text(face = "bold", size = 24),
                  plot.subtitle = element_text(size = 16),
                  plot.tag      = element_text(size = 20, face = "bold")))

p_combined

# ── Output ─────────────────────────────────────────────────────────────────────
out_dir <- file.path(base_dir, "plots")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

ggsave(file.path(out_dir, "ess_variability_ap_combined.pdf"), p_combined,
       width = 13, height = 11)
ggsave(file.path(out_dir, "ess_variability_ap_combined.jpg"), p_combined,
       width = 13, height = 11, dpi = 300)

message("Saved combined figure to: ",
        file.path(out_dir, "ess_variability_ap_combined.{pdf,jpg}"))
