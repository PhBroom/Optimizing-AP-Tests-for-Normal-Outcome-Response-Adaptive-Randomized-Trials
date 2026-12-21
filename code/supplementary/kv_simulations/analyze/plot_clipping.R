library(tidyverse)
library(ggplot2)
library(ggpubr)

# Resolve paths from this script's own location instead of the working
# directory, so the script runs from anywhere (Rscript, source(), or an editor
# selection sent to the console).
SCRIPT_DIR_DEFAULT <- ""  # optional absolute override, empty = search inside the repo

script_dir <- local({
  ok <- function(d) length(d) == 1 && !is.na(d) && nzchar(d) &&
    file.exists(file.path(d, "plot_clipping.R"))
  args <- commandArgs(FALSE)
  hit <- grep("^--file=", args, value = TRUE)
  if (length(hit)) return(dirname(normalizePath(sub("^--file=", "", hit[1]))))
  ofile <- sys.frame(1)$ofile
  if (!is.null(ofile) && nzchar(ofile)) return(dirname(normalizePath(ofile)))
  if (ok(SCRIPT_DIR_DEFAULT)) return(normalizePath(SCRIPT_DIR_DEFAULT))
  # Walk up from getwd(), at each level also trying code/... and */code/... below it.
  rel <- "supplementary/kv_simulations/analyze"
  suffixes <- c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel))
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in suffixes) for (cand in Sys.glob(file.path(d, s)))
      if (ok(cand)) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) stop("cannot locate ", rel, " from ", getwd())
    d <- up
  }
})

TOPIC_DIR <- dirname(script_dir)
out <- read.csv(file.path(TOPIC_DIR, "results", "delivered", "clipping_kv_test.csv"))

x      <- out$clipping
ens    <- out$ENS_HA
pstar  <- ens / 100          # p* = ENS / T, T = 100 in this study
pw_rand <- out$power_rand_t
pw_rp   <- out$power_RP_test

# first index where the AP test power (column power_RP_test) is no longer 0
first_nonzero <- which(pw_rp > 0.0)[1]
if (is.na(first_nonzero)) {
    stop("power_rp_test is 0 everywhere")
}
idx <- first_nonzero:length(x)

# Guard against zero-range divisions
safe_range <- function(v) {
    r <- max(v) - min(v)
    if (r == 0) 1e-8 else r
}

# Shared theme
theme_base <- theme_bw() +
    theme(
        legend.position    = "bottom",
        panel.grid.major   = element_line(color = "grey90"),
        panel.grid.minor   = element_line(color = "grey95"),
        aspect.ratio       = 0.55,
        legend.direction   = "horizontal",
        legend.box         = "horizontal",
        axis.title         = element_text(size = 26),
        axis.text          = element_text(size = 22),
        legend.text        = element_text(size = 22),
        legend.key.size    = unit(2.0, "cm"),
        plot.title         = element_text(hjust = 0.5, size = 26)
    )

# Shared scale values (all 3 series)
col_all  <- c("p*" = "#E91E63",
              "Power Randomization T-test" = "#FF6F00",
              "Power AP Test" = "#1E88E5")
lt_all   <- c("p*" = "solid",
              "Power Randomization T-test" = "solid",
              "Power AP Test" = "dotted")
sh_all   <- c("p*" = 16,
              "Power Randomization T-test" = 16,
              "Power AP Test" = 15)

# ---- Plot A: all clipping values, all 3 series ----
d_all <- data.frame(
    clipping    = x,
    pstar       = pstar,
    Power_rand  = pw_rand,
    Power_RP    = pw_rp
)

ps_min_all    <- min(d_all$pstar)
ps_max_all    <- max(d_all$pstar)
ps_range_all  <- safe_range(d_all$pstar)
pw_min_all    <- min(c(d_all$Power_rand, d_all$Power_RP))
pw_max_all    <- max(c(d_all$Power_rand, d_all$Power_RP))
pw_range_all  <- safe_range(c(d_all$Power_rand, d_all$Power_RP))

d_all$rand_sc <- (d_all$Power_rand - pw_min_all) / pw_range_all * ps_range_all + ps_min_all
d_all$rp_sc   <- (d_all$Power_RP   - pw_min_all) / pw_range_all * ps_range_all + ps_min_all

p_all <- ggplot(d_all, aes(x = clipping)) +
    geom_line(aes(y = pstar,    color = "p*",                          linetype = "p*"),                          linewidth = 0.9) +
    geom_point(aes(y = pstar,   color = "p*",                          shape    = "p*"),                          size = 3) +
    geom_line(aes(y = rand_sc,  color = "Power Randomization T-test",  linetype = "Power Randomization T-test"),  linewidth = 0.9) +
    geom_point(aes(y = rand_sc, color = "Power Randomization T-test",  shape    = "Power Randomization T-test"),  size = 3) +
    geom_line(aes(y = rp_sc,    color = "Power AP Test",               linetype = "Power AP Test"),               linewidth = 0.9) +
    geom_point(aes(y = rp_sc,   color = "Power AP Test",               shape    = "Power AP Test"),               size = 3) +
    scale_y_continuous(
        name     = "p*",
        limits   = c(ps_min_all, ps_max_all),
        sec.axis = sec_axis(
            ~ (. - ps_min_all) / ps_range_all * pw_range_all + pw_min_all,
            name = "Power"
        )
    ) +
    scale_color_manual(values = col_all) +
    scale_linetype_manual(values = lt_all) +
    scale_shape_manual(values = sh_all) +
    labs(x = "Clipping", color = "", linetype = "", shape = "") +
    guides(color = guide_legend(order = 1), linetype = guide_legend(order = 1), shape = guide_legend(order = 1)) +
    theme_base

# ---- Plot B: filtered (non-zero AP range), all 3 series ----
d_filt <- data.frame(
    clipping    = x[idx],
    pstar       = pstar[idx],
    Power_rand  = pw_rand[idx],
    Power_RP    = pw_rp[idx]
)

ps_min_f    <- min(d_filt$pstar)
ps_max_f    <- max(d_filt$pstar)
ps_range_f  <- safe_range(d_filt$pstar)
pw_min_f    <- min(c(d_filt$Power_rand, d_filt$Power_RP))
pw_max_f    <- max(c(d_filt$Power_rand, d_filt$Power_RP))
pw_range_f  <- safe_range(c(d_filt$Power_rand, d_filt$Power_RP))

d_filt$rand_sc <- (d_filt$Power_rand - pw_min_f) / pw_range_f * ps_range_f + ps_min_f
d_filt$rp_sc   <- (d_filt$Power_RP   - pw_min_f) / pw_range_f * ps_range_f + ps_min_f

p_filt <- ggplot(d_filt, aes(x = clipping)) +
    geom_line(aes(y = pstar,    color = "p*",                          linetype = "p*"),                          linewidth = 0.9) +
    geom_point(aes(y = pstar,   color = "p*",                          shape    = "p*"),                          size = 3) +
    geom_line(aes(y = rand_sc,  color = "Power Randomization T-test",  linetype = "Power Randomization T-test"),  linewidth = 0.9) +
    geom_point(aes(y = rand_sc, color = "Power Randomization T-test",  shape    = "Power Randomization T-test"),  size = 3) +
    geom_line(aes(y = rp_sc,    color = "Power AP Test",               linetype = "Power AP Test"),               linewidth = 0.9) +
    geom_point(aes(y = rp_sc,   color = "Power AP Test",               shape    = "Power AP Test"),               size = 3) +
    scale_y_continuous(
        name     = "p*",
        limits   = c(ps_min_f, ps_max_f),
        sec.axis = sec_axis(
            ~ (. - ps_min_f) / ps_range_f * pw_range_f + pw_min_f,
            name = "Power"
        )
    ) +
    scale_color_manual(values = col_all) +
    scale_linetype_manual(values = lt_all) +
    scale_shape_manual(values = sh_all) +
    labs(x = "Clipping", color = "", linetype = "", shape = "") +
    guides(color = guide_legend(order = 1), linetype = guide_legend(order = 1), shape = guide_legend(order = 1)) +
    theme_base

# ---- Plot C: all clipping, without AP test ----
d_no_ap <- data.frame(
    clipping   = x,
    pstar      = pstar,
    Power_rand = pw_rand
)

ps_min_na   <- min(d_no_ap$pstar)
ps_max_na   <- max(d_no_ap$pstar)
ps_range_na <- safe_range(d_no_ap$pstar)
pw_min_na   <- min(d_no_ap$Power_rand)
pw_max_na   <- max(d_no_ap$Power_rand)
pw_range_na <- safe_range(d_no_ap$Power_rand)

d_no_ap$rand_sc <- (d_no_ap$Power_rand - pw_min_na) / pw_range_na * ps_range_na + ps_min_na

p_no_ap <- ggplot(d_no_ap, aes(x = clipping)) +
    geom_line(aes(y = pstar,    color = "p*",                          linetype = "p*"),                          linewidth = 0.9) +
    geom_point(aes(y = pstar,   color = "p*",                          shape    = "p*"),                          size = 3) +
    geom_line(aes(y = rand_sc,  color = "Power Randomization T-test",  linetype = "Power Randomization T-test"),  linewidth = 0.9) +
    geom_point(aes(y = rand_sc, color = "Power Randomization T-test",  shape    = "Power Randomization T-test"),  size = 3) +
    scale_y_continuous(
        name     = "p*",
        limits   = c(ps_min_na, ps_max_na),
        sec.axis = sec_axis(
            ~ (. - ps_min_na) / ps_range_na * pw_range_na + pw_min_na,
            name = "Power"
        )
    ) +
    scale_color_manual(values = col_all[c("p*", "Power Randomization T-test")]) +
    scale_linetype_manual(values = lt_all[c("p*", "Power Randomization T-test")]) +
    scale_shape_manual(values = sh_all[c("p*", "Power Randomization T-test")]) +
    labs(x = "Clipping", color = "", linetype = "", shape = "") +
    guides(color = guide_legend(order = 1), linetype = guide_legend(order = 1), shape = guide_legend(order = 1)) +
    theme_base

# ---- Plot D: AP test only in non-zero range ----
d_ap <- data.frame(
    clipping = x[idx],
    pstar    = pstar[idx],
    Power_RP = pw_rp[idx]
)

ps_min_ap   <- min(d_ap$pstar)
ps_max_ap   <- max(d_ap$pstar)
ps_range_ap <- safe_range(d_ap$pstar)
pw_min_ap   <- min(d_ap$Power_RP)
pw_max_ap   <- max(d_ap$Power_RP)
pw_range_ap <- safe_range(d_ap$Power_RP)

d_ap$rp_sc <- (d_ap$Power_RP - pw_min_ap) / pw_range_ap * ps_range_ap + ps_min_ap

p_ap_only <- ggplot(d_ap, aes(x = clipping)) +
    geom_line(aes(y = pstar,  color = "p*",             linetype = "p*"),             linewidth = 0.9) +
    geom_point(aes(y = pstar, color = "p*",             shape    = "p*"),             size = 3) +
    geom_line(aes(y = rp_sc,  color = "Power AP Test",  linetype = "Power AP Test"),  linewidth = 0.9) +
    geom_point(aes(y = rp_sc, color = "Power AP Test",  shape    = "Power AP Test"),  size = 3) +
    scale_y_continuous(
        name     = "p*",
        limits   = c(ps_min_ap, ps_max_ap),
        sec.axis = sec_axis(
            ~ (. - ps_min_ap) / ps_range_ap * pw_range_ap + pw_min_ap,
            name = "Power"
        )
    ) +
    scale_color_manual(values = col_all[c("p*", "Power AP Test")]) +
    scale_linetype_manual(values = lt_all[c("p*", "Power AP Test")]) +
    scale_shape_manual(values = sh_all[c("p*", "Power AP Test")]) +
    labs(x = "Clipping", color = "", linetype = "", shape = "") +
    guides(color = guide_legend(order = 1), linetype = guide_legend(order = 1), shape = guide_legend(order = 1)) +
    theme_base

# Show individual plots
p_all
p_filt
p_no_ap
p_ap_only

# Combine in a 2x2 grid with the shared legend of p_all (all 3 items)
common_leg <- get_legend(p_all)

grid_plots <- ggarrange(
    p_all     + theme(legend.position = "none"),
    p_filt    + theme(legend.position = "none"),
    p_no_ap   + theme(legend.position = "none"),
    p_ap_only + theme(legend.position = "none"),
    ncol = 2, nrow = 2,
    labels     = c("A", "B", "C", "D"),
    font.label = list(size = 26, face = "bold")
)

final_plot <- ggarrange(grid_plots, common_leg, nrow = 2, heights = c(10, 1))

# Save
out_dir <- file.path(TOPIC_DIR, "plots")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

ggsave(
    file.path(out_dir, "clipping_combined_plots.pdf"),
    final_plot, width = 16, height = 12, units = "in"
)

final_plot
