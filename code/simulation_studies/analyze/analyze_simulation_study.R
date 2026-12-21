library(tidyverse)

T_TOTAL <- 140

# ── Locate this script's directory (works in RStudio, source(), Rscript) ──────
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0)
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  if (!is.null(sys.frames()[[1]]$ofile))
    return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
    return(dirname(rstudioapi::getSourceEditorContext()$path))
  # Shift+Enter in VS Code sets none of the markers above: walk up from
  # getwd(), at each level also trying code/<rel> and */code/<rel>.
  rel <- "simulation_studies/analyze"
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in c(".", "analyze", rel, file.path("code", rel), file.path("*", "code", rel)))
      for (cand in Sys.glob(file.path(d, s)))
        if (file.exists(file.path(cand, "analyze_simulation_study.R"))) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) stop("cannot locate simulation_studies/analyze from ", getwd())
    d <- up
  }
}
base_dir <- get_script_dir()

# Read the shipped production CSVs (results/delivered/ is a sibling of analyze/)
dat <- read.csv(file.path(base_dir, "../results/delivered/simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new.csv"))
dat2 <- read.csv(file.path(base_dir, "../results/delivered/simulation_prior_differences_unkv_burn_in_new_new.csv"))
# N_init = T rows are kept: equal randomization, the AP statistic comes from the
# posterior after all T outcomes.



dat$pstar  <- dat$ENS_HA  / T_TOTAL
dat2$pstar <- dat2$ENS_HA / T_TOTAL

dat$ENS_HA
dat %>% glimpse()




dat[dat$Power_Allo < dat$Power_Randomization_t, ] %>%
  select(tp, n, m, pstar, Power_Randomization_t, Power_Allo)


cor.test(dat$ENS_HA, dat$Power_Randomization_t, method = "spearman")
cor.test(dat$ENS_HA, dat$Power_Allo, method = "spearman")


dat_n2 <- dat %>% filter(n == 2)
dat_n5 <- dat %>% filter(n == 5)
dat_n10 <- dat %>% filter(n == 10)
dat_n20 <- dat %>% filter(n == 20)


cor.test(dat_n2$ENS_HA, dat_n2$Power_Randomization_t, method = "spearman")
cor.test(dat_n2$ENS_HA, dat_n2$Power_Allo, method = "spearman")

cor.test(dat_n5$ENS_HA, dat_n5$Power_Randomization_t, method = "spearman")
cor.test(dat_n5$ENS_HA, dat_n5$Power_Allo, method = "spearman")


cor.test(dat_n10$ENS_HA, dat_n10$Power_Randomization_t, method = "spearman")
cor.test(dat_n10$ENS_HA, dat_n10$Power_Allo, method = "spearman")

cor.test(dat_n20$ENS_HA, dat_n20$Power_Randomization_t, method = "spearman")
cor.test(dat_n20$ENS_HA, dat_n20$Power_Allo, method = "spearman")


# Store rho values in the table
rho_randomization_n2 <- cor.test(dat_n2$ENS_HA, dat_n2$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n2 <- cor.test(dat_n2$ENS_HA, dat_n2$Power_Allo, method = "spearman")$estimate

rho_randomization_n5 <- cor.test(dat_n5$ENS_HA, dat_n5$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n5 <- cor.test(dat_n5$ENS_HA, dat_n5$Power_Allo, method = "spearman")$estimate

rho_randomization_n10 <- cor.test(dat_n10$ENS_HA, dat_n10$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n10 <- cor.test(dat_n10$ENS_HA, dat_n10$Power_Allo, method = "spearman")$estimate

rho_randomization_n20 <- cor.test(dat_n20$ENS_HA, dat_n20$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n20 <- cor.test(dat_n20$ENS_HA, dat_n20$Power_Allo, method = "spearman")$estimate

# Create table
rho_table <- data.frame(
  Test = c("Randomization Test", "AP test (Power_Allo)"),
  n_2 = c(rho_randomization_n2, rho_allo_n2),
  n_5 = c(rho_randomization_n5, rho_allo_n5),
  n_10 = c(rho_randomization_n10, rho_allo_n10),
  n_20 = c(rho_randomization_n20, rho_allo_n20)
)

print(rho_table)


# ---- Same analysis for dat2 (burn-in) ----
dat2_n2  <- dat2 %>% filter(n == 2)
dat2_n5  <- dat2 %>% filter(n == 5)
dat2_n10 <- dat2 %>% filter(n == 10)
dat2_n20 <- dat2 %>% filter(n == 20)

cor.test(dat2_n2$ENS_HA,  dat2_n2$Power_Randomization_t,  method = "spearman")
cor.test(dat2_n2$ENS_HA,  dat2_n2$Power_Allo,             method = "spearman")

cor.test(dat2_n5$ENS_HA,  dat2_n5$Power_Randomization_t,  method = "spearman")
cor.test(dat2_n5$ENS_HA,  dat2_n5$Power_Allo,             method = "spearman")

cor.test(dat2_n10$ENS_HA, dat2_n10$Power_Randomization_t, method = "spearman")
cor.test(dat2_n10$ENS_HA, dat2_n10$Power_Allo,            method = "spearman")

cor.test(dat2_n20$ENS_HA, dat2_n20$Power_Randomization_t, method = "spearman")
cor.test(dat2_n20$ENS_HA, dat2_n20$Power_Allo,            method = "spearman")

# Store rho values in the table
rho_randomization_n2_b  <- cor.test(dat2_n2$ENS_HA,  dat2_n2$Power_Randomization_t,  method = "spearman")$estimate
rho_allo_n2_b           <- cor.test(dat2_n2$ENS_HA,  dat2_n2$Power_Allo,             method = "spearman")$estimate

rho_randomization_n5_b  <- cor.test(dat2_n5$ENS_HA,  dat2_n5$Power_Randomization_t,  method = "spearman")$estimate
rho_allo_n5_b           <- cor.test(dat2_n5$ENS_HA,  dat2_n5$Power_Allo,             method = "spearman")$estimate

rho_randomization_n10_b <- cor.test(dat2_n10$ENS_HA, dat2_n10$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n10_b          <- cor.test(dat2_n10$ENS_HA, dat2_n10$Power_Allo,            method = "spearman")$estimate

rho_randomization_n20_b <- cor.test(dat2_n20$ENS_HA, dat2_n20$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n20_b          <- cor.test(dat2_n20$ENS_HA, dat2_n20$Power_Allo,            method = "spearman")$estimate

rho_table_burnin <- data.frame(
  Test = c("Randomization Test", "AP test (Power_Allo)"),
  n_2  = c(rho_randomization_n2_b,  rho_allo_n2_b),
  n_5  = c(rho_randomization_n5_b,  rho_allo_n5_b),
  n_10 = c(rho_randomization_n10_b, rho_allo_n10_b),
  n_20 = c(rho_randomization_n20_b, rho_allo_n20_b)
)

print(rho_table_burnin)


# ---- Combined correlations (dat + dat2) ----
corr_cols  <- c("n", "ENS_HA", "Power_Randomization_t", "Power_Allo")
dat_corr_c <- rbind(dat[, corr_cols], dat2[, corr_cols])

dat_c_n2  <- dat_corr_c %>% filter(n == 2)
dat_c_n5  <- dat_corr_c %>% filter(n == 5)
dat_c_n10 <- dat_corr_c %>% filter(n == 10)
dat_c_n20 <- dat_corr_c %>% filter(n == 20)

rho_randomization_n2_c  <- cor.test(dat_c_n2$ENS_HA,  dat_c_n2$Power_Randomization_t,  method = "spearman")$estimate
rho_allo_n2_c           <- cor.test(dat_c_n2$ENS_HA,  dat_c_n2$Power_Allo,             method = "spearman")$estimate

rho_randomization_n5_c  <- cor.test(dat_c_n5$ENS_HA,  dat_c_n5$Power_Randomization_t,  method = "spearman")$estimate
rho_allo_n5_c           <- cor.test(dat_c_n5$ENS_HA,  dat_c_n5$Power_Allo,             method = "spearman")$estimate

rho_randomization_n10_c <- cor.test(dat_c_n10$ENS_HA, dat_c_n10$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n10_c          <- cor.test(dat_c_n10$ENS_HA, dat_c_n10$Power_Allo,            method = "spearman")$estimate

rho_randomization_n20_c <- cor.test(dat_c_n20$ENS_HA, dat_c_n20$Power_Randomization_t, method = "spearman")$estimate
rho_allo_n20_c          <- cor.test(dat_c_n20$ENS_HA, dat_c_n20$Power_Allo,            method = "spearman")$estimate

rho_table_combined <- data.frame(
  Test = c("Randomization Test", "AP test (Power_Allo)"),
  n_2  = c(rho_randomization_n2_c,  rho_allo_n2_c),
  n_5  = c(rho_randomization_n5_c,  rho_allo_n5_c),
  n_10 = c(rho_randomization_n10_c, rho_allo_n10_c),
  n_20 = c(rho_randomization_n20_c, rho_allo_n20_c)
)

print(rho_table_combined)


# Scatterplots
# Overall data (dat + dat2 combined)
scatter_cols <- c("pstar", "Power_Randomization_t", "Power_Allo")
dat_all <- rbind(dat[, scatter_cols], dat2[, scatter_cols])

plot(dat_all$pstar, dat_all$Power_Randomization_t, col = "blue", pch = 16,
     main = "p* vs Power (All data, main + burn-in)", xlab = "p*", ylab = "Power")
points(dat_all$pstar, dat_all$Power_Allo, col = "red", pch = 16)
lines(lowess(dat_all$pstar, dat_all$Power_Randomization_t), col = "darkblue", lwd = 2)
lines(lowess(dat_all$pstar, dat_all$Power_Allo), col = "darkred", lwd = 2)
legend("topright", legend = c("Power_Randomization_t", "Power_Allo"),
       col = c("blue", "red"), pch = 16)

# ggplot2 scatterplots in 2x2 grid
library(gridExtra)
library(reshape2)

# Prepare data for ggplot
dat_n2_long <- dat_n2 %>% 
  select(pstar, Power_Randomization_t, Power_Allo) %>%
  melt(id.vars = "pstar", variable.name = "Power_Type", value.name = "Power")

dat_n5_long <- dat_n5 %>% 
  select(pstar, Power_Randomization_t, Power_Allo) %>%
  melt(id.vars = "pstar", variable.name = "Power_Type", value.name = "Power")

dat_n10_long <- dat_n10 %>% 
  select(pstar, Power_Randomization_t, Power_Allo) %>%
  melt(id.vars = "pstar", variable.name = "Power_Type", value.name = "Power")

dat_n20_long <- dat_n20 %>% 
  select(pstar, Power_Randomization_t, Power_Allo) %>%
  melt(id.vars = "pstar", variable.name = "Power_Type", value.name = "Power")

# Create ggplot objects
base_theme <- theme_minimal(base_size = 20) +
  theme(
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    legend.background = element_rect(fill = "white", color = NA),
    legend.key = element_rect(fill = "white", color = NA),
    plot.title = element_text(size = 18, face = "bold"),
    plot.subtitle = element_text(size = 20),
    axis.title = element_text(size = 20),
    axis.text = element_text(size = 18),
    legend.title = element_text(size = 18),
    legend.text = element_text(size = 18),
    panel.grid.major = element_line(color = "grey90"),
    panel.grid.minor = element_line(color = "grey95")
  )

p1 <- ggplot(dat_n2_long, aes(x = pstar, y = Power, color = Power_Type)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_smooth(method = "loess", se = FALSE) +
  scale_color_manual(values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
                     labels = c("Power_Randomization_t" = "Randomization T-test", "Power_Allo" = "Power AP Test")) +
  labs(title = bquote("p* vs Power (" ~ ESS[0] == 2 ~ ")"), x = "p*", y = "Power", color = NULL) +
  base_theme +
  theme(legend.position = "bottom", 
        plot.margin = margin(10, 20, 20, 10),
        panel.spacing = unit(0, "lines"))


p2 <- ggplot(dat_n5_long, aes(x = pstar, y = Power, color = Power_Type)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_smooth(method = "loess", se = FALSE) +
  scale_color_manual(values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
                     labels = c("Power_Randomization_t" = "Randomization T-test", "Power_Allo" = "Power AP Test")) +
  labs(title = bquote("p* vs Power (" ~ ESS[0] == 5 ~ ")"), x = "p*", y = "Power", color = NULL) +
  base_theme +
  theme(legend.position = "bottom",
        plot.margin = margin(10, 20, 20, 10),
        panel.spacing = unit(0, "lines"))

p3 <- ggplot(dat_n10_long, aes(x = pstar, y = Power, color = Power_Type)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_smooth(method = "loess", se = FALSE) +
  scale_color_manual(values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
                     labels = c("Power_Randomization_t" = "Randomization T-test", "Power_Allo" = "Power AP Test")) +
  labs(title = bquote("p* vs Power (" ~ ESS[0] == 10 ~ ")"), x = "p*", y = "Power", color = NULL) +
  base_theme +
  theme(legend.position = "bottom",
        plot.margin = margin(10, 20, 20, 10),
        panel.spacing = unit(0, "lines"))

p4 <- ggplot(dat_n20_long, aes(x = pstar, y = Power, color = Power_Type)) +
  geom_point(alpha = 0.6, size = 2) +
  geom_smooth(method = "loess", se = FALSE) +
  scale_color_manual(values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
                     labels = c("Power_Randomization_t" = "Randomization T-test", "Power_Allo" = "Power AP Test")) +
  labs(title = bquote("p* vs Power (" ~ ESS[0] == 20 ~ ")"), x = "p*", y = "Power", color = NULL) +
  base_theme +
  theme(legend.position = "bottom",
        plot.margin = margin(10, 20, 20, 10),
        panel.spacing = unit(0, "lines"))

# 2x2 grid with one shared legend on the right
library(ggpubr)
combined_plot <- ggarrange(
  p1, p2, p3, p4,
  ncol = 2, nrow = 2,
  common.legend = TRUE,
  legend = "bottom",
  align = "hv"
)

combined_plot

# Save wider than tall
# Vector PDF rather than a 1200-dpi raster: the panels are points and lines, so
# the PDF is both sharper and ~30x smaller. cairo_pdf is used throughout this
# package because the labels carry Unicode (sigma, subscripts).
ggsave(
  filename = file.path(base_dir, "../plots/pstar_vs_power_grid_wide.pdf"),
  plot = combined_plot,
  width = 12,
  height = 8,
  device = cairo_pdf,
  bg = "white"
)

# ---- Helper: 2x2 p* vs Power grid for arbitrary data source ----
make_pstar_grid <- function(df_src) {
  n_values <- c(2, 5, 10, 20)

  build_panel <- function(n_val) {
    sub <- df_src %>%
      filter(n == n_val) %>%
      select(pstar, Power_Randomization_t, Power_Allo) %>%
      melt(id.vars = "pstar", variable.name = "Power_Type", value.name = "Power")

    ggplot(sub, aes(x = pstar, y = Power, color = Power_Type)) +
      geom_point(alpha = 0.6, size = 2) +
      geom_smooth(method = "loess", se = FALSE) +
      scale_color_manual(
        values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
        labels = c("Power_Randomization_t" = "Randomization T-test",
                   "Power_Allo" = "Power AP Test")
      ) +
      labs(title = bquote("p* vs Power (" ~ ESS[0] == .(n_val) ~ ")"),
           x = "p*", y = "Power", color = NULL) +
      base_theme +
      theme(legend.position = "bottom",
            plot.margin = margin(10, 20, 20, 10),
            panel.spacing = unit(0, "lines"))
  }

  panels <- lapply(n_values, build_panel)
  ggarrange(plotlist = panels, ncol = 2, nrow = 2,
            common.legend = TRUE, legend = "bottom", align = "hv")
}

# ---- Burn-in only ----
burnin_plot <- make_pstar_grid(dat2)
ggsave(
  filename = file.path(base_dir, "../plots/pstar_vs_power_grid_wide_burnin.pdf"),
  plot = burnin_plot,
  width = 12, height = 8, device = cairo_pdf, bg = "white"
)

# ---- Combined (main + burn-in) ----
common_cols <- c("n", "pstar", "Power_Randomization_t", "Power_Allo")
dat_combined <- rbind(
  cbind(dat[,  common_cols], source = "main"),
  cbind(dat2[, common_cols], source = "burn-in")
)

cat("\n=== Combined dataset (main + burn-in) ===\n")
cat("Total rows:", nrow(dat_combined), "\n")
print(table(source = dat_combined$source, n = dat_combined$n))

# Helper that distinguishes both data sources via shape + linetype
make_pstar_grid_sources <- function(df_src) {
  n_values <- c(2, 5, 10, 20)

  build_panel <- function(n_val) {
    sub <- df_src %>%
      filter(n == n_val) %>%
      select(pstar, source, Power_Randomization_t, Power_Allo) %>%
      melt(id.vars = c("pstar", "source"),
           variable.name = "Power_Type", value.name = "Power")

    ggplot(sub, aes(x = pstar, y = Power,
                    color = Power_Type, shape = source, linetype = source)) +
      geom_point(alpha = 0.6, size = 2) +
      geom_smooth(method = "loess", se = FALSE) +
      scale_color_manual(
        values = c("Power_Randomization_t" = "#d95f02", "Power_Allo" = "#1f78b4"),
        labels = c("Power_Randomization_t" = "Randomization T-test",
                   "Power_Allo" = "Power AP Test")
      ) +
      scale_shape_manual(values = c("main" = 16, "burn-in" = 17)) +
      scale_linetype_manual(values = c("main" = "solid", "burn-in" = "dashed")) +
      labs(title = bquote("p* vs Power (" ~ ESS[0] == .(n_val) ~ ")"),
           x = "p*", y = "Power",
           color = NULL, shape = "Source", linetype = "Source") +
      base_theme +
      theme(legend.position = "bottom",
            plot.margin = margin(10, 20, 20, 10),
            panel.spacing = unit(0, "lines"))
  }

  panels <- lapply(n_values, build_panel)
  ggarrange(plotlist = panels, ncol = 2, nrow = 2,
            common.legend = TRUE, legend = "bottom", align = "hv")
}

combined_both_plot <- make_pstar_grid_sources(dat_combined)
ggsave(
  filename = file.path(base_dir, "../plots/pstar_vs_power_grid_wide_combined.pdf"),
  plot = combined_both_plot,
  width = 12, height = 8, device = cairo_pdf, bg = "white"
)

