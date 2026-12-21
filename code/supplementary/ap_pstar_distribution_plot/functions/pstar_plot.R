library(ggplot2)

make_ap_pstar_plot <- function(df, k, ess2) {
  required <- c("scenario", "scenario_center", "p_star", "reference_p_star", "Tsize")
  missing <- setdiff(required, names(df))
  if (length(missing)) {
    stop("Missing CSV columns: ", paste(missing, collapse = ", "))
  }
  if (!nrow(df)) stop("No p* simulations are available.")

  df$scenario <- factor(df$scenario, levels = unique(df$scenario))
  reference <- unique(df$reference_p_star)
  if (length(reference) != 1L || !is.finite(reference)) {
    stop("reference_p_star must be a single finite value.")
  }
  pct_below_half <- 100 * mean(df$p_star < 0.5, na.rm = TRUE)
  # p* only takes the values N1/T. Bins of width 2/T with edges between those
  # values hold two of them each (an edge bin can hold one, where the burn-in
  # rules out the other). A fixed bin count would hold a varying number of
  # values per bin and draw a spurious sawtooth.
  Tsize <- unique(df$Tsize)
  if (length(Tsize) != 1L) stop("Tsize must be a single value.")

  ggplot(df, aes(x = p_star, fill = scenario, colour = scenario)) +
    geom_histogram(aes(y = after_stat(density)), binwidth = 2 / Tsize,
                   boundary = 0.5 / Tsize,
                   position = "identity", alpha = 0.28, linewidth = 0.35) +
    geom_vline(xintercept = reference, colour = "black", linewidth = 0.9) +
    annotate("text", x = reference, y = Inf,
             label = sprintf("final p* = %.3f", reference),
             angle = 90, vjust = 1.4, hjust = 1.1, size = 5.0) +
    labs(
      title = sprintf("AP — p* distribution (k = %.1f, ESS\u2080 = %d)",
                      k, as.integer(ess2)),
      subtitle = sprintf(
        "Alternative hypothesis H\u2090 — %.1f%% of simulated trials have p* < 0.5",
        pct_below_half
      ),
      x = expression(paste(p^"*", " = ", N[1], "/T, share of patients on the superior arm")),
      y = "Density",
      fill = "Scenario",
      colour = "Scenario"
    ) +
    coord_cartesian(xlim = c(0, 1), clip = "off") +
    scale_fill_manual(values = c("#174872", "#da3c43", "#1b9e77")) +
    scale_colour_manual(values = c("#174872", "#da3c43", "#1b9e77")) +
    theme_minimal(base_size = 17) +
    theme(
      plot.title = element_text(face = "bold", colour = "#174872", size = 22),
      plot.subtitle = element_text(size = 17),
      axis.title = element_text(size = 18),
      axis.text = element_text(size = 15),
      legend.title = element_text(size = 16),
      legend.text = element_text(size = 15),
      panel.grid.minor = element_blank(),
      legend.position = "top"
    )
}
