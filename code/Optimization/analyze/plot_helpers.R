library(ggplot2)
library(dplyr)
library(tidyr)
library(patchwork)
library(grid)

theme_base <- theme_bw(base_size = 20) +
  theme(
    strip.background = element_rect(fill = "grey92"),
    strip.text = element_text(size = 17),
    plot.title = element_text(size = 21, face = "bold"),
    plot.subtitle = element_text(size = 16),
    legend.position = "bottom",
    legend.text = element_text(size = 14),
    legend.title = element_text(size = 16),
    axis.text = element_text(size = 15),
    axis.title = element_text(size = 18)
  )

lab_ess0 <- expression("Prior ESS"[0])
lab_k <- "Robustness radius k  [·σ]"

# Wide colourbar so the tick labels (e.g. "0.00", "0.25", ..., "1.00") have
# enough room and don't overlap under the large base_size = 20 theme. The title
# sits above the bar rather than beside it: the outermost tick is centred on the
# bar's edge, so half of its label reaches past the bar and would run into a
# title placed to the left.
wide_colourbar <- guide_colorbar(
  barwidth = unit(8, "cm"), barheight = unit(0.5, "cm"),
  title.position = "top", title.hjust = 0.5)

save_plot <- function(plot, filename, out_dir, width = 9, height = 5.5) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  ggsave(file.path(out_dir, paste0(filename, ".pdf")), plot,
         width = width, height = height, device = cairo_pdf)
  ggsave(file.path(out_dir, paste0(filename, ".png")), plot,
         width = width, height = height, dpi = 300)
  invisible(plot)
}

tile_labels <- function(values, digits = 3, missing = "not\nadmissible") {
  ifelse(is.na(values), missing, formatC(values, format = "f", digits = digits))
}

pstar_heatmap <- function(data, title) {
  valid <- !is.na(data$final_p_star)
  n_valid <- sum(valid)
  data$p_rank <- NA_real_
  if (n_valid > 0) {
    data$p_rank[valid] <- rank(data$final_p_star[valid], ties.method = "average") / n_valid
  }
  data$tile_label <- tile_labels(data$final_p_star)
  # The fill is the rank of p*, so the colourbar ticks carry the observed p* at
  # those ranks (same convention as difference_heatmap), not the rank itself.
  tick_at <- unique(sapply(c(0, 0.25, 0.5, 0.75, 1),
                           function(p) which.min(abs(data$p_rank - p))))
  ggplot(data, aes(x = prior_ess_2, y = k_factor, fill = p_rank)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = tile_label), size = 4.0, lineheight = 0.85) +
    scale_fill_gradientn(
      colours = c("#d73027", "#ffffbf", "#1a9850"),
      values = c(0, 0.5, 1), limits = c(0, 1), na.value = "grey80",
      breaks = data$p_rank[tick_at], labels = tile_labels(data$final_p_star[tick_at]),
      name = expression(italic(p) * "*"), guide = wide_colourbar
    ) +
    scale_x_continuous(breaks = sort(unique(data$prior_ess_2))) +
    labs(title = title, x = lab_ess0, y = lab_k) +
    theme_base
}

# label_col names a column of ready-made tile labels and overrides the numeric
# formatting. It exists for panels where a missing value is not "we failed to
# measure this" but a statement about the design, e.g. the k = 0 row of the
# certificate panels, where no certificate is required in the first place and
# "not evaluated" would misdescribe an empty tile.
metric_heatmap <- function(data, metric, title, legend, digits = 3,
                           midpoint = NULL, missing = "not\nevaluated",
                           label_col = NULL) {
  values <- data[[metric]]
  data$tile_label <- if (is.null(label_col)) {
    tile_labels(values, digits, missing)
  } else {
    data[[label_col]]
  }
  base <- ggplot(data, aes(x = prior_ess_2, y = k_factor,
                           fill = .data[[metric]])) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = tile_label), size = 3.8, lineheight = 0.85) +
    scale_x_continuous(breaks = sort(unique(data$prior_ess_2))) +
    labs(title = title, x = lab_ess0, y = lab_k) +
    theme_base
  if (is.null(midpoint)) {
    base + scale_fill_gradient(low = "#f7fbff", high = "#08519c",
                               na.value = "grey80", name = legend,
                               guide = wide_colourbar)
  } else {
    limit <- max(abs(values - midpoint), na.rm = TRUE)
    if (!is.finite(limit) || limit == 0) limit <- 1
    base + scale_fill_gradient2(
      low = "#4575b4", mid = "grey96", high = "#d73027",
      midpoint = midpoint, limits = c(midpoint - limit, midpoint + limit),
      na.value = "grey80", name = legend, guide = wide_colourbar
    )
  }
}

power_heatmap <- function(data, title, limits) {
  data$tile_label <- tile_labels(data$final_min_power)
  ggplot(data, aes(x = prior_ess_2, y = k_factor, fill = final_min_power)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = tile_label), size = 3.8, lineheight = 0.85) +
    scale_fill_gradientn(
      colours = c("#d73027", "#ffffbf", "#1a9850"),
      values = scales::rescale(c(limits[1], 0.8, limits[2])),
      limits = limits, oob = scales::squish, na.value = "grey80",
      name = "power", guide = wide_colourbar
    ) +
    scale_x_continuous(breaks = sort(unique(data$prior_ess_2))) +
    labs(title = title, x = lab_ess0, y = lab_k) +
    theme_base
}

# Colour by signed quantile instead of by magnitude.
#
# With the k = 0 row in the grid the largest p* difference is roughly twice
# the largest one among the k > 0 cells, so a linear scale spends most of
# its colour range on nine cells and renders the remaining ninety as one pale
# block, and the differences the figure is about become invisible. The
# transform below ranks the negative and the positive values separately and
# maps each side onto [-1, 0) and (0, 1]. Zero therefore stays exactly at the
# neutral colour and the sign is still read off the hue, but every cell gets
# the same share of the colour range, so neighbouring cells stay
# distinguishable no matter how skewed the distribution is.
#
# The colour is thus ordinal, not proportional. Two things keep that readable:
# the exact value is printed in each tile, and the colourbar ticks are labelled
# with the observed values at those quantiles, so their uneven spacing shows
# the non-linearity directly. Panel (a) of the same figure already colours p*
# by rank, so the two panels follow the same convention.
signed_quantile_rank <- function(x) {
  out <- rep(NA_real_, length(x))
  neg <- !is.na(x) & x < 0
  pos <- !is.na(x) & x > 0
  out[!is.na(x) & x == 0] <- 0
  if (any(neg)) out[neg] <- -rank(-x[neg], ties.method = "average") / sum(neg)
  if (any(pos)) out[pos] <- rank(x[pos], ties.method = "average") / sum(pos)
  out
}

# Colourbar ticks for a signed-quantile fill: take positions in [-1, 1] and
# label each with the observed value sitting closest to it.
quantile_bar_ticks <- function(values, ranks,
                               positions = c(-1, -0.5, 0, 0.5, 1),
                               digits = 3) {
  keep <- !is.na(values) & !is.na(ranks)
  values <- values[keep]
  ranks <- ranks[keep]
  breaks <- numeric(0)
  labels <- character(0)
  for (p in positions) {
    if (p == 0) {
      breaks <- c(breaks, 0)
      labels <- c(labels, "0")
      next
    }
    side <- if (p < 0) ranks < 0 else ranks > 0
    if (!any(side)) next
    idx <- which(side)[which.min(abs(ranks[side] - p))]
    breaks <- c(breaks, ranks[idx])
    labels <- c(labels, formatC(values[idx], format = "f", digits = digits))
  }
  ok <- !duplicated(breaks)
  list(breaks = breaks[ok], labels = labels[ok])
}

difference_heatmap <- function(data) {
  # Raw (unmasked) p* difference of the selected AP/RT designs, shown and
  # coloured for every cell.
  value <- data$p_star_difference_ap_minus_randomization_test_all
  data$fill_rank <- signed_quantile_rank(value)
  ticks <- quantile_bar_ticks(value, data$fill_rank)
  data$tile_label <- tile_labels(value)
  ggplot(data, aes(x = prior_ess_2, y = k_factor, fill = fill_rank)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = tile_label), size = 3.8, lineheight = 0.85) +
    scale_fill_gradient2(
      low = "#4575b4", mid = "grey96", high = "#d73027",
      midpoint = 0, limits = c(-1, 1), na.value = "grey80",
      breaks = ticks$breaks, labels = ticks$labels,
      name = expression(italic(p)[AP]^"*" - italic(p)[RT]^"*"),
      guide = wide_colourbar
    ) +
    scale_x_continuous(breaks = sort(unique(data$prior_ess_2))) +
    labs(title = expression("AP Test minus Randomization Test patient benefit"),
         x = lab_ess0, y = lab_k) +
    theme_base
}
