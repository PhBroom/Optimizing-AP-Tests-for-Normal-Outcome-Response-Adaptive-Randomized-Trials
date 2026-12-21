required <- c("ggplot2", "dplyr", "tidyr", "patchwork", "scales")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  stop(
    "Missing R packages: ", paste(missing, collapse = ", "),
    ". Install with install.packages(c(",
    paste(sprintf('"%s"', missing), collapse = ", "), "))."
  )
}
message("All plotting dependencies are available.")
