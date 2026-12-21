#!/usr/bin/env Rscript

# =============================================================================
# Pointwise AP optimizer comparison: validate -> aggregate -> report -> plot
#
# Validation, aggregation, paper artifacts, and the figure in one file.  Ported
# from a Python aggregator (analyze/aggregate_results.py, removed 2026-07-21
# once this script had been verified against it).  Produces:
#
#   results/optimizer_comparison.csv          (one row per run)
#   results/optimizer_comparison_summary.csv  (one row per method x budget)
#   analyze/tables/optimizer_comparison_table.tex
#   analyze/tables/optimizer_comparison_text.tex
#   plots/patient_benefit_distribution.{pdf,png}
#
# Byte-compatibility notes (these are why some code below looks fussy):
#
#  * Seeds are derived from SHA256 and masked to 60 bits.  Doubles are exact
#    only up to 2^53, so seeds are handled as bit64::integer64 and compared as
#    decimal strings.
#  * Large integers stored in the checkpoints (final_recheck_seed) would be
#    silently rounded by any JSON parser that maps numbers to double.  All
#    top-level scalars are therefore taken as *literal text* from the raw file
#    and passed through to the CSV unchanged; the parsed (double) values are
#    used only for the numerical consistency checks.
#  * config_signature is a SHA256 over Python's canonical JSON encoding
#    (json.dumps(..., sort_keys=True, separators=(",", ":"))).  Reproducing it
#    requires preserving the int/float distinction of the original literals and
#    Python's shortest-roundtrip float repr, hence the small typed JSON parser.
#
# All paths are anchored to the study folder (PROJECT_DIR, located inside the
# repo), so Rscript, source(), the RStudio/VSCode run buttons, and pasting the
# file into a console all behave identically. Without checkpoints of a run of
# your own, aggregation is skipped and the delivered tables are plotted.
#
# Usage:
#   Rscript analyze/plot_optimizer_comparison.R
#   Rscript analyze/plot_optimizer_comparison.R --allow-incomplete
#   Rscript analyze/plot_optimizer_comparison.R --skip-aggregate   # plot only
#   Rscript analyze/plot_optimizer_comparison.R --base-dir=<path>  # moved study
# =============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(readr)
  library(jsonlite)
  library(openssl)
  library(bit64)
})

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

# Numerical tolerance for the checkpoint consistency checks.  Mirrors
# math.isclose(rel_tol = TOLERANCE, abs_tol = TOLERANCE) in the Python version.
TOLERANCE <- 1e-10

# Labels used in the summary CSV and the LaTeX artifacts (LaTeX en-dash).
METHOD_LABELS <- c(
  hyperopt_tpe    = "Hyperopt/TPE",
  random_search   = "Random search",
  latin_hypercube = "Latin hypercube",
  gp_ucb          = "GP--UCB"
)

# Budget shown in the plot.  Aggregation still covers every budget; only the
# figure is restricted to this one.
PLOT_BUDGET_EVALS <- 500

# Labels used in the plot (plain hyphen, as in the original plotting script).
PLOT_LABELS <- c(
  hyperopt_tpe    = "Hyperopt/TPE",
  random_search   = "Random search",
  latin_hypercube = "Latin hypercube",
  gp_ucb          = "GP-UCB"
)

SUPPORTED_METHODS <- c(
  "hyperopt_tpe", "random_search", "latin_hypercube", "gp_ucb"
)

# Design values the Julia backend fixes internally; drift must be rejected.
EXPECTED_DESIGN <- list(
  null_control_mean = 0.0,
  null_treatment_mean = 0.0,
  alternative_control_mean = 0.0,
  alternative_treatment_mean = -0.5,
  true_sigma = 0.9,
  Tsize = 140L,
  run_in = 140L,
  prior_ess_1 = 2L,
  prior_ess_2 = 2L,
  treatment_prior_shift = 0.0
)

# Config keys excluded from the signature: they change runtime only.
IGNORED_SIGNATURE_KEYS <- c("parallel", "resume_compatible_config_signatures")

# Metadata columns appended to every run row, in this order.
METADATA_FIELDS <- c(
  "created_utc", "python_version", "julia_version", "platform",
  "git_commit", "config_signature", "backend_sha256"
)

BACKEND_RELPATH <- file.path("functions", "simulate_pointwise_ap.jl")

# Anchor for every input and output path: the study folder, located inside the
# repo so the script behaves identically under Rscript, source(), or a console
# paste.  A candidate is accepted only if it holds the Julia backend.  Override
# with --base-dir=<path>.
locate_study_dir <- function() {
  rel <- "supplementary/pointwise_ap_optimizer_comparison"
  ok <- function(d) length(d) == 1 && !is.na(d) && nzchar(d) &&
    file.exists(file.path(d, BACKEND_RELPATH))
  hit <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(hit)) {
    cand <- dirname(dirname(normalizePath(sub("^--file=", "", hit[1]), mustWork = FALSE)))
    if (ok(cand)) return(cand)
  }
  for (i in rev(seq_len(sys.nframe()))) {
    of <- sys.frame(i)$ofile
    if (is.character(of) && length(of) == 1 && nzchar(of)) {
      cand <- dirname(dirname(normalizePath(of, mustWork = FALSE)))
      if (ok(cand)) return(cand)
    }
  }
  # Walk up from getwd(); at each level also try code/... and */code/... below it.
  suffixes <- c(".", "..", rel, file.path("code", rel), file.path("*", "code", rel))
  d <- normalizePath(getwd(), mustWork = FALSE)
  repeat {
    for (s in suffixes) for (cand in Sys.glob(file.path(d, s)))
      if (ok(cand)) return(normalizePath(cand))
    up <- dirname(d)
    if (up == d) return(NA_character_)
    d <- up
  }
}
PROJECT_DIR <- locate_study_dir()

# ---------------------------------------------------------------------------
# Paths and command line
# ---------------------------------------------------------------------------

args <- commandArgs(trailingOnly = TRUE)

get_arg <- function(prefix, default) {
  hit <- grep(paste0("^", prefix, "="), args, value = TRUE)
  if (length(hit)) sub(paste0("^", prefix, "="), "", tail(hit, 1)) else default
}
has_flag <- function(name) name %in% args

base_dir <- get_arg("--base-dir", PROJECT_DIR)
if (is.na(base_dir) || !dir.exists(base_dir)) {
  stop(
    "study folder not found: ", base_dir, "\n",
    "Run it from inside the repo, or pass --base-dir=<path>."
  )
}
base_dir <- normalizePath(base_dir, mustWork = TRUE)

config_path <- get_arg("--config", file.path(base_dir, "production_config.json"))
# Aggregation reads the checkpoints of a run you started yourself and writes
# its tables into results/generated/. The shipped production tables in
# results/delivered/ are the default plot input and are never overwritten.
checkpoint_dir <- get_arg(
  "--checkpoint-dir", file.path(base_dir, "results", "generated", "checkpoints")
)
output_path <- get_arg(
  "--out", file.path(base_dir, "results", "generated", "optimizer_comparison.csv")
)
summary_path <- get_arg(
  "--summary-out",
  file.path(base_dir, "results", "generated", "optimizer_comparison_summary.csv")
)
tables_dir <- get_arg(
  "--tables-dir", file.path(base_dir, "analyze", "tables")
)
plot_dir <- get_arg("--plot-dir", file.path(base_dir, "plots"))
delivered_path <- file.path(base_dir, "results", "delivered",
                            "optimizer_comparison.csv")
input_path <- get_arg(
  "--input", if (file.exists(delivered_path)) delivered_path else output_path)
allow_incomplete <- has_flag("--allow-incomplete")
skip_aggregate <- has_flag("--skip-aggregate")
skip_plots <- has_flag("--skip-plots")
# Without a run of your own (no checkpoints) there is nothing to aggregate; plot
# the delivered tables instead. Needed for Shift+Enter, which cannot pass flags.
if (!skip_aggregate &&
    length(list.files(checkpoint_dir, pattern = "\\.json$", recursive = TRUE)) == 0) {
  message("No checkpoints in ", checkpoint_dir,
          ": skipping aggregation, plotting ", input_path)
  skip_aggregate <- TRUE
}

# ---------------------------------------------------------------------------
# Python-compatible scalar formatting
# ---------------------------------------------------------------------------

# str(int) for integers that fit exactly into a double.
py_str_int <- function(value) {
  if (abs(value) > 2^53) {
    stop("integer too large to format exactly as a double: ", value)
  }
  sprintf("%.0f", value)
}

# repr(float): shortest decimal string that round-trips back to the same
# double, in Python's notation (fixed for 1e-4 <= |x| < 1e16, else exponential,
# always carrying a '.' or an exponent).
py_repr_double <- function(x) {
  if (is.nan(x)) return("NaN")
  if (is.infinite(x)) return(if (x > 0) "Infinity" else "-Infinity")
  ax <- abs(x)
  if (ax != 0 && (ax >= 1e16 || ax < 1e-4)) {
    for (digits in 0:17) {
      s <- sprintf("%.*e", digits, x)
      if (identical(as.numeric(s), x)) break
    }
    return(s)
  }
  for (decimals in 1:17) {
    s <- sprintf("%.*f", decimals, x)
    if (identical(as.numeric(s), x)) break
  }
  s
}

# json.dumps string encoding with ensure_ascii = True.
py_json_quote <- function(value) {
  codes <- utf8ToInt(value)
  if (length(codes) == 0) return("\"\"")
  pieces <- vapply(codes, function(code) {
    if (code == 34L) return("\\\"")
    if (code == 92L) return("\\\\")
    if (code == 10L) return("\\n")
    if (code == 13L) return("\\r")
    if (code == 9L) return("\\t")
    if (code == 8L) return("\\b")
    if (code == 12L) return("\\f")
    if (code < 32L) return(sprintf("\\u%04x", code))
    if (code < 127L) return(intToUtf8(code))
    if (code <= 0xFFFF) return(sprintf("\\u%04x", code))
    # Astral-plane characters would need surrogate pairs; refuse rather than
    # emit a signature that silently disagrees with Python.
    stop("non-BMP character in config string; cannot reproduce json.dumps")
  }, character(1))
  paste0("\"", paste0(pieces, collapse = ""), "\"")
}

# ---------------------------------------------------------------------------
# Type-preserving JSON parser (used for the small config file only)
# ---------------------------------------------------------------------------
# jsonlite maps every JSON number to a double, which erases the int/float
# distinction Python's re-serialization depends on.  This parser keeps it.

json_parse_typed <- function(text) {
  pos <- 1L
  n <- nchar(text)

  skip_ws <- function() {
    while (pos <= n && substr(text, pos, pos) %in% c(" ", "\t", "\n", "\r")) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L  # opening quote
    out <- character(0)
    repeat {
      ch <- substr(text, pos, pos)
      if (ch == "\"") {
        pos <<- pos + 1L
        break
      }
      if (ch == "\\") {
        esc <- substr(text, pos + 1L, pos + 1L)
        pos <<- pos + 2L
        out <- c(out, switch(esc,
          "\"" = "\"", "\\" = "\\", "/" = "/", "b" = "\b", "f" = "\f",
          "n" = "\n", "r" = "\r", "t" = "\t",
          "u" = {
            code <- strtoi(substr(text, pos, pos + 3L), 16L)
            pos <<- pos + 4L
            intToUtf8(code)
          },
          stop("invalid escape sequence: \\", esc)
        ))
      } else {
        out <- c(out, ch)
        pos <<- pos + 1L
      }
    }
    paste0(out, collapse = "")
  }

  parse_number <- function() {
    rest <- substr(text, pos, n)
    match <- regexpr("^-?[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?", rest)
    if (match == -1L) stop("invalid number at position ", pos)
    literal <- substr(rest, 1L, attr(match, "match.length"))
    pos <<- pos + nchar(literal)
    list(
      type = if (grepl("[.eE]", literal)) "float" else "int",
      value = as.numeric(literal),
      literal = literal
    )
  }

  parse_value <- function() {
    skip_ws()
    ch <- substr(text, pos, pos)
    if (ch == "{") {
      pos <<- pos + 1L
      keys <- character(0)
      vals <- list()
      skip_ws()
      if (substr(text, pos, pos) == "}") {
        pos <<- pos + 1L
      } else {
        repeat {
          skip_ws()
          keys <- c(keys, parse_string())
          skip_ws()
          pos <<- pos + 1L  # colon
          vals <- c(vals, list(parse_value()))
          skip_ws()
          sep <- substr(text, pos, pos)
          pos <<- pos + 1L
          if (sep == "}") break
          if (sep != ",") stop("expected ',' or '}' at position ", pos)
        }
      }
      return(list(type = "object", keys = keys, vals = vals))
    }
    if (ch == "[") {
      pos <<- pos + 1L
      vals <- list()
      skip_ws()
      if (substr(text, pos, pos) == "]") {
        pos <<- pos + 1L
      } else {
        repeat {
          vals <- c(vals, list(parse_value()))
          skip_ws()
          sep <- substr(text, pos, pos)
          pos <<- pos + 1L
          if (sep == "]") break
          if (sep != ",") stop("expected ',' or ']' at position ", pos)
        }
      }
      return(list(type = "array", vals = vals))
    }
    if (ch == "\"") return(list(type = "string", value = parse_string()))
    if (substr(text, pos, pos + 3L) == "true") {
      pos <<- pos + 4L
      return(list(type = "bool", value = TRUE))
    }
    if (substr(text, pos, pos + 4L) == "false") {
      pos <<- pos + 5L
      return(list(type = "bool", value = FALSE))
    }
    if (substr(text, pos, pos + 3L) == "null") {
      pos <<- pos + 4L
      return(list(type = "null"))
    }
    parse_number()
  }

  node <- parse_value()
  skip_ws()
  if (pos <= n) stop("trailing content in JSON document")
  node
}

# json.dumps(payload, sort_keys = True, separators = (",", ":"))
canonical_json <- function(node) {
  switch(node$type,
    object = {
      # method = "radix" sorts characters in the C locale, matching Python's
      # codepoint ordering regardless of the session locale.
      ord <- order(node$keys, method = "radix")
      body <- vapply(ord, function(i) {
        paste0(py_json_quote(node$keys[i]), ":", canonical_json(node$vals[[i]]))
      }, character(1))
      paste0("{", paste0(body, collapse = ","), "}")
    },
    array = paste0(
      "[",
      paste0(vapply(node$vals, canonical_json, character(1)), collapse = ","),
      "]"
    ),
    string = py_json_quote(node$value),
    int = py_str_int(node$value),
    float = py_repr_double(node$value),
    bool = if (node$value) "true" else "false",
    null = "null",
    stop("unknown node type: ", node$type)
  )
}

# Plain R value, dropping the literal/type bookkeeping.
json_to_r <- function(node) {
  switch(node$type,
    object = stats::setNames(lapply(node$vals, json_to_r), node$keys),
    array = lapply(node$vals, json_to_r),
    string = node$value,
    int = node$value,
    float = node$value,
    bool = node$value,
    null = NULL,
    stop("unknown node type: ", node$type)
  )
}

# ---------------------------------------------------------------------------
# Config: loading, validation, signature
# ---------------------------------------------------------------------------

config_signature <- function(node) {
  keep <- !startsWith(node$keys, "_") & !(node$keys %in% IGNORED_SIGNATURE_KEYS)
  payload <- list(type = "object", keys = node$keys[keep], vals = node$vals[keep])
  paste0(
    "sha256:",
    as.character(openssl::sha256(charToRaw(canonical_json(payload))))
  )
}

budgets_from_config <- function(cfg) {
  raw_budgets <- cfg$optimization$budgets
  if (!length(raw_budgets)) stop("at least one budget is required")
  lapply(raw_budgets, function(raw) {
    budget <- list(
      id = as.character(raw$id),
      initial_evals = as.numeric(raw$initial_evals),
      followup_evals = as.numeric(raw$followup_evals)
    )
    budget$total_evals <- budget$initial_evals + budget$followup_evals
    if (budget$initial_evals < 1 || budget$followup_evals < 0) {
      stop("invalid budget ", budget$id)
    }
    budget
  })
}

validate_config <- function(cfg) {
  design <- cfg$design
  optimization <- cfg$optimization
  methods <- unlist(cfg$methods)

  if (!length(methods) || anyDuplicated(methods)) {
    stop("methods must be non-empty and unique")
  }
  unknown <- sort(setdiff(methods, SUPPORTED_METHODS))
  if (length(unknown)) {
    stop("unsupported methods: ", paste(unknown, collapse = ", "))
  }

  for (name in names(EXPECTED_DESIGN)) {
    expected <- EXPECTED_DESIGN[[name]]
    observed <- design[[name]]
    matches <- if (is.integer(expected)) {
      isTRUE(observed == expected)
    } else {
      isTRUE(abs(observed - expected) <= 1e-12)
    }
    if (!matches) {
      stop(sprintf(
        "design.%s=%s is incompatible with the pointwise backend (expected %s)",
        name, format(observed), format(expected)
      ))
    }
  }

  if (!(design$alpha_level > 0 && design$alpha_level < 1)) {
    stop("design.alpha_level must lie in (0, 1)")
  }
  if (!(optimization$power_threshold > 0 && optimization$power_threshold < 1)) {
    stop("optimization.power_threshold must lie in (0, 1)")
  }
  if (optimization$num_trials < 1 || optimization$n_runs < 1) {
    stop("num_trials and n_runs must be positive")
  }
  if (optimization$penalty_weight < 0) stop("penalty_weight must be non-negative")

  bounds <- design$bounds
  for (name in c("m0", "N_init", "c")) {
    limits <- unlist(bounds[[name]])
    if (limits[1] >= limits[2]) stop("invalid bounds for ", name)
  }
  n_bounds <- as.integer(unlist(bounds$N_init))
  if (any(n_bounds %% 2 != 0)) stop("N_init bounds must be even")
  if (n_bounds[1] < 2 || n_bounds[2] > design$Tsize) {
    stop("N_init bounds must lie within the trial size")
  }

  budgets <- budgets_from_config(cfg)
  ids <- vapply(budgets, function(b) b$id, character(1))
  totals <- vapply(budgets, function(b) b$total_evals, numeric(1))
  if (anyDuplicated(ids)) stop("budget ids must be unique")
  if (anyDuplicated(totals)) stop("total evaluation budgets must be unique")
  invisible(TRUE)
}

production_tasks <- function(cfg) {
  budgets <- budgets_from_config(cfg)
  n_runs <- as.integer(cfg$optimization$n_runs)
  methods <- unlist(cfg$methods)
  tasks <- vector("list", length(methods) * length(budgets) * n_runs)
  index <- 0L
  for (method in methods) {
    for (budget in budgets) {
      for (run_id in seq_len(n_runs)) {
        index <- index + 1L
        tasks[[index]] <- list(
          task_index = index,
          method = method,
          budget = budget,
          run_id = run_id,
          run_key = sprintf("%s__%s__run_%03d", method, budget$id, run_id)
        )
      }
    }
  }
  tasks
}

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
# deterministic_seed(): SHA256 over "master|stream|part|part|...", first eight
# bytes big-endian, masked to `bits`, floored at 1.  Returned as a decimal
# string because 60-bit values exceed the exact range of a double.

deterministic_seed <- function(master, stream, parts, bits) {
  if (bits < 8 || bits > 63) stop("bits must lie in [8, 63]")
  payload <- paste(c(master, stream, parts), collapse = "|")
  digest <- as.integer(openssl::sha256(charToRaw(payload))[1:8])
  high <- digest[1] * 2^24 + digest[2] * 2^16 + digest[3] * 2^8 + digest[4]
  low <- digest[5] * 2^24 + digest[6] * 2^16 + digest[7] * 2^8 + digest[8]
  if (bits >= 32) {
    high <- high %% 2^(bits - 32)
  } else {
    high <- 0
    low <- low %% 2^bits
  }
  value <- as.integer64(high) * as.integer64(4294967296) + as.integer64(low)
  if (value < 1L) value <- as.integer64(1L)
  as.character(value)
}

algorithm_seed <- function(master, task) {
  deterministic_seed(
    master, "algorithm",
    c(task$method, task$budget$id, py_str_int(task$run_id)),
    bits = 31
  )
}

# Deliberately excludes the method: methods sharing a run/budget use common
# simulation streams at a given evaluation index.
simulation_seeds <- function(master, budget_id, run_id, n_evals) {
  vapply(seq_len(n_evals), function(eval_index) {
    deterministic_seed(
      master, "search_simulation",
      c(budget_id, py_str_int(run_id), py_str_int(eval_index)),
      bits = 60
    )
  }, character(1))
}

final_recheck_seed <- function(master, budget_id, run_id) {
  deterministic_seed(
    master, "final_recheck", c(budget_id, py_str_int(run_id)), bits = 60
  )
}

# Simulation seeds depend on (budget, run) only, so the four methods share them.
.seed_cache <- new.env(parent = emptyenv())
simulation_seed_cache <- function(master, budget_id, run_id, n_evals) {
  key <- paste(budget_id, run_id, n_evals, sep = "|")
  cached <- .seed_cache[[key]]
  if (!is.null(cached)) return(cached)
  seeds <- simulation_seeds(master, budget_id, run_id, n_evals)
  .seed_cache[[key]] <- seeds
  seeds
}

# ---------------------------------------------------------------------------
# Unit cube -> design parameters
# ---------------------------------------------------------------------------

unit_to_params <- function(u_m0, u_n, u_c, cfg) {
  if (!all(is.finite(c(u_m0, u_n, u_c)))) {
    stop("unit point must contain three finite values")
  }
  clip <- function(v) pmin(pmax(v, 0), 1)
  bounds <- cfg$design$bounds
  m0_limits <- unlist(bounds$m0)
  c_limits <- unlist(bounds$c)
  n_limits <- as.integer(unlist(bounds$N_init))

  n_values <- (n_limits[2] - n_limits[1]) %/% 2 + 1
  n_index <- pmin(n_values - 1, floor(clip(u_n) * n_values))

  list(
    m0 = m0_limits[1] + clip(u_m0) * (m0_limits[2] - m0_limits[1]),
    N_init = n_limits[1] + 2 * n_index,
    c = c_limits[1] + clip(u_c) * (c_limits[2] - c_limits[1])
  )
}

# ---------------------------------------------------------------------------
# Checkpoint reading
# ---------------------------------------------------------------------------

# math.isclose(rel_tol = tol, abs_tol = tol), vectorized; NA compares as FALSE
# (Python returns False for values it cannot coerce to float).
is_close <- function(left, right, tol = TOLERANCE) {
  result <- rep(FALSE, max(length(left), length(right)))
  left <- rep_len(left, length(result))
  right <- rep_len(right, length(result))
  usable <- !is.na(left) & !is.na(right)
  result[usable] <- abs(left[usable] - right[usable]) <=
    pmax(tol * pmax(abs(left[usable]), abs(right[usable])), tol)
  result
}

# Undo JSON string escaping for a quoted literal.
unquote_json_string <- function(literal) {
  json_parse_typed(literal)$value
}

# Literal text of every scalar at a given indentation depth.  The checkpoints
# are written with json.dump(indent = 2, sort_keys = True), so top-level scalars
# sit at two spaces and metadata scalars at four; evaluation fields sit deeper
# (six) and are never matched here.
scalar_literals <- function(lines, indent) {
  prefix <- strrep(" ", indent)
  pattern <- paste0("^", prefix, "\"[^\"]+\": ")
  hits <- lines[grepl(pattern, lines)]
  keys <- sub(paste0("^", prefix, "\"([^\"]+)\": .*$"), "\\1", hits)
  literals <- sub(",$", "", sub(pattern, "", hits))
  # Drop container openings ("metadata": {, "evaluations": [).
  keep <- !(literals %in% c("{", "["))
  stats::setNames(as.list(literals[keep]), keys[keep])
}

# Literal -> the text pandas would have written for that value.
literal_to_csv <- function(literal) {
  if (is.null(literal)) return("")
  if (literal == "true") return("True")
  if (literal == "false") return("False")
  if (literal == "null") return("")
  if (startsWith(literal, "\"")) return(unquote_json_string(literal))
  literal
}

literal_to_double <- function(literal) {
  if (is.null(literal) || literal %in% c("null", "true", "false")) {
    return(NA_real_)
  }
  suppressWarnings(as.numeric(literal))
}

literal_to_logical <- function(literal) {
  if (is.null(literal)) return(FALSE)
  identical(literal, "true")
}

read_checkpoint <- function(path) {
  if (!file.exists(path)) return(NULL)
  text <- readChar(path, file.size(path), useBytes = TRUE)
  lines <- strsplit(text, "\n", fixed = TRUE)[[1]]
  parsed <- jsonlite::fromJSON(text, simplifyDataFrame = TRUE)
  list(
    top = scalar_literals(lines, 2L),
    metadata = scalar_literals(lines, 4L),
    evaluations = parsed$evaluations,
    # Order of appearance == evaluation order, and the literal keeps all 60 bits.
    simulation_seeds = sub(
      "^\"simulation_seed\": ", "",
      regmatches(text, gregexpr("\"simulation_seed\": [0-9]+", text))[[1]]
    )
  )
}

# ---------------------------------------------------------------------------
# Checkpoint validation
# ---------------------------------------------------------------------------

validate_checkpoint <- function(cfg, task, checkpoint, path, expected_signature,
                                backend_digest, master) {
  top <- checkpoint$top
  fail <- function(...) stop(path, " ", ..., call. = FALSE)

  expected_fields <- list(
    schema_version = py_json_quote(cfg$schema_version),
    run_key = py_json_quote(task$run_key),
    task_index = py_str_int(task$task_index),
    method = py_json_quote(task$method),
    budget_id = py_json_quote(task$budget$id),
    initial_evals = py_str_int(task$budget$initial_evals),
    followup_evals = py_str_int(task$budget$followup_evals),
    total_evals = py_str_int(task$budget$total_evals),
    run_id = py_str_int(task$run_id),
    algorithm_seed = algorithm_seed(master, task),
    num_trials_per_distribution = py_str_int(cfg$optimization$num_trials)
  )
  for (name in names(expected_fields)) {
    if (!identical(top[[name]], expected_fields[[name]])) {
      fail(sprintf(
        "has %s=%s; expected %s", name,
        if (is.null(top[[name]])) "NULL" else top[[name]],
        expected_fields[[name]]
      ))
    }
  }
  if (!identical(top$status, "\"complete\"")) fail("is not complete")

  observed_signature <- checkpoint$metadata$config_signature
  observed_signature <- if (is.null(observed_signature)) "" else {
    unquote_json_string(observed_signature)
  }
  legacy <- as.character(unlist(cfg$resume_compatible_config_signatures))
  if (!identical(observed_signature, expected_signature) &&
      !(observed_signature %in% legacy)) {
    fail("was produced by a different configuration")
  }
  observed_backend <- checkpoint$metadata$backend_sha256
  observed_backend <- if (is.null(observed_backend)) "" else {
    unquote_json_string(observed_backend)
  }
  if (!identical(observed_backend, backend_digest)) {
    fail("was produced by a different Julia wrapper")
  }

  threshold <- cfg$optimization$power_threshold
  penalty_weight <- cfg$optimization$penalty_weight
  trial_size <- cfg$design$Tsize
  evaluations <- checkpoint$evaluations
  total_evals <- task$budget$total_evals
  if (is.null(evaluations) || nrow(evaluations) != total_evals) {
    fail(sprintf(
      "contains %d evaluations; expected %d",
      if (is.null(evaluations)) 0L else nrow(evaluations), total_evals
    ))
  }

  offsets <- seq_len(total_evals)
  expected_phase <- ifelse(
    offsets <= task$budget$initial_evals, "initial", "followup"
  )
  if (!identical(as.numeric(evaluations$eval_index), as.numeric(offsets)) ||
      !identical(as.character(evaluations$phase), expected_phase)) {
    fail("has an invalid evaluation sequence")
  }

  expected_seeds <- simulation_seed_cache(
    master, task$budget$id, task$run_id, total_evals
  )
  if (length(checkpoint$simulation_seeds) != total_evals) {
    fail("has an invalid simulation seed count")
  }
  bad <- which(checkpoint$simulation_seeds != expected_seeds)
  if (length(bad)) fail("has an invalid simulation seed at ", bad[1])

  expected_params <- unit_to_params(
    evaluations$u_m0, evaluations$u_n, evaluations$u_c, cfg
  )
  bad <- which(as.numeric(evaluations$N_init) != expected_params$N_init)
  if (length(bad)) fail("has an invalid N_init mapping at ", bad[1])
  bad <- which(!is_close(evaluations$m0, expected_params$m0))
  if (length(bad)) fail("has an invalid m0 mapping at ", bad[1])
  bad <- which(!is_close(evaluations$c, expected_params$c))
  if (length(bad)) fail("has an invalid c mapping at ", bad[1])

  crashed <- if (is.null(evaluations$crashed)) {
    rep(FALSE, total_evals)
  } else {
    !is.na(evaluations$crashed) & evaluations$crashed
  }
  live <- !crashed
  power <- as.numeric(evaluations$power)
  p_star <- as.numeric(evaluations$p_star)
  avg_ens <- as.numeric(evaluations$avg_ens)

  bad <- which(live & !(power >= 0 & power <= 1 & p_star >= 0 & p_star <= 1))
  if (length(bad)) fail("has an out-of-range estimate at ", bad[1])
  bad <- which(live & !is_close(p_star, avg_ens / trial_size))
  if (length(bad)) fail("has inconsistent p* at ", bad[1])
  feasible <- as.logical(evaluations$feasible)
  bad <- which(live & (feasible != (power >= threshold)))
  if (length(bad)) fail("has inconsistent feasibility at ", bad[1])
  penalty <- penalty_weight * pmax(0, threshold - power)
  loss <- -p_star + penalty
  bad <- which(live & (!is_close(evaluations$penalty, penalty) |
                         !is_close(evaluations$loss, loss)))
  if (length(bad)) fail("has inconsistent objective values at ", bad[1])
  bad <- which(live & !is_close(evaluations$target, -loss))
  if (length(bad)) fail("has inconsistent GP target at ", bad[1])

  if (literal_to_double(top$n_crashed_evals) != sum(crashed)) {
    fail("has an inconsistent crash count")
  }
  feasible_live <- live & feasible
  if (literal_to_logical(top$search_feasible_found) != any(feasible_live)) {
    fail("has an inconsistent search-feasibility flag")
  }
  if (!any(live)) fail("has no evaluable candidate")

  # Python's max() keeps the first maximal element; which.max and a stable
  # order() do the same.
  selected <- if (any(feasible_live)) {
    candidates <- which(feasible_live)
    candidates[which.max(p_star[candidates])]
  } else {
    candidates <- which(live)
    candidates[order(-power[candidates], -p_star[candidates])[1]]
  }
  if (literal_to_double(top$selected_eval_index) !=
        evaluations$eval_index[selected]) {
    fail("does not store the prescribed selected candidate")
  }

  if (!identical(top$final_recheck_seed,
                 final_recheck_seed(master, task$budget$id, task$run_id))) {
    fail("has an invalid final re-check seed")
  }
  final_power <- literal_to_double(top$final_power)
  final_p_star <- literal_to_double(top$final_p_star)
  final_avg_ens <- literal_to_double(top$final_avg_ens)
  if (!(final_power >= 0 && final_power <= 1 &&
          final_p_star >= 0 && final_p_star <= 1)) {
    fail("has an out-of-range final estimate")
  }
  if (!is_close(final_p_star, final_avg_ens / trial_size)) {
    fail("has inconsistent final p*")
  }
  if (literal_to_logical(top$final_feasible) != (final_power >= threshold)) {
    fail("has inconsistent final feasibility")
  }
  invisible(TRUE)
}

# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

# All scalars except the nested blocks, then the metadata fields.
flatten_checkpoint <- function(checkpoint) {
  row <- lapply(checkpoint$top, literal_to_csv)
  for (field in METADATA_FIELDS) {
    row[[paste0("metadata_", field)]] <-
      literal_to_csv(checkpoint$metadata[[field]])
  }
  row
}

read_and_validate <- function(cfg, config_node, checkpoint_dir, allow_incomplete) {
  master <- py_str_int(cfg$seeds$master)
  expected_signature <- config_signature(config_node)
  backend_path <- file.path(base_dir, BACKEND_RELPATH)
  # as.vector() strips openssl's "hash" class, which identical() would compare.
  backend_digest <- as.vector(as.character(openssl::sha256(
    readBin(backend_path, "raw", file.size(backend_path))
  )))

  tasks <- production_tasks(cfg)
  rows <- vector("list", length(tasks))
  missing <- character(0)
  seen <- character(0)
  kept <- 0L

  message("Validating ", length(tasks), " checkpoints ...")
  for (i in seq_along(tasks)) {
    task <- tasks[[i]]
    path <- file.path(
      checkpoint_dir, task$method, task$budget$id,
      sprintf("run_%03d.json", task$run_id)
    )
    checkpoint <- read_checkpoint(path)
    if (is.null(checkpoint)) {
      missing <- c(missing, task$run_key)
      next
    }
    validate_checkpoint(
      cfg, task, checkpoint, path, expected_signature, backend_digest, master
    )
    run_key <- unquote_json_string(checkpoint$top$run_key)
    if (run_key %in% seen) stop("duplicate run_key: ", run_key)
    seen <- c(seen, run_key)
    kept <- kept + 1L
    rows[[kept]] <- flatten_checkpoint(checkpoint)
    if (i %% 100 == 0) message("  ", i, " / ", length(tasks))
  }
  rows <- rows[seq_len(kept)]

  if (length(missing) && !allow_incomplete) {
    stop(sprintf(
      "missing %d checkpoint(s): %s",
      length(missing), paste(utils::head(missing, 10), collapse = ", ")
    ))
  }
  if (!kept) stop("no compatible checkpoints found")

  columns <- names(rows[[1]])
  for (row in rows) {
    if (!identical(names(row), columns)) {
      stop("checkpoints disagree about which fields they store")
    }
  }
  frame <- as.data.frame(
    do.call(rbind, lapply(rows, unlist)),
    stringsAsFactors = FALSE
  )
  names(frame) <- columns

  order_index <- order(
    as.numeric(frame$total_evals), frame$method, as.numeric(frame$run_id),
    method = "radix"
  )
  frame[order_index, , drop = FALSE]
}

summarize_runs <- function(frame) {
  as_number <- function(x) suppressWarnings(as.numeric(x))
  as_flag <- function(x) x == "True"

  keys <- unique(data.frame(
    method = frame$method,
    budget_id = frame$budget_id,
    total_evals = as.numeric(frame$total_evals),
    stringsAsFactors = FALSE
  ))
  keys <- keys[
    order(keys$total_evals, keys$method, method = "radix"), , drop = FALSE
  ]

  summaries <- lapply(seq_len(nrow(keys)), function(i) {
    group <- frame[
      frame$method == keys$method[i] & frame$budget_id == keys$budget_id[i], ,
      drop = FALSE
    ]
    p_star <- as_number(group$final_p_star)
    p_star <- p_star[!is.na(p_star)]
    power <- as_number(group$final_power)
    power <- power[!is.na(power)]
    runtime <- as_number(group$runtime_seconds)
    runtime <- runtime[!is.na(runtime)]
    search_feasible <- as_flag(group$search_feasible_found)
    final_feasible <- as_flag(group$final_feasible)
    label <- if (keys$method[i] %in% names(METHOD_LABELS)) {
      unname(METHOD_LABELS[[keys$method[i]]])
    } else {
      keys$method[i]
    }

    list(
      method = list(kind = "str", value = keys$method[i]),
      method_label = list(kind = "str", value = label),
      budget_id = list(kind = "str", value = keys$budget_id[i]),
      total_evals = list(kind = "int", value = keys$total_evals[i]),
      n_runs = list(kind = "int", value = nrow(group)),
      n_with_final_result = list(kind = "int", value = length(p_star)),
      n_search_feasible = list(kind = "int", value = sum(search_feasible)),
      n_final_feasible = list(kind = "int", value = sum(final_feasible)),
      search_feasible_rate = list(kind = "float", value = mean(search_feasible)),
      final_feasible_rate = list(kind = "float", value = mean(final_feasible)),
      mean_p_star = list(kind = "float", value = mean(p_star)),
      sd_p_star = list(kind = "float", value = sd(p_star)),
      median_p_star = list(kind = "float", value = median(p_star)),
      q25_p_star = list(
        kind = "float", value = unname(quantile(p_star, 0.25, type = 7))
      ),
      q75_p_star = list(
        kind = "float", value = unname(quantile(p_star, 0.75, type = 7))
      ),
      mean_power = list(kind = "float", value = mean(power)),
      sd_power = list(kind = "float", value = sd(power)),
      median_runtime_seconds = list(kind = "float", value = median(runtime)),
      mean_runtime_seconds = list(kind = "float", value = mean(runtime))
    )
  })

  columns <- names(summaries[[1]])
  formatted <- lapply(summaries, function(entry) {
    vapply(columns, function(name) {
      cell <- entry[[name]]
      switch(cell$kind,
        str = cell$value,
        int = py_str_int(cell$value),
        float = py_repr_double(cell$value)
      )
    }, character(1))
  })
  out <- as.data.frame(do.call(rbind, formatted), stringsAsFactors = FALSE)
  names(out) <- columns
  out
}

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

# csv.QUOTE_MINIMAL, as used by pandas.to_csv.
csv_field <- function(value) {
  needs_quotes <- grepl("[,\"\r\n]", value)
  ifelse(needs_quotes, paste0("\"", gsub("\"", "\"\"", value), "\""), value)
}

write_frame_atomic <- function(frame, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  header <- paste(csv_field(names(frame)), collapse = ",")
  body <- if (nrow(frame)) {
    do.call(paste, c(lapply(frame, csv_field), sep = ","))
  } else {
    character(0)
  }
  temporary <- file.path(
    dirname(path), sprintf(".%s.%d.tmp", basename(path), Sys.getpid())
  )
  writeLines(c(header, body), temporary, sep = "\n", useBytes = TRUE)
  if (!file.rename(temporary, path)) stop("could not replace ", path)
  invisible(path)
}

write_paper_artifacts <- function(summary, tables_dir) {
  dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
  totals <- as.numeric(summary$total_evals)
  primary_budget <- max(totals)
  primary <- summary[totals == primary_budget, , drop = FALSE]
  primary <- primary[
    order(match(primary$method, names(METHOD_LABELS))), , drop = FALSE
  ]

  n_runs <- as.numeric(primary$n_runs)
  n_final_feasible <- as.numeric(primary$n_final_feasible)
  mean_p_star <- as.numeric(primary$mean_p_star)
  sd_p_star <- as.numeric(primary$sd_p_star)
  median_runtime <- as.numeric(primary$median_runtime_seconds)

  lines <- c(
    "\\begin{tabular}{lrrrr}",
    "\\toprule",
    "Optimizer & Runs & Final feasible & Mean $p^*$ (SD) & Median time (s) \\\\",
    "\\midrule",
    sprintf(
      "%s & %d & %d/%d & %.4f (%.4f) & %.1f \\\\",
      primary$method_label, as.integer(n_runs), as.integer(n_final_feasible),
      as.integer(n_runs), mean_p_star, sd_p_star, median_runtime
    ),
    "\\bottomrule",
    "\\end{tabular}"
  )
  writeLines(
    lines, file.path(tables_dir, "optimizer_comparison_table.tex"),
    sep = "\n", useBytes = TRUE
  )

  tpe <- which(primary$method == "hyperopt_tpe")
  others <- setdiff(seq_len(nrow(primary)), tpe)
  highest_mean <- mean_p_star[tpe] >= max(mean_p_star[others])
  lowest_sd <- sd_p_star[tpe] <= min(sd_p_star[others])
  conclusion <- if (highest_mean && lowest_sd) {
    paste0(
      "At the primary matched budget, Hyperopt/TPE produced both the ",
      "largest mean patient benefit and the smallest between-run standard ",
      "deviation among the compared implementations."
    )
  } else {
    paste0(
      "At the primary matched budget, the results did not simultaneously ",
      "identify Hyperopt/TPE as having both the largest mean patient benefit ",
      "and the smallest between-run standard deviation."
    )
  }
  details <- paste(sprintf(
    "%s: mean p*=%.4f, SD=%.4f, final feasible=%d/%d",
    primary$method_label, mean_p_star, sd_p_star,
    as.integer(n_final_feasible), as.integer(n_runs)
  ), collapse = "; ")
  text <- paste0(
    "We compared four optimizer implementations using ",
    py_str_int(primary_budget),
    " objective evaluations and identical pointwise AP-test simulation settings. ",
    "The final re-evaluation was descriptive: candidates remained in the ",
    "patient-benefit comparison even when their re-estimated power was below ",
    "0.80. ", conclusion, " The observed summaries were ", details, ". ",
    "These findings compare the specified implementations in this simulation ",
    "problem and do not establish general optimizer superiority.\n"
  )
  cat(text, file = file.path(tables_dir, "optimizer_comparison_text.tex"))
  invisible(TRUE)
}

# ---------------------------------------------------------------------------
# Stage 1: validate and aggregate
# ---------------------------------------------------------------------------

if (!skip_aggregate) {
  config_node <- json_parse_typed(readChar(config_path, file.size(config_path)))
  cfg <- json_to_r(config_node)
  validate_config(cfg)

  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
  frame <- read_and_validate(cfg, config_node, checkpoint_dir, allow_incomplete)
  summary_frame <- summarize_runs(frame)
  write_frame_atomic(frame, output_path)
  write_frame_atomic(summary_frame, summary_path)
  write_paper_artifacts(summary_frame, tables_dir)
  message("Wrote ", nrow(frame), " run rows to ", output_path)
  message("Wrote ", nrow(summary_frame), " summary rows to ", summary_path)
  input_path <- output_path
}

# ---------------------------------------------------------------------------
# Stage 2: plots
# ---------------------------------------------------------------------------

if (!skip_plots) {

  dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

  df <- read_csv(input_path, show_col_types = FALSE) |>
    filter(total_evals == PLOT_BUDGET_EVALS) |>
    mutate(
      method_label = factor(
        unname(PLOT_LABELS[method]), levels = unname(PLOT_LABELS)
      )
    )
  if (!nrow(df)) {
    stop("no runs at PLOT_BUDGET_EVALS = ", PLOT_BUDGET_EVALS)
  }

  p_distribution <- ggplot(
    df, aes(x = method_label, y = final_p_star, fill = method_label)
  ) +
    geom_violin(trim = FALSE, alpha = 0.55, colour = "grey35") +
    geom_boxplot(width = 0.16, outlier.shape = NA, alpha = 0.8) +
    labs(
      x = NULL,
      y = expression("Final " * p^"*"),
      title = "Patient-benefit distribution",
      subtitle = sprintf(
        "%d objective evaluations, %d runs per optimizer",
        PLOT_BUDGET_EVALS, nrow(df) / nlevels(df$method_label)
      )
    ) +
    theme_bw(base_size = 15) +
    theme(
      panel.grid.minor = element_blank(),
      legend.position = "none",
      axis.text.x = element_text(angle = 25, hjust = 1)
    )

  ggsave(
    file.path(plot_dir, "patient_benefit_distribution.pdf"),
    p_distribution, width = 7, height = 6
  )
  ggsave(
    file.path(plot_dir, "patient_benefit_distribution.png"),
    p_distribution, width = 7, height = 6, dpi = 300
  )

  message("Plot written to: ", normalizePath(plot_dir))
}
