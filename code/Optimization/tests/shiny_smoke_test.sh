#!/bin/bash
# Smoke test of the Shiny app on the delivered data.
#
# 1. Starts the app headless (its top level loads the simulation-study CSVs) and
#    checks that it serves its page without an error in the log.
# 2. Sources app.R into an environment and checks its readers against the
#    delivered CSVs (90 certified cells, the columns the plots use), and
#    starts the server function reactively (shiny::testServer, one flush).
#    Individual outputs need the full UI input state and are not rendered here
#    (that would need shinytest2, which is not installed).
# 3. Runs the four on-demand Julia renderers for one cell with few trials,
#    serially, plus one with 2 Distributed workers, into results/generated/smoke/
#    and not into the app's figure cache, so the app never serves these outputs.
#
# Run from anywhere:  bash code/Optimization/tests/shiny_smoke_test.sh
set -uo pipefail

PORT=7861
NUM_TRIALS=500          # trials per renderer call (smoke only)
CELL_K=0.1              # certified cell for render_certcell / render_certgrid
CELL_ESS2=2
SEED=1                  # must differ from the cell's certificate_seed
STUDY_TP=1.0            # simulation-study scenario for render_apstat / render_scengrid
STUDY_M=1.125
STUDY_ESS2=2
STUDY_NINIT=4

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
APP=$REPO/code/shiny_app
OUT=$APP/results/generated/smoke
mkdir -p "$OUT"
fail=0
check() { if [[ $1 -eq 0 ]]; then echo "PASS $2"; else echo "FAIL $2"; fail=1; fi; }

echo "Commit: $(git -C "$REPO" rev-parse HEAD)"

# 1. App start and page
(cd "$APP" && timeout 120 Rscript -e "shiny::runApp('ur_design_proposal', port = $PORT, launch.browser = FALSE)" \
  > "$OUT/app.log" 2>&1) &
app_pid=$!
code=000
for _ in $(seq 1 60); do
  code=$(curl -s -o "$OUT/page.html" -w '%{http_code}' "http://127.0.0.1:$PORT/" || true)
  [[ "$code" == "200" ]] && break
  sleep 1
done
kill "$app_pid" 2>/dev/null; pkill -f "runApp\('ur_design_proposal', port = $PORT" 2>/dev/null; wait "$app_pid" 2>/dev/null
[[ "$code" == "200" ]]; check $? "app serves its page (HTTP $code)"
grep -q "Optimized Scenarios" "$OUT/page.html"; check $? "page contains the 'Optimized Scenarios' tab"
! grep -qi "^Error\|Warning: Error" "$OUT/app.log"; check $? "no error in the app log ($OUT/app.log)"

# 2. Readers against the delivered CSVs
(cd "$APP" && Rscript -e '
  suppressPackageStartupMessages({ env <- new.env(); sys.source("ur_design_proposal/app.R", envir = env) })
  cells <- env$cells_of(env$CERT_CSV)
  cat("cert CSV:", env$CERT_CSV, "\n")
  stopifnot(nrow(cells) == 90)
  cert <- read.csv(env$CERT_CSV)
  stopifnot(all(c("crit_cert", "crit_discrete_diagnostic", "certificate_seed", "final_p_star") %in% names(cert)))
  stopifnot(nrow(env$df_main_raw) == 544, nrow(env$df_burn_raw) == 2380)
  cat("readers ok: 90 cells, main", nrow(env$df_main_raw), "rows, burn-in", nrow(env$df_burn_raw), "rows\n")
' > "$OUT/readers.log" 2>&1)
check $? "app readers on delivered ($OUT/readers.log)"
(cd "$APP" && Rscript -e '
  suppressPackageStartupMessages(library(shiny))
  shiny::testServer(shinyAppDir("ur_design_proposal"), session$flushReact())
  cat("server function started and flushed\n")
' > "$OUT/server.log" 2>&1)
check $? "server function starts reactively ($OUT/server.log)"

# 3. Julia renderers, serial, few trials
export JULIA_NUM_WORKERS=0 GKSwstype=100 LD_LIBRARY_PATH=
cd "$APP"
julia --startup-file=no experiments/render_apstat.jl $STUDY_TP $STUDY_M $STUDY_ESS2 $STUDY_NINIT $NUM_TRIALS $SEED "$OUT/apstat.csv" > "$OUT/apstat.log" 2>&1 \
  && [[ -s "$OUT/apstat.csv" ]]; check $? "render_apstat.jl"
julia --startup-file=no experiments/render_scengrid.jl $STUDY_TP $STUDY_M $STUDY_ESS2 $STUDY_NINIT "$OUT/scengrid.csv" $SEED 0.4 0.2 $NUM_TRIALS $NUM_TRIALS > "$OUT/scengrid.log" 2>&1 \
  && [[ -s "$OUT/scengrid.csv" ]]; check $? "render_scengrid.jl"
julia --startup-file=no experiments/render_certgrid.jl $CELL_K $CELL_ESS2 "$OUT/certgrid.csv" $SEED 0.4 0.2 $NUM_TRIALS cert > "$OUT/certgrid.log" 2>&1 \
  && [[ -s "$OUT/certgrid.csv" ]]; check $? "render_certgrid.jl"
julia --startup-file=no experiments/render_certcell.jl h0ha $CELL_K $CELL_ESS2 "$OUT/certcell.png" $SEED $NUM_TRIALS cert > "$OUT/certcell.log" 2>&1 \
  && [[ -s "$OUT/certcell.png" ]]; check $? "render_certcell.jl"
JULIA_NUM_WORKERS=2 julia --startup-file=no experiments/render_certgrid.jl $CELL_K $CELL_ESS2 "$OUT/certgrid_workers.csv" $SEED 0.4 0.2 $NUM_TRIALS cert > "$OUT/certgrid_workers.log" 2>&1 \
  && [[ -s "$OUT/certgrid_workers.csv" ]] && cmp -s "$OUT/certgrid.csv" "$OUT/certgrid_workers.csv"
check $? "render_certgrid.jl with 2 Distributed workers, identical to the serial result"

[[ $fail -eq 0 ]] && echo "ALL PASS" || echo "SOME CHECKS FAILED"
exit $fail
