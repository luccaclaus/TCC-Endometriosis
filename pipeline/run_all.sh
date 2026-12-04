#!/usr/bin/env bash
# All experiment runs for the thesis, in order. Run from the repository root:
#
#   JOBS=16 pipeline/run_all.sh            # the real thing (lab machine, ~14-16 h)
#   SMOKE=1 JOBS=8 pipeline/run_all.sh     # every configuration on a toy budget, a few minutes
#
# Order: main -> LOSO -> LOBO -> without 2009 -> 71 controls -> summaries -> final panel -> SHAP.
# The main run comes first because everything else is read at its winner (05 --reference main).
# A run whose predictions already exist is skipped, so after a crash just start it again.
# Each run logs to pipeline/output/runs/<name>.log.
#
# Settings that are the same for every run live in COMMON; what each run changes is on its line.
# Controls: 34 no-pathology GSE51981 + 9 GSE6364, except the
# 71-controls sensitivity run.

set -euo pipefail
cd "$(dirname "$0")/.."                       # repository root
PY=pipeline/.venv/bin/python
JOBS=${JOBS:-16}

# one thread per worker: joblib already runs one outer fold per core, and BLAS threads on top
# would oversubscribe the CPU
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ "${SMOKE:-0}" == 1 ]]; then
    P=smoke_
    BUDGET=(--folds 3 --repeats 1 --bags 3 --kmax 5 --inner-folds 3 --max-genes 300)
else
    P=
    BUDGET=(--folds 5 --repeats 20 --bags 100 --kmax 50 --inner-folds 5)
fi
COMMON=(--genes maxmean --batch batch_era --combat foldwise --jobs "$JOBS" "${BUDGET[@]}")
NOPATH=(--controls no-pathology --gse6364-controls keep)

run() {                                       # run <name> <flags...>
    local name=$P$1; shift
    if [[ -f pipeline/output/runs/$name/predictions.csv.gz ]]; then
        echo "== $name: done already, skipped"; return
    fi
    echo "== $name: started $(date '+%F %T')"
    "$PY" pipeline/04_run_cv.py --name "$name" "${COMMON[@]}" "$@" \
        > "pipeline/output/runs/$name.log" 2>&1
    echo "== $name: finished $(date '+%F %T')"
}

mkdir -p pipeline/output/runs
run main     "${NOPATH[@]}" --cv stratified
run loso     "${NOPATH[@]}" --cv loso
run lobo     "${NOPATH[@]}" --cv lobo
run no2009   "${NOPATH[@]}" --cv stratified --drop-batch 2009
run ctrl71   --controls all --cv stratified

echo "== summaries"
"$PY" pipeline/05_summarize.py "${P}main" > "pipeline/output/runs/${P}main.summary.txt"
for r in loso lobo no2009 ctrl71; do
    "$PY" pipeline/05_summarize.py "$P$r" --reference "${P}main" > "pipeline/output/runs/$P$r.summary.txt"
done

echo "== final panel + external validation"
"$PY" pipeline/08_final_panel.py --run "${P}main" > "pipeline/output/runs/${P}main.final.txt" 2>&1

echo "== SHAP of the final model"
"$PY" pipeline/09_shap.py --run "${P}main" > "pipeline/output/runs/${P}main.shap.txt" 2>&1

echo "== all done $(date '+%F %T')"
tail -3 "pipeline/output/runs/${P}main.summary.txt"
