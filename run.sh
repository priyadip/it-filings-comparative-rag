#!/usr/bin/env bash
# End-to-end build and checks.
#
#   ./run.sh all        ingest -> chunk -> index -> metrics -> all evals
#   ./run.sh app        start the Streamlit UI
#   ./run.sh guards     run every guardrail suite (fast, no LLM)
#
# Stages are grouped the way the code is:
#   offline/  everything before an LLM is involved
#   online/   the LLM call and its guardrails (provider-independent)
#   ui/       Streamlit
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mlnb

step="${1:-all}"
model="${2:-}"

# ---- offline ---------------------------------------------------------------
discover()  { python offline/discover.py; }
ingest()    { python offline/ingest.py; }
chunk()     { python offline/chunker.py; }
index()     { python offline/index_build.py ${model:+"$model"}; }
gold()      { python offline/eval/build_gold_pages.py; }
eval_retr() { python offline/eval/run_retrieval_eval.py; }

# ---- online ----------------------------------------------------------------
metrics()   { python online/metrics_extract.py; }
eval_ans()  { python online/eval/run_answer_eval.py; }
calibrate() { python online/eval/calibrate_threshold.py; }
providers() { python online/client.py; }

# ---- guardrails (cheap; no LLM) -------------------------------------------
# Run every suite even if an early one fails, then report and exit non-zero.
# `set -e` alone aborted at the first failure, hiding the state of the rest.
guards() {
  local failed=0 name
  for name in offline/eval/test_units.py \
              offline/eval/test_offline_guards.py \
              online/eval/test_guards.py \
              online/eval/test_aggregate.py \
              ui/eval/test_ui_data.py; do
    echo "── $name"
    if ! python "$name"; then
      failed=$((failed + 1))
      echo "   ^^ SUITE FAILED"
    fi
  done
  echo
  if [ "$failed" -gt 0 ]; then
    echo "$failed guardrail suite(s) FAILED"
    return 1
  fi
  echo "all guardrail suites passed"
}

# ---- ui --------------------------------------------------------------------
app()       { streamlit run ui/app.py; }

case "$step" in
  discover)   discover ;;
  ingest)     ingest ;;
  chunk)      chunk ;;
  index)      index ;;
  gold)       gold ;;
  metrics)    metrics ;;
  guards)     guards ;;
  eval-retrieval) eval_retr ;;
  eval-answers)   eval_ans ;;
  calibrate)  calibrate ;;
  providers)  providers ;;
  eval)       eval_retr; eval_ans ;;
  app)        app ;;
  all)
    discover; ingest; chunk; index; metrics
    guards
    eval_retr; eval_ans
    echo "Build complete. Start the UI with: ./run.sh app"
    ;;
  *)
    echo "unknown step: $step"
    echo "steps: all | discover | ingest | chunk | index [model] | gold | metrics | guards |"
    echo "       eval | eval-retrieval | eval-answers | calibrate | providers | app"
    exit 1 ;;
esac
