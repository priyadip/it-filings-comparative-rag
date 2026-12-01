#!/usr/bin/env bash
# End-to-end build. Usage: ./run.sh [all|ingest|chunk|index|metrics|eval|app]
set -euo pipefail
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mlnb

step="${1:-all}"
run_ingest()  { python -I src/ingest.py; }
run_chunk()   { python -I src/chunker.py; }
run_index()   { python -I src/index_build.py "${2:-bge-m3}"; }
run_metrics() { python -I src/metrics_extract.py; }
run_eval()    { python -I eval/run_eval.py; }
run_app()     { streamlit run src/app.py; }

case "$step" in
  ingest)  run_ingest ;;
  chunk)   run_chunk ;;
  index)   run_index "$@" ;;
  metrics) run_metrics ;;
  eval)    run_eval ;;
  app)     run_app ;;
  all)     run_ingest; run_chunk; run_index; run_metrics; run_eval
           echo "Build complete. Start the UI with: ./run.sh app" ;;
  *) echo "unknown step: $step"; exit 1 ;;
esac
