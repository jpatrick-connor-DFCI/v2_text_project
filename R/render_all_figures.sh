#!/usr/bin/env bash
# Render C-index panels and compiled Figures 1–5 (PNG/PDF).
# Usage: R/render_all_figures.sh [plot_figure_1.R ...]
# Honors V2_FIGURE_DATA_DIR and V2_FIGURES_OUT.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

# Override both legacy controls, including values inherited from the caller.
export MANUSCRIPT_METRIC=cindex
export MANUSCRIPT_METRICS=cindex
echo "C-index-only renderer: $(pwd)/R/render_all_figures.sh"

if [ "$#" -gt 0 ]; then
  scripts=()
  for a in "$@"; do scripts+=("R/$(basename "$a")"); done
else
  scripts=(R/plot_figure_*.R)
fi

fail=0
failed_runs=()
jobs=${FIGURE_RENDER_JOBS:-1}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid FIGURE_RENDER_JOBS" >&2; exit 2; }
unset V2_RENDER_CLEANED
pids=()
names=()
wait_batch() {
  local i
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      fail=1
      failed_runs+=("${names[$i]} [cindex]")
    fi
  done
  pids=()
  names=()
}
for sc in "${scripts[@]}"; do
  [ -f "$sc" ] || { echo "!! no such script: $sc" >&2; fail=1; failed_runs+=("$sc (missing)"); continue; }
  echo "=== $(basename "$sc") [cindex] ==="
  # Let the first successful render clean retired outputs synchronously.
  if [[ -z "${V2_RENDER_CLEANED:-}" ]]; then
    if Rscript "$sc"; then
      export V2_RENDER_CLEANED=1
    else
      fail=1
      failed_runs+=("$(basename "$sc") [cindex]")
    fi
    continue
  fi
  Rscript "$sc" &
  pids+=("$!")
  names+=("$(basename "$sc")")
  if (( ${#pids[@]} >= jobs )); then wait_batch; fi
done
if (( ${#pids[@]} )); then wait_batch; fi

echo
if [ "$fail" -ne 0 ]; then
  echo "FAILED:"
  for r in "${failed_runs[@]}"; do echo "  - $r"; done
  exit 1
fi
echo "All figures rendered using C-index."
