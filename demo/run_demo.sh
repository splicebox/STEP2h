#!/usr/bin/env bash
# Run the three human models on the demo windows and compare the result
# with the sample output stored next to this script.
#
# Usage: bash demo/run_demo.sh [device] [output_dir]
#   device      torch device, default cpu (for example cuda:0)
#   output_dir  keep the new predictions here; must not already exist.
#               Without it a temporary directory is created inside demo/
#               and removed when the script ends.
set -euo pipefail

device=${1:-cpu}
demo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}

if ! command -v step2h-predict >/dev/null; then
  echo "step2h-predict not found; install the package first: python -m pip install -e ." >&2
  exit 1
fi

if [ $# -ge 2 ]; then
  output=$2
  if [ -e "$output" ]; then
    echo "$output already exists" >&2
    exit 1
  fi
else
  if ! output=$(mktemp -d "$demo/.run_demo.XXXXXX"); then
    echo "cannot write to $demo; pass an output directory as the second argument" >&2
    exit 1
  fi
  trap 'rm -rf "$output"' EXIT
  trap 'exit 1' HUP INT TERM  # so that the EXIT trap also runs when interrupted
fi

for model in human_general human_Alu human_L1; do
  step2h-predict --model "$model" --fasta "$demo/hg38_windows.fa" \
    --output "$output/$model" --device "$device"
done

# The comparison is passed with -c rather than as a here-document because
# older bash versions need a writable temporary directory for those.
"$python" -c '
import sys
import numpy as np

demo, output = sys.argv[1:]
failed = False
for model in ("human_general", "human_Alu", "human_L1"):
    ref = np.load(f"{demo}/sample_output_{model}/batch_00000.npz")
    new = np.load(f"{output}/{model}/batch_00000.npz")
    names = "match" if ref["names"].tolist() == new["names"].tolist() else "differ"
    diff = max(float(np.abs(ref[key] - new[key]).max()) for key in ("exon", "splice_site"))
    ok = names == "match" and diff <= 1e-4
    failed |= not ok
    status = "PASS" if ok else "FAIL"
    print(f"{status}  {model}: record names {names}, max abs difference {diff:.1e}")
if failed:
    sys.exit("Demo output differs from the sample output.")
print("Demo output matches the sample output.")
' "$demo" "$output"
