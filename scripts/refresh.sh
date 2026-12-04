#!/usr/bin/env bash
# Copy the training code out of the engine working tree into this repository.
#
# The engine repository is private and is where the code is edited; this copy only
# exists so that Actions can run it for free. Pass the path of the nnue directory
# in that tree.
set -euo pipefail

src="${1:-../Thorns-Training/nnue}"

if [[ ! -f "$src/train.py" ]]; then
  echo "no train.py in $src; pass the path of the nnue directory" >&2
  exit 1
fi

for f in train.py gen_data.py gen_parallel.py binarize.py lichess_to_bin.py match.py; do
  cp "$src/$f" "nnue/$f"
done
cp "$src/requirements.txt" requirements.txt

git status --short
