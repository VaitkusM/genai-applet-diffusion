#!/bin/sh
# Train every shipped image model in sequence (about 5 hours on an Apple M4).
set -e
mkdir -p runs
for job in "unet_label 20000" "dit_label 40000" "unet_text 20000" "dit_text 40000" "unet_sketch 20000" "unet_label_vp 20000"; do
    set -- $job
    uv run python scripts/train_image.py "$1" --steps "$2" 2>&1 | tee "runs/$1.log"
done
