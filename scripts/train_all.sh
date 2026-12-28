#!/bin/sh
# Train every shipped image model in sequence (about 7.5 hours on an Apple M4).
set -e
mkdir -p runs
for job in "unet_label 20000" "dit_label 40000 --lr 1e-3 --warmup 2000 --time-sampling logit_normal" "unet_text 20000" "dit_text 40000 --lr 1e-3 --warmup 2000 --time-sampling logit_normal" "unet_sketch 20000" "unet_label_vp 20000"; do
    set -- $job
    name=$1 steps=$2
    shift 2
    uv run python -m scripts.train_image "$name" --steps "$steps" "$@" 2>&1 | tee "runs/$name.log"
done
