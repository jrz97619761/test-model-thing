# TMT command manual

Command manual is WIP.

## init

(WIP)

## tokenizer-convert

(WIP)

## train

(WIP)

Each `loss.jsonl` row has the fields `completed`, `opt_step`, `loss`, `loss_mean`, `loss_components`, `train_bpb`, `train_scored_bytes`, `interval`, `elapsed`, and `updates_per_sec`. `loss` is the last update's loss. `loss_mean` and `loss_components` are means over the interval. `train_bpb` is the online cross-entropy of the interval in bits per byte of the target tokens, and `train_scored_bytes` is the number of target bytes it covers. It excludes stop targets, and it is `null` when the interval has no scored bytes or the loss has no next-token term. Compare `train_bpb` across byte and BPE runs. Do not compare it with `eval.jsonl` scores, which use frozen weights.

## sweep

(WIP)

## evaluate

(WIP)

## benchmark

(WIP)

## generate

(WIP)

## inspect

(WIP)

## help

(WIP)
