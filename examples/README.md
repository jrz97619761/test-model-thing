# Run TMT on tiny inputs

Start in the repository root with TMT installed and the virtual environment active. These commands use synthetic files and put all outputs in a fresh temporary workspace. The runs check the workflow. Their scores and samples tell you little about model quality.

## Train, resume, and evaluate

```sh
examples_dir="$PWD/examples"
workdir="$(mktemp -d)"
cd "$workdir"

tmt init
printf 'ABABCDEF\n' > data/train/example.txt
printf 'ABCDEF\n' > data/eval/example.txt
printf 'BCDEFG\n' > data/dev/example.txt

tmt train --seed 325 --run tiny --config "$examples_dir/tiny-model.json" --updates 3
checkpoint=runs/tiny/model.safetensors
tmt inspect "$checkpoint"
tmt train "$checkpoint" --resume --seed 325 --updates 2
tmt inspect "$checkpoint"

tmt evaluate "$checkpoint" eval.json --windows 1 2
tmt generate "$checkpoint" sample.bin 'The ' --seed 325 --steps 8 --temperature 0.75
```

The second inspection reports optimizer step 5. The run's manifest and JSONL logs are in `runs/tiny/manifest/model/`. `eval.json` holds the frozen scores. `sample.bin` holds up to eight bytes, and may be empty if the model samples stop first.

## Sweep two model widths

Run this from the same workspace.

```sh
tmt sweep "$examples_dir/tiny-grid.json" sweeps/tiny \
    --config "$examples_dir/tiny-model.json" --seed 325 --updates 2
```

`sweeps/tiny/sweep.json` records the sweep, and `sweeps/tiny/results.jsonl` contains one development score for each width. Use a new output directory for another sweep.

## Try a BPE merge

This tokenizer source contains a single merge for `A B`.

```sh
printf '%s\n' '{"model":{"type":"BPE","merges":["A B"]}}' > tokenizer-source.json
tmt tokenizer-convert huggingface tokenizer-source.json tokenizer.json
tmt train --seed 325 --run tiny-bpe --config "$examples_dir/tiny-model.json" \
    --updates 3 --bpe tokenizer.json
```

The new checkpoint at `runs/tiny-bpe/model.safetensors` carries the merge rules.

## Run the benchmark

These two synthetic CoLA-format rows exercise the input and output paths. Use a real CoLA TSV for an experiment.

```sh
mkdir -p data/cola
printf 'toy\t1\t\tWe run.\ntoy\t0\t\tRuns we.\n' > data/cola/dev.tsv
tmt benchmark "$checkpoint" benchmark.json --seed 325
```

`benchmark.json` contains `bpb` for the fixed byte suite and `cola` for the classifier run. See the [command manual](../src/tmt/commands.md) for the flags and output details.
