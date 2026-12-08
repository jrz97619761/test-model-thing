# TMT command manual

Use `tmt help` for the whole manual and `tmt help COMMAND` for one command. The same commands are available through `python -m tmt`.

## Data, configuration, and checkpoints

- Pass data as a quoted glob so TMT expands it. Each nonempty file is one raw-byte document. Model state resets at document boundaries. Train, held-out evaluation, and sweep development data use separate globs.
- Byte mode is the default. Token IDs 0 through 255 represent bytes. ID 256 marks stop and BPE merge IDs start at 257. A fresh train run can opt into BPE with `--bpe`. A resumed run reads its tokenizer from the checkpoint.
- Commands that require `--seed` accept integers from 0 through `2**64 - 1`. Put command options after the command name.
- A model JSON file has required `core.modules` (`block`, `loss`), `core.dimensions` (`dim`, `layers`, `spread`), `hparams.opt` (`lower`, `upper`, `rate`), and `hparams.temp`. Put extension settings in the optional `custom` object. TMT rejects any other top-level group. The bundled block is `tmt0`, and the bundled losses are `tmt0` and `ceonly`. Use `tmt init` to see the default values.
- Set `custom.tie` to `true` to tie the output head to the input embedding table, for any block. The logits become `x · Eᵀ + bias`, which removes one vocabulary-by-`dim` matrix. Tied checkpoints store `decoder.bias` in place of `decoder.decode.weight` and `decoder.decode.bias`, and they load only with a config that also sets `tie`. The default is `false`.
- TMT writes version-2 Safetensors checkpoints with the resolved model config, tokenizer merges, model parameters, block state and traces, and optimizer state. Loading checks the metadata and tensor names, shapes, and dtypes. The checkpoint supplies the model and tokenizer settings for evaluation, generation, inspection, and resume.

## init

```text
tmt init [--output PATH]
```

With no arguments, write `model.json`, `grid.json`, and `run.example.json` in the current directory. Create `data/train/`, `data/eval/`, `data/dev/`, and `runs/`. Add your data before training. The example run manifest shows the output schema.

Use `--output PATH` to write only the default model config at that path. TMT creates parent directories for the templates and opens each template exclusively. Run workspace initialization in an empty directory to avoid collisions.

## tokenizer-convert

```text
tmt tokenizer-convert {huggingface,tiktoken} INPUT OUTPUT
```

Convert a byte-level BPE merge source to a TMT JSON file with a nonempty `merges` list of token ID pairs. The destination must be new and its parent directory must exist.

- `huggingface` reads a JSON object with `model.type` set to `BPE` and `model.merges` containing pairs. The converter rejects top-level `normalizer`, `pre_tokenizer`, and `added_tokens` keys.
- `tiktoken` reads base64 token and integer rank pairs from a rank file. The file must include all 256 single bytes, and each additional token must resolve to one BPE merge.

Pass the converted file to `tmt train --bpe PATH` when starting a fresh run. `--bpe` reads only a JSON object with a `merges` list, so other keys are rejected.

## train

```text
tmt train [CHECKPOINT] --seed SEED [--run NAME] [--config PATH | --resume] [--bpe PATH] [TRAIN_OPTIONS]
```

A fresh run reads `model.json` by default. Use `--config PATH` to select another grouped model config. Pass a new checkpoint path explicitly or let TMT create `runs/<run>/<name>.safetensors`. The default run directory name is a UTC timestamp. Use `--run NAME` to choose one relative directory name and `--name NAME` to change the generated checkpoint basename from `model`. `--name` must be a plain file name with no path separators.

Resume requires an explicit checkpoint and uses its model, tokenizer, runtime arrays, and optimizer state. Each invocation starts a new pass over the seeded training file order and adds `--updates` optimizer steps. The first training document resets block state and traces. A checkpoint carries no data cursor or RNG position. Resume excludes `--run`, `--config`, and `--bpe`. An explicit checkpoint path also excludes `--run` for fresh training.

Train and sweep share these options.

| Option | Default | What it controls |
| --- | --- | --- |
| `--seed` | Required | Model initialization and seeded training file order. Resume uses the checkpoint weights. |
| `--data` | `data/train/**` | Training document glob. |
| `--eval-data` | `data/eval/**` | Required held-out document glob. Held-out scoring needs at least one next-token target within the byte budget after tokenization. Training and sweeps check this before any update. |
| `--updates` | `10000` | Positive number of target-token optimizer updates per run, including stop targets. |
| `--batch` | `1` | Positive number of documents trained side by side in each update. |
| `--max-bytes` | `8192` | Positive input-byte budget for held-out and sweep development evaluation. |
| `--log-interval` | `100` | Write loss at this many updates per interval. |
| `--save-interval` | `500` | Save a checkpoint at multiples of this update count. |
| `--eval-interval` | `1000` | Evaluate held-out BPB at multiples of this update count. A successful run also evaluates at completion if needed. |
| `--sample-interval` | `500` | Save samples at multiples of this update count. |
| `--sample-prompt` | `'The '` | Nonempty UTF-8 prompt for training samples. |
| `--sample-seed` | `11` | Seed for training samples. |
| `--sample-length` | `256` | Positive maximum number of generated bytes in each sample. Stop can end the sample early. |

With `--batch N` above 1, each update steps N document streams by one token and averages their objective, so an update covers up to N targets. A stream resets its block state and traces when it starts a document. Streams with no document left sit idle: their state resets every step and they do not count toward the loss. The per-stream state lives only in memory, so checkpoints keep the version-2 format. Each batched pass starts by resetting the single-stream block state, including after resuming a single-stream checkpoint, so every checkpoint it saves holds reset block state. Training samples and evaluation run on that reset single-stream state. A block or loss without batched support is rejected before the run writes any output. Block and output matmuls use float32. Batched tmt0 updates embedding-trace rows in float32. It stores them in float16 when `1 / (1 - sigmoid(decay))` is at most 64 for every channel, and in float32 otherwise. The default `spread` of 32 stays in float16, where a token repeated every step reads at most about 1.6% low. The check runs at the start of each batched pass, so decay that grows during a pass takes effect at the next pass. Gradients, parameters, and optimizer state use float32. Batched runs sum colliding gradient rows in GPU order, so repeated runs can differ in the last digits. Intervals and `--updates` still count updates, and `train_scored_bytes` in `loss.jsonl` counts the bytes that non-stop targets represent, so a BPE target can count more than one.

All intervals must be positive integers. A successful run saves a final checkpoint. Find the companion `manifest/<checkpoint-stem>/` next to the checkpoint. It contains `manifest.json`, `loss.jsonl`, `eval.jsonl`, and `samples.jsonl`. Generated sample files go under its `samples/` directory. Resume archives the prior manifest when present and appends to the JSONL logs.

Each `loss.jsonl` row contains `completed`, `opt_step`, `loss`, `loss_mean`, `loss_components`, `train_bpb`, `train_scored_bytes`, `interval`, `elapsed`, and `updates_per_sec`. `loss` is the last update's objective. `loss_mean` and `loss_components` are interval averages. To compute online `train_bpb`, TMT sums next-token cross-entropy over the interval and divides by `log(2) * train_scored_bytes`. Stop targets contribute to the training objective but are excluded from these two fields. `train_bpb` is `null` when the interval has no scored bytes or the loss has no next-token term. Use this metric for online byte and BPE comparisons. Compare held-out scores separately because they use frozen weights.

## sweep

```text
tmt sweep GRID OUTPUT_DIR --seed SEED [--config PATH] [--dev-data GLOB] [TRAIN_OPTIONS]
```

Supply a JSON object whose keys are model settings such as `dim`, `layers`, or `loss`. Each key maps to a nonempty array of candidate values. A `seed` axis overrides the required CLI seed for those candidates. TMT runs the Cartesian product sequentially in byte mode, starting each model from scratch. The default base config is `model.json`.

Use the shared train options and provide separate development data with `--dev-data` (default `data/dev/**`). Each candidate trains on `--data`. TMT reports held-out BPB on `--eval-data` during the run and scores the finished candidate on `--dev-data`. `OUTPUT_DIR` must be new or empty. It receives a `sweep.json` manifest, a `results.jsonl` row per completed candidate, and directories such as `model_0001/`. Each result row's `eval` field contains the development score. `--name` changes the candidate prefix and must be a plain name with no path separators. Each candidate trains on the files matched when the sweep starts, as listed in `sweep.json`, even if `OUTPUT_DIR` lies under the data glob.

## evaluate

```text
tmt evaluate CHECKPOINT OUTPUT [--data GLOB] [--max-bytes N] [--windows N ...]
```

Score frozen next-token predictions on `data/eval/**` by default. TMT reads a single prefix budget across sorted files (`--max-bytes`, default 8192). The selected bytes must yield at least one next-token target within a document after tokenization.

The JSON result records input bytes and full-context BPB with target and scored-byte counts. Optional positive `--windows` values are context lengths in input bytes. When windows are requested, the `common` result covers targets with room for the largest window. The window rows include BPB on those common targets and the difference against full-context BPB there. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

## benchmark

```text
tmt benchmark CHECKPOINT OUTPUT --seed SEED [--cola-data PATH] [--epochs N] [--split FRACTION]
```

Score the built-in byte documents and train a separate CoLA classifier on features from the frozen model. The default CoLA path is `data/cola/dev.tsv`. Supply a UTF-8 TSV with at least two valid rows, no header, four tab-separated columns, a binary label in column 2, and a nonempty sentence in column 4. The default split is 0.5 and uses a contiguous prefix to train the head. `--split` accepts values between 0 and 1 inclusive. `--epochs` is positive and defaults to 1.

The JSON result contains `bpb` for the fixed byte suite and `cola` for the per-epoch train and held-out classifier scores. CoLA's Matthews correlation coefficient is reported on a scale of −100 to 100. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

## generate

```text
tmt generate CHECKPOINT OUTPUT PROMPT --seed SEED --temperature TEMPERATURE [--steps N]
```

Provide a nonempty UTF-8 prompt and a finite, nonnegative temperature. Pass `--temperature` explicitly because the current default fails validation. The sampler computes an effective temperature with a floor of 0.1.

`--steps` defaults to 512 and accepts zero. It caps both decoding iterations and generated bytes. Stop can end generation early. The output contains raw bytes without the prompt. Use an existing parent directory for `OUTPUT`. An existing output file is replaced.

## inspect

```text
tmt inspect CHECKPOINT
```

Print JSON to standard output with `opt_step`, `param_count`, the grouped `config`, and `run`. When a companion manifest is present, `run` includes the recorded status, seed, and completed updates. Otherwise `run` is `null`.

## help

```text
tmt help [COMMAND]
tmt COMMAND --help
tmt --help
tmt --version
```

Use `tmt help` to print this manual, or add one command name to show its section. `tmt COMMAND --help` is another way to open the same section. `tmt --help` lists the top-level commands and `tmt --version` prints the installed package version. Arguments after a `--` terminator are positional, so a literal `--help` prompt is not a help request.
