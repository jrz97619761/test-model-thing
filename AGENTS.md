# AGENTS.md

TMT is an experimental MLX language model and CLI. Use [README.md](README.md) for setup, [the command manual](src/tmt/commands.md) for CLI behavior, and [examples/](examples/README.md) for a small end-to-end run.

## Source map

Paths in this table are relative to `src/tmt/`.

| Path | Responsibility |
| --- | --- |
| `model/blocks.py` | Block and loss registries, recurrent state and traces, and gradient hooks |
| `model/model.py` | Encoder, decoder, model steps, optimizer, and token sampling |
| `model/tokenizers.py` | Byte mode, BPE merge application, and tokenizer conversion |
| `runtime/checkpoint.py` | Model defaults, grouped config, checkpoint validation and atomic saves, and byte file selection |
| `runtime/runtime.py` | Training, generation, sampling, inspection, manifests, and sweeps |
| `runtime/benchmark.py` | Frozen BPB evaluation and CoLA classification |
| `cli/commands.py`, `cli/handlers.py`, `cli/cli.py` | Command arguments, handlers, dispatch, and help |
| `util/validation.py` | Shared input and array checks |
| `commands.md` | Packaged manual read by `tmt help` |

`test/model/` exercises model, block, and tokenizer behavior. `test/cli/` covers parsing, help, handlers, and command workflows. `test/runtime/` covers config, checkpoints, byte-file selection, training and reports, generation, benchmarks, and sweeps. `test/conftest.py` supplies shared fixtures.

## Working rules

- Check `git status --short`, preserve existing work, and keep changes within the task. Preserve the author's voice in the README and vision.
- Use the implementation and active tests to resolve documentation discrepancies. When changing flags, config fields, or output paths, update the manual, runnable examples, and affected regression tests in the same change.
- Keep command sections under the exact `## <command>` headings. The help loader matches those headings and reads the bundled lowercase `commands.md` resource.
- Use a fresh temporary workspace and small synthetic inputs for smoke checks. Record the seed, config, data selection, and byte budget when comparing experiment results.

## Contracts to preserve

- Treat input as raw bytes with one document per file. Keep stop at token ID 256 and reserve IDs 257 and above for BPE merges.
- Use the current grouped JSON schema for model configs and a flat axis map for sweep grids. Keep version-2 checkpoint validation strict about metadata, tensor names, shapes, and dtypes. Preserve the save's atomic replacement and the caller's Python and MLX RNG state across checkpoint loads. Treat a format change as an explicit project decision.
- Keep `train_step` free of sampling and sample RNG changes. Validate block gradients and trace updates before the optimizer call. A frozen step can advance recurrent state while keeping parameters, optimizer state, and traces fixed. Training samples and BPB evaluation restore the saved model state on success and failure.
- Report the training objective, online `train_bpb`, frozen evaluation BPB, and CoLA MCC as distinct metrics. Resume restores checkpoint state and starts a new seeded data pass.

## Tests and checks

Use a Python 3.12 through 3.14 environment with working MLX. Install pytest and the package with `python -m pip install -e '.[test]'`.

- Put plain test functions in `test/<package>/test_<module>.py`. Keep synthetic blocks near their tests. Parametrize a single operation where inputs vary, with short case IDs when they help explain failures.
- Use `model_init` for small seeded models and `model_snapshot` to compare parameters, optimizer state, and runtime fields. Keep shared fixture imports inside fixtures and group fixtures under short section comments in `conftest.py`.
- Use `monkeypatch` for registries and injected failures, `tmp_path` for files, and `pytest.raises(ValidationError, match = '...')` for validation. Use `forbid_call` when a test must prove a protected call stays behind validation.
- Use the CLI-local `run_cli` fixture for in-process checks of exit codes, output, and files. Use a subprocess for module entry-point and process signal checks.
- Run targeted tests, then `python -m pytest -q`. For docs or CLI changes, check affected help topics and run the published examples in a fresh workspace. For packaging changes, verify `tmt --version` and `tmt help` from an installed package outside the checkout.
