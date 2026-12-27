# AGENTS.md

TMT is an experimental MLX language model and CLI. Use [README.md](README.md) for setup and the CLI's `--help` output for CLI behavior; the help strings live in `src/tmt/cli/`. Read `src/tmt/` and `test/` to find the code and tests you need; the layout changes often, so this file does not map it.

## Working rules

- Check `git status --short`, preserve existing work, and keep changes within the task. Preserve the author's voice in the README and vision.
- Use the implementation and active tests to resolve documentation discrepancies. When changing flags, config fields, or output paths, update the help strings and affected regression tests in the same change.
- Register a new block or loss in `BLOCKS` or `LOSSES` in `src/tmt/model/blocks.py` as `Entry(cls, desc)`. `tmt train list` prints the description, and the README tells humans the same.
- Use a fresh temporary workspace and small synthetic inputs for smoke checks. Record the seed, config, data selection, and byte budget when comparing experiment results.

## Contracts to preserve

- Treat input as raw bytes with one document per file. Keep stop at token ID 256 and reserve IDs 257 and above for BPE merges.
- Use the current grouped JSON schema for model configs and a flat axis map for sweep grids. Keep version-2 checkpoint validation strict about metadata, tensor names, shapes, and dtypes. Preserve the save's atomic replacement and the caller's Python and MLX RNG state across checkpoint loads. Treat a format change as an explicit project decision.
- Keep `train_step` free of sampling and sample RNG changes. Validate block gradients and trace updates before the optimizer call. A frozen step can advance recurrent state while keeping parameters, optimizer state, and traces fixed. Training samples and BPB evaluation restore the saved model state on success and failure.
- Report the training objective, online `train_bpb`, frozen evaluation BPB, and CoLA MCC as distinct metrics. Resume restores checkpoint state and starts a new seeded data pass.

## Tests and checks

Use a Python 3.12 through 3.14 environment with working MLX. Install pytest and the package with `python -m pip install -e '.[test]'` on macOS. On Linux, MLX needs exactly one backend extra: use `'.[test,cpu]'`, `'.[test,cuda12]'`, or `'.[test,cuda13]'`.

- Put plain test functions in `test/<package>/test_<module>.py`. Keep synthetic blocks near their tests. Parametrize a single operation where inputs vary, with short case IDs when they help explain failures.
- Use `model_create` for small seeded models and `model_snapshot` to compare parameters, optimizer state, and runtime fields. Keep shared fixture imports inside fixtures and group fixtures under short section comments in `conftest.py`.
- Use `monkeypatch` for registries and injected failures, `tmp_path` for files, and `pytest.raises(ValidationError, match = '...')` for validation. Use `forbid_call` when a test must prove a protected call stays behind validation.
- Use the CLI-local `run_cli` fixture for in-process checks of exit codes, output, and files. Use a subprocess for module entry-point and process signal checks.
- Run targeted tests, then `python -m pytest -q`. For docs or CLI changes, check the affected `--help` output and run the affected commands in a fresh `tmt init` workspace. For packaging changes, verify `tmt --version` and `tmt --help` from an installed package outside the checkout.
