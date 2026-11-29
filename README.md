# Test-Model-Thing (TMT)

[November 2026 video](https://youtu.be/QdUGeTN_ouM) · [September 2026 video](https://youtu.be/9UERVVwpNew)

TMT is an early-stage MLX framework and CLI for experimenting with language models. It includes a proof-of-concept recurrent block inspired by recurrent trace units, a framework for adding blocks and losses, and tools for training, evaluation, and sequential sweeps. Models train on raw byte files by default. You can also train with imported byte-level BPE merges.

I started TMT as a miniature recurrent model because I wanted to try alternatives to the architectures people usually train. The longer-term goal is an open-source continual learning framework with decentralized training on consumer hardware. See [VISION.md](VISION.md) for that direction.

## Install

TMT supports Python 3.12 through 3.14 and requires a working MLX runtime. These steps are for Apple Silicon macOS. Start in the cloned repository with a supported Python selected.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
tmt --version
```

Use `tmt --help` or `python -m tmt --help` to list commands.

## Run a small experiment

Start with the [tiny workflow](examples/README.md). It creates a fresh workspace, adds synthetic training and held-out files, and runs a few updates. It also shows how to resume, evaluate, generate bytes, and run a two-candidate sweep.

For your own experiment, run `tmt init` in a fresh directory to create the config templates and data directories. Add one raw-byte document per file under `data/train/` and separate held-out files under `data/eval/`. See the [command manual](src/tmt/commands.md) or run `tmt help train` for options and output paths.

## Contribute

Ideas, feedback, and contributions are welcome, including work assisted by agents. Open an issue or discussion to share results or ask questions, or send a PR with a change. See [AGENTS.md](AGENTS.md) for the source map and contributor checks. TMT is [MIT licensed](LICENSE.md).

Install the test extra in the active environment and run the suite from the repository root.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```
