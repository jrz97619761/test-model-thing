# Test-Model-Thing (TMT)

[Architectural Video (Nov '26)](https://youtu.be/nh9-oOiwhsM)

[Decentralization Video (Nov '26)](https://youtu.be/QdUGeTN_ouM)

[Original Video (Sep '26)](https://youtu.be/9UERVVwpNew)

## Overview

TMT is a work-in-progress MLX-based framework and command-line tool for experimenting with alternative language model architectures and distributed/decentralized training. It is in very, very early stages, so expect lots of missing, but roadmapped features and unimplemented ideas. I have a lot of plans for this, so stay tuned!

**TMT will forever be permissively open source (including all training code and data), because I firmly believe in the importance of open source in a world where frontier AIs are either closed or only open weight (with no code attached). Open source for the win!**

TMT runs on macOS (any Apple Silicon) and Linux and WSL (any CUDA-supported GPU, or CPU). AMD support is not available currently, as MLX doesn't natively support it, but feel free to port it yourself. Installation instructions in a below section.

As per the MIT License, please feel free to fork the project, try new ideas, and submit PRs. If you're building your own projects with TMT as a base, just make sure to credit appropriately. Contributions, feedback, and constructive criticism are very much welcome!

**Currently included:**

* A small proof-of-concept RNN block, inspired by recurrent trace units (RTUs) in place of backpropagation through time (BPTT).

* A base framework for implementing various layers/blocks and loss functions in code, that can directly plug into the default encoder and decoder. (Documentation WIP.)

* Byte pair encoding support, although you will need to import a BPE file from either HF or tiktoken yourself.

* CoLA (Corpus of Linguistic Acceptability) and bit-per-byte benchmarks. CoLA is a manual download now but will hopefully be automatic fetch soon.

* A command-line tool for training and benchmarking language models using these alternative designs, alongside sweeping through various combinations of sizes and blocks for comparison and experimentation.

**Planned:**
* A catalog of various recurrent blocks, such as Mamba, GDN, xLSTM, etc, in addition to lots of experimentation with custom designs and memory mechanisms like Titans/TTT, H-Net, and NCM.

* A catalog of various benchmarks.

* On-device parallel/batched training.

* RL and decentralized training. To really scale up the TMT effort internet-based decentralized training is the only way other than data centers, and the latter costs $$$. My vision is for ~10^5 to 10^7 consumer GPUs connected through the internet, training large scale models built off recurrent architectures.

* More things are planned, both short and long term, so stay tuned :)

_While I personally don't use LLM agents (due to $$$ requirements), LLM contributions are 100% welcome. I appreciate any suggestions for improvement! Note that, I also write documentation, like this README, by hand. The AGENTS.md in the repo is solely for other contributors._

## Installation

_(On Windows, install WSL 2 first, and then install TMT from there. CUDA should pass through from Windows to WSL so you can use that if you are on Nvidia.)_

First clone the repo via git. Python 3.12 to 3.14 are supported.

Then, setup a ```venv```.
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install ```tmt``` as follows (you should see the version printed to console):

```bash
pip install .
tmt --version
```

On Linux / WSL, MLX needs exactly one backend, so run the below instead (`cpu`, or `cuda13` / `cuda12` if you would like to use CUDA):
```bash
pip install '.[cpu]' # or '.[cuda13]', or '.[cuda12]'
tmt --version
```
_There may be additional steps required to correctly link MLX to CUDA drivers, depending on your installation. You can look those steps up._

To additionally install the dependencies for running unit tests:
```bash
pip install -e '.[test]' # on Linux / WSL: '.[test, cpu]', '.[test, cuda13]', or '.[test, cuda12]'
```

You can also run the CLI with
```bash
python3 -m tmt
```

## Usage

Once TMT is installed, you can initialize a TMT workspace by running:
```bash
tmt init workspace
cd workspace
```

Add your training and evaluation files to `data/train/` and `data/eval/`. Sweeps also use `data/dev/`, and the benchmark expects a CoLA TSV at `data/cola/dev.tsv`.

Some example TMT commands below:
```bash
tmt train start model.json 325 --run run
tmt train resume runs/run/model.safetensors 325
tmt train inspect runs/run/model.safetensors
tmt train list block

tmt generate runs/run/model.safetensors sample.bin "The " 325 --temp 0.75

tmt bench eval runs/run/model.safetensors eval.json
tmt bench bench runs/run/model.safetensors benchmark.json 325

tmt sweep grid.json model.json sweeps/demo 325

tmt tokenizer convert tiktoken bpe.tiktoken bpe.json
```

To add your own block or loss, register it in `BLOCKS` or `LOSSES` in `src/tmt/model/blocks.py` with a short description. That description is what `tmt train list block` and `tmt train list loss` show.

## Contributing

There aren't really that many rules to contributing here! Just be nice, abide by the GitHub community guidelines, and don't go _too_ off topic. I try to be as welcoming as possible, in the spirit of open source.

I have opened GitHub discussions for this repo so go discuss ideas, share cool results, ask questions, etc there. You can also open an issue or PR if you want to contribute directly! As mentioned previously, AI contributions are welcome. Thank you :)

### Branches

The ```dev``` branch is the main development branch and all PRs should target it. The ```stable``` branch is only updated every so often when new features are fully completed and bug testing is done.

For now everyone should clone the ```dev``` branch for experimenting with new ideas and only clone ```stable``` if you're trying to train a large model for longer periods of time.

## Side note about me and my vision

The original project, a miniature proof-of-concept RNN implementation, was something I (a high school dev) worked on throughout July and August of 2026. Given I had barely dabbled in ML prior to that I spent what was effectively 1.5 months trying ideas, making prototypes, and failing. _(I have been very interested in programming for the past decade or so though, so I do kind of have a head start.)_ Throughout that time, and since, I learned a lot about machine learning, however, and I still have a lot to learn (everyone does lol). I'm excited to keep going though! TMT will continue to grow just as I continue to learn.

When I first started to work on TMT I had a core vision (and still do): I want to create a completely open source continual learning language model framework with training 100% through decentralized means, as a replacement for closed source or open weight (but not open source code) LLM training and inference stacks.

Frontier companies are scaling their LLMs rapidly without giving us a single bit of their code, while ignoring alternative architectures and spending all their financial capital on data centers (with not enough work on algorithmic improvements)! All while they fearmonger about the technology to induce more regulation and direct time towards "safety" instead of continual learning. At the same time, experimental ideas (like recurrent models) aren't being scaled up enough to prove that they work, because people just don't have access to the compute that the labs have.

I wanted to change that (and, by extension, the general trajectory of the AI industry), which is why TMT exists, to hopefully allow rapid experimentation and decentralized scaling as soon as the required features are implemented. This would be worked on not just by humans, but also by LLMs that can test new, open source ideas through TMT 24/7. I think the vision is within reach, but getting there will take time and contributions from all of you. Thanks for helping :)
