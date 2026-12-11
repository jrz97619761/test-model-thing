import tmt.cli.setup as setup
import rich_click as click

from pathlib import Path

# checks

def check_training(seed: int, intervals: tuple[int, ...], sample: tuple[str, int, int], length: int, steps: int) -> None:
    '''Check the training options under their CLI names, before any model or folder exists.'''

    import tmt.util.validation as validation

    validation.seed(seed)
    validation.positive(steps, '--steps')
    validation.positive(length, '--length')

    for part, value in zip(('LOG', 'SAVE', 'EVAL', 'SAMPLE'), intervals): validation.positive(value, f'--intervals {part}')

    prompt, sample_seed, sample_length = sample
    validation.require(prompt, '\'--sample PROMPT\' cannot be empty')
    validation.seed(sample_seed, '--sample SEED')
    validation.positive(sample_length, '--sample LENGTH')

def check_globs(**globs: str) -> None:
    '''Require each data glob to match a file. A recursive glob also matches its folders, which hold no data.'''

    import tmt.util.validation as validation

    import glob
    import os.path

    for role, pattern in globs.items():
        matched = [path for path in glob.iglob(pattern, recursive = True) if os.path.isfile(path)]

        validation.require(matched, f'no files matched {role} glob {pattern!r}')
        validation.require(
            any(os.path.getsize(path) for path in matched),
            f'{role} glob {pattern!r} matched only empty files'
        )

def check_output(output: Path, checkpoint: Path) -> None:
    '''Require an output path whose folder exists and that isn't the checkpoint, which writing would replace.'''

    import tmt.util.validation as validation

    validation.file_parent(output)
    validation.require(
        not (output.exists() and output.samefile(checkpoint)),
        f'output {str(output)!r} is the checkpoint'
    )

def print_done(message: str, path: Path) -> None:
    from rich.markup import escape

    # a path can hold text that reads as markup, like "[draft]"; soft wrap keeps it on one line in logs
    setup.CONSOLE.print(f'[green]{message} Path: [bold]{escape(str(path.resolve()))}[/bold][/green]', soft_wrap = True)

# commands

@setup.command(click.command)()
@setup.arg_path(folder = True, writeable = True)('path', help = 'Workspace path (defaults to cwd)', required = False, default = '.')
@click.option('--wipe', is_flag = True, help = 'Ask to delete the files in each existing runs and data folder')
def init(path: Path, wipe: bool):
    '''Initialize a TMT workspace.

    If the workspace path does not exist, creates a folder at the path.

    Also creates all missing subfolders for datasets and runs, and keeps existing ones as they are.
    With --wipe, asks before deleting the files in each existing runs and data folder.
    '''

    import tmt.util.files as files
    import tmt.util.configs as configs

    from rich.markup import escape

    workspace = path.resolve()
    workspace.mkdir(parents = True, exist_ok = True)

    def make_folder(folder: Path, status) -> None:
        # a symlinked folder points outside the workspace, so --wipe neither deletes through it nor removes the link
        if wipe and folder.is_symlink():
            setup.CONSOLE.print(f'[yellow]Not wiping {escape(str(folder))}: it is a symlink.[/yellow]', soft_wrap = True)

        elif wipe:
            with setup.pause_status(status):
                if setup.can_write(folder): files.wipe(folder)

        folder.mkdir(parents = True, exist_ok = True)

    with setup.CONSOLE.status('Setting up workspace...') as status:
        for file, value in {
            f'model.json': configs.group_config(configs.DEFAULT_CONFIG),
            f'grid.json': configs.DEFAULT_GRID
        }.items():
            with setup.pause_status(status):
                if setup.can_write(workspace / file):
                    files.write_json(workspace / file, value)

        make_folder(workspace / 'runs', status)

    with setup.CONSOLE.status('Fetching datasets...') as status:
        for folder in ('train', 'eval', 'dev', 'cola'): make_folder(workspace / 'data' / folder, status)

    print_done('Workspace initialized.', path)

@setup.command(click.group)()
def tokenizer():
    '''Import and convert tokenizer files.'''
    pass

@setup.command(tokenizer.command)('convert')
@setup.arg_tokenizer('format')
@setup.arg_path(folder = False, exists = True)('input', help = 'Raw tokenizer path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Converted output path')
def tokenizer_convert(format: str, input: Path, output: Path):
    '''Convert third-party tokenizer formats to the TMT format.
    
    The TMT format is a JSON with a nonempty merges list of token ID pairs. 
    '''

    import tmt.model.tokenizers as tokenizers

    import tmt.util.files as files
    import tmt.util.validation as validation

    with setup.CONSOLE.status('Converting tokenizer'):
        match format:
            case 'huggingface': merges = tokenizers.BPEConverter.huggingface(files.read_json(input))
            case 'tiktoken':
                with validation.trycatch(UnicodeDecodeError, f'tiktoken rank file {str(input)!r} is not UTF-8 text'):
                    ranks = input.read_text(encoding = 'utf-8')

                merges = tokenizers.BPEConverter.tiktoken(ranks)

    validation.require(merges, f'{str(input)} gave no merges, is the tokenizer file empty or invalid?')

    with setup.CONSOLE.status('Writing converted JSON to file') as status:
        tokenizers.BPE(merges)
        
        with setup.pause_status(status):
            if not setup.can_write(output): raise click.Abort()

        files.write_json(output, {'merges': merges})

    print_done('Tokenizer converted.', output)

@setup.command(click.group)()
def train():
    '''Train and inspect model checkpoints.'''
    pass

@setup.command(train.command)('start')
@setup.arg_path(folder = False, exists = True)('config', help = 'Model config path')
@setup.arg_seed()
@setup.opt_data(train = True, eval = True, dev = False, cola = False)()
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps(help = 'Optimizer steps')
@setup.arg_path(folder = False, exists = True, option = True)('--bpe', help = 'BPE tokenizer path')
@click.option('--run', type = str, help = 'Custom run folder name')
@click.option('--name', type = str, default = 'model', help = 'Model checkpoint name')
def train_start(
    config: Path, seed: int, data: str, eval_data: str,
    intervals: tuple[int, ...], sample: tuple[str, int, int],
    length: int, steps: int,
    bpe: Path | None, run: str | None, name: str):
    '''Configure and train a new model.'''

    import tmt.util.validation as validation
    import tmt.util.files as files

    import tmt.model.tokenizers as tokenizers
    import tmt.runtime.checkpoint as checkpoint
    import tmt.runtime.runtime as runtime

    if run is not None: validation.file_name(run)
    validation.file_name(name)

    check_training(seed, intervals, sample, length, steps)
    check_globs(train = data, eval = eval_data)

    with setup.CONSOLE.status('Loading model config'):
        loaded_config = checkpoint.load_config(config)
        merges = None

        if bpe is not None:
            loaded_bpe = files.read_json(bpe)
            validation.instance(loaded_bpe, dict, f'BPE tokenizer {str(bpe)!r}')
            validation.require(
                loaded_bpe.get('merges', []),
                f'{bpe.resolve()} gave no merges, is the tokenizer file empty or invalid?'
            )

            merges: list = loaded_bpe['merges']
            tokenizers.BPE(merges)

    file = run or files.stamp('file')
    checkpoint_path = Path('runs') / file / (name + '.safetensors')

    validation.require(
        not Path(checkpoint_path).exists(),
        f'checkpoint {checkpoint_path} exists; use \'train resume\', or remove it'
    )

    with setup.CONSOLE.status('Training model'):
        runtime.TrainingRun(
            checkpoint_path, data, eval_data, loaded_config, merges,
            seed, steps, intervals, sample,
            resume = False, max_bytes = length
        ).run()

    print_done(f'Training for {steps} steps complete.', checkpoint_path)

@setup.command(train.command)('resume')
@setup.arg_path(folder = False, exists = True, writeable = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_seed()
@setup.opt_data(train = True, eval = True, dev = False, cola = False)()
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps(help = 'Optimizer steps')
def train_resume(
    checkpoint: Path, seed: int, data: str, eval_data: str,
    intervals: tuple[int, ...], sample: tuple[str, int, int], length: int, steps: int
):
    '''Resume training a model.'''

    import tmt.runtime.runtime as runtime

    check_training(seed, intervals, sample, length, steps)
    check_globs(train = data, eval = eval_data)

    with setup.CONSOLE.status('Training model'):
        runtime.TrainingRun(
            checkpoint, data, eval_data, None, None,
            seed, steps, intervals, sample,
            resume = True, max_bytes = length
        ).run()

    print_done(f'Training for {steps} steps complete.', checkpoint)

@setup.command(train.command)('inspect')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
def train_inspect(checkpoint: Path):
    '''Inspect a checkpoint.'''

    import json
    import tmt.runtime.runtime as runtime

    summary = runtime.inspect(checkpoint)
    click.echo(json.dumps(summary))

@setup.command(train.command)('list')
@setup.arg_module('module')
def train_list(module: str):
    '''List all available modules of a specific type.'''
    
    from tmt.model.blocks import BLOCKS, LOSSES
    from typing import Any

    from rich.console import Console
    from rich.markup import escape

    registry: dict[str, tuple[Any, str]] = {}
    match module:
        case 'block': registry = BLOCKS
        case 'loss': registry = LOSSES

    # the listing is data, so it goes to stdout, one unwrapped line per module
    console = Console(soft_wrap = True)

    for name, (_, desc) in registry.items():
        console.print(f'[bold cyan]{escape(name)}:[/bold cyan] {escape(desc)}')

@setup.command(click.group)()
def bench():
    '''Benchmark a model checkpoint.'''
    pass

@setup.command(bench.command)('eval')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Output JSON path')
@setup.opt_data(train = False, eval = True, dev = False, cola = False)()
@setup.opt_length()
@click.option(
    '--window', type = int, multiple = True,
    help = 'Bit-per-byte context window, in input bytes before each target (can be set multiple times)'
)
def bench_eval(checkpoint: Path, output: Path, data: str, length: int, window: tuple[int, ...]):
    '''Evaluate a checkpoint using bit-per-byte metrics.'''

    import tmt.util.validation as validation
    import tmt.util.files as files

    import tmt.runtime.benchmark as benchmark
    import tmt.runtime.checkpoint as checkpoint_tmt

    validation.positive(length, '--length')
    for value in window: validation.positive(value, '--window')

    check_output(output, checkpoint)
    check_globs(eval = data)
    checkpoint_tmt.ByteFiles(data).validate(length, 'eval')

    with setup.CONSOLE.status('Evaluating model'):
        files.write_json(output, benchmark.bpb_score(
            checkpoint_tmt.load(checkpoint)[0],
            list(checkpoint_tmt.ByteFiles.load(data, length)),
            window
        ))

    print_done('Evaluation complete.', output)

@setup.command(bench.command)('bench')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Output JSON path')
@setup.arg_seed()
@setup.opt_data(train = False, eval = False, dev = False, cola = True)()
@click.option('--epochs', type = int, default = 1, help = 'CoLA classifier epochs')
@click.option('--split', type = float, default = 0.5, help = 'CoLA train fraction')
def bench_bench(checkpoint: Path, output: Path, seed: int, data: str, epochs: int, split: float):
    '''Benchmark a checkpoint using bit-per-byte metrics and CoLA (corpus of linguistic acceptability).'''

    import tmt.util.validation as validation
    import tmt.util.files as files

    import tmt.runtime.benchmark as benchmark
    import tmt.runtime.checkpoint as checkpoint_tmt

    validation.seed(seed)
    validation.positive(epochs, '--epochs')
    validation.require(0 <= split <= 1, '\'--split\' must be between 0 and 1')

    check_output(output, checkpoint)
    validation.require(Path(data).is_file(), f'CoLA file {data!r} does not exist')

    with setup.CONSOLE.status('Benchmarking model'):
        files.write_json(output, benchmark.benchmark(
            checkpoint_tmt.load(checkpoint)[0],
            data, seed,
            epochs, split
        ))

    print_done('Benchmarking complete.', output)

@setup.command(click.command)()
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Output text path')
@click.argument('prompt', help = 'Generation prompt')
@setup.arg_seed()
@click.option('--length', type = int, default = 512, help = 'Generation length')
@click.option(
    '--temp', type = float, default = -1.0,
    help = 'Generation temperature (any negative value uses the checkpoint\'s temp)'
)
def generate(checkpoint: Path, output: Path, prompt: str, seed: int, length: int, temp: float):
    '''Generate text output using a checkpoint.'''

    import tmt.util.validation as validation

    import tmt.runtime.runtime as runtime
    import tmt.runtime.checkpoint as checkpoint_tmt

    validation.seed(seed)
    validation.require(prompt, '\'PROMPT\' cannot be empty')
    with validation.trycatch(UnicodeEncodeError, '\'PROMPT\' is not valid UTF-8'): prompt.encode('utf-8')
    validation.require(length >= 0, '\'--length\' cannot be negative')
    validation.finite(temp, '--temp')

    check_output(output, checkpoint)

    with setup.CONSOLE.status('Generating output'):
        generated = runtime.generate(
            checkpoint_tmt.load(checkpoint)[0],
            prompt, length, seed, temp
        )

        with open(output, 'wb') as file: file.write(generated)

    print_done('Generation complete.', output)

@setup.command(click.command)()
@setup.arg_path(folder = False, exists = True)('grid', help = 'Grid JSON path')
@setup.arg_path(folder = False, exists = True)('config', help = 'Base model config JSON path')
@setup.arg_path(folder = True, writeable = True)('output', help = 'Output folder')
@setup.arg_seed()
@setup.opt_data(train = True, eval = True, dev = True, cola = False)()
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps(help = 'Optimizer steps')
@click.option('--name', type = str, default = 'model', help = 'Base model checkpoint name')
def sweep(
    grid: Path, config: Path, output: Path, seed: int,
    data: str, eval_data: str, dev_data: str,
    intervals: tuple[int, ...], sample: tuple[str, int, int],
    length: int, steps: int, name: str
):
    '''Sweep through, train, and compare models of various configurations.'''

    import tmt.runtime.runtime as runtime

    check_training(seed, intervals, sample, length, steps)
    check_globs(train = data, eval = eval_data, dev = dev_data)

    with setup.CONSOLE.status('Sweeping through grid'):
        runtime.sweep(
            data, eval_data, dev_data,
            grid, config, output,
            name, seed, steps,
            intervals, sample, length
        )

    print_done('Sweep complete.', output)

# registration

for cmd in (
    init, tokenizer, train, bench, generate, sweep
): setup.tmt.add_command(cmd)

@setup.wrap_interrupt
def main():
    # an uncaught KeyboardInterrupt makes Python exit by SIGINT, so shells and loops see the interrupt
    try: setup.tmt()
    except setup.Interrupted: raise KeyboardInterrupt from None