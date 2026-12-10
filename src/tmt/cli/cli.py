import tmt.cli.setup as setup
import rich_click as click

from pathlib import Path

# commands

@setup.command(click.command)()
@setup.arg_path(folder = True, writeable = True)('path', help = 'Workspace path (defaults to cwd)', required = False, default = '.')
def init(path: Path):
    '''Initialize a TMT workspace.
    
    If the workspace path does not exist, creates a folder at the path.
    
    Also creates all missing subfolders for datasets and runs. 
    '''

    import tmt.util.files as files
    import tmt.util.configs as configs

    workspace = path.resolve()
    workspace.mkdir(parents = True, exist_ok = True)

    with setup.CONSOLE.status('Setting up workspace...') as status:
        for file, value in {
            f'model.json': configs.group_config(configs.DEFAULT_CONFIG),
            f'grid.json': configs.DEFAULT_GRID
        }.items():
            with setup.pause_status(status):
                if setup.can_write(workspace / file):
                    files.write_json(workspace / file, value)

        with setup.pause_status(status):
            if setup.can_write(workspace / 'runs'):
                files.wipe(workspace / 'runs')
                (workspace / 'runs').mkdir(parents = True, exist_ok = True)

    with setup.CONSOLE.status('Fetching datasets...') as status:
        for folder in ('train', 'eval', 'dev', 'cola'):
            with setup.pause_status(status):
                if setup.can_write(workspace / 'data' / folder):
                    files.wipe(workspace / 'data' / folder)
                    (workspace / 'data' / folder).mkdir(parents = True, exist_ok = True)

    setup.CONSOLE.print(f'[green]Workspace initialized. Path: [bold]{path.resolve()}[/bold][/green]')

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
            case 'tiktoken': merges = tokenizers.BPEConverter.tiktoken(input.read_text(encoding = 'utf-8'))

    validation.require(merges, f'{str(input)} gave no merges, is the tokenizer file empty or invalid?')

    with setup.CONSOLE.status('Writing converted JSON to file') as status:
        tokenizers.BPE(merges)
        
        with setup.pause_status(status):
            if not setup.can_write(output): raise click.Abort()

        files.write_json(output, {'merges': merges})

    setup.CONSOLE.print(f'[green]Tokenizer converted. Path: [bold]{output.resolve()}[/bold][/green]')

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
    config: Path, seed: int, data: tuple[str, ...],
    intervals: tuple[int, ...], sample: tuple[str, int, int],
    length: int, steps: int,
    bpe: Path | None, run: str | None, name: str):
    '''Configure and train a new model.'''

    import tmt.util.validation as validation
    import tmt.util.files as files

    import tmt.model.tokenizers as tokenizers
    import tmt.runtime.checkpoint as checkpoint
    import tmt.runtime.runtime as runtime
    
    import glob

    if run is not None: validation.file_name(run)

    validation.require(glob.glob(data[0], recursive = True), f'no files matched glob {data[0]!r}')
    validation.positive(length, 'eval generation length')

    with setup.CONSOLE.status('Loading model config'):
        loaded_config = checkpoint.load_config(config)
        merges = None

        if bpe is not None:
            loaded_bpe: dict = files.read_json(bpe)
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
            checkpoint_path, data[0], data[1], loaded_config, merges,
            seed, steps, intervals, sample,
            False, length, True
        ).run()

    setup.CONSOLE.print(f'[green]Training for {steps} steps complete. Path: [bold]{checkpoint_path.resolve()}[/bold][/green]')

@setup.command(train.command)('resume')
@setup.arg_path(folder = False, exists = True, writeable = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_seed()
@setup.opt_data(train = True, eval = True, dev = False, cola = False)()
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps(help = 'Optimizer steps')
def train_resume(
    checkpoint: Path, seed: int, data: tuple[str, ...],
    intervals: tuple[int, ...], sample: tuple[str, int, int], length: int, steps: int
):
    '''Resume training a model.'''

    import tmt.util.validation as validation
    import tmt.runtime.runtime as runtime
    
    import glob

    validation.require(glob.glob(data[0], recursive = True), f'no files matched glob {data[0]!r}')
    validation.positive(length, 'eval generation length')

    with setup.CONSOLE.status('Training model'):
        runtime.TrainingRun(
            checkpoint, data[0], data[1], None, None,
            seed, steps, intervals, sample,
            True, length, False
        ).run()

    setup.CONSOLE.print(f'[green]Training for {steps} steps complete. Path: [bold]{checkpoint.resolve()}[/bold][/green]')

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

    registry: dict[str, tuple[Any, str]] = {}
    match module:
        case 'block': registry = BLOCKS
        case 'loss': registry = LOSSES

    for name, (_, desc) in registry.items():
        setup.CONSOLE.print(f'[bold cyan]{name}:[/bold cyan] {desc}')

@setup.command(click.group)()
def bench():
    '''Benchmark a model checkpoint.'''
    pass

@setup.command(bench.command)('eval')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Output JSON path')
@setup.opt_data(train = False, eval = True, dev = False, cola = False)()
@setup.opt_length()
@click.option('--window', type = int, multiple = True, help = 'Bit-per-byte windows (can be set multiple times)')
def bench_eval(checkpoint: Path, output: Path, data: str, length: int, window: tuple[int, ...]):
    '''Evaluate a checkpoint using bit-per-byte metrics.'''

    import tmt.util.validation as validation
    import tmt.util.files as files

    import tmt.runtime.benchmark as benchmark
    import tmt.runtime.checkpoint as checkpoint_tmt

    validation.positive(length, 'eval generation length')
    validation.file_parent(output)

    with setup.CONSOLE.status('Evaluating model'):
        files.write_json(output, benchmark.bpb_score(
            checkpoint_tmt.load(checkpoint)[0],
            list(checkpoint_tmt.ByteFiles.load(data, length)),
            window
        ))

    setup.CONSOLE.print(f'[green]Evaluation complete. Path: [bold]{output.resolve()}[/bold][/green]')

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
    validation.file_parent(output)

    with setup.CONSOLE.status('Benchmarking model'):
        files.write_json(output, benchmark.benchmark(
            checkpoint_tmt.load(checkpoint)[0],
            data, seed,
            epochs, split
        ))

    setup.CONSOLE.print(f'[green]Benchmarking complete. Path: [bold]{output.resolve()}[/bold][/green]')

@setup.command(click.command)()
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writeable = True)('output', help = 'Output text path')
@click.argument('prompt', help = 'Generation prompt')
@setup.arg_seed()
@click.option('--length', type = int, default = 512, help = 'Generation length')
@click.option('--temp', type = float, default = -1.0, help = 'Generation temperature (defaults to model checkpoint temp)')
def generate(checkpoint: Path, output: Path, prompt: str, seed: int, length: int, temp: float):
    '''Generate text output using a checkpoint.'''

    import tmt.util.validation as validation

    import tmt.runtime.runtime as runtime
    import tmt.runtime.checkpoint as checkpoint_tmt

    validation.seed(seed)
    validation.file_parent(output)

    with setup.CONSOLE.status('Generating output'):
        generated = runtime.generate(
            checkpoint_tmt.load(checkpoint)[0],
            prompt, length, seed, temp
        )

        with open(output, 'wb') as file: file.write(generated)

    setup.CONSOLE.print(f'[green]Generation complete. Path: [bold]{output.resolve()}[/bold][/green]')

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
    grid: Path, config: Path, output: Path, seed: int, data: tuple[str, ...],
    intervals: tuple[int, ...], sample: tuple[str, int, int],
    length: int, steps: int, name: str
):
    '''Sweep through, train, and compare models of various configurations.'''

    import tmt.util.validation as validation
    import tmt.runtime.runtime as runtime

    validation.positive(length, 'eval generation length')

    with setup.CONSOLE.status('Sweeping through grid'):
        runtime.sweep(
            data[0], data[1], data[2],
            grid, config, output,
            name, seed, steps,
            intervals, sample, length
        )

    setup.CONSOLE.print(f'[green]Sweep complete. Path: [bold]{output.resolve()}[/bold][/green]')

# registration

for cmd in (
    init, tokenizer, train, bench, generate, sweep
): setup.tmt.add_command(cmd)

@setup.wrap_interrupt
def main():
    # an uncaught KeyboardInterrupt makes Python exit by SIGINT, so shells and loops see the interrupt
    try: setup.tmt()
    except setup.Interrupted: raise KeyboardInterrupt from None