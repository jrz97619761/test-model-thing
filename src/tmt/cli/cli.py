import tmt.cli.setup as setup
import rich_click as click

import tmt.util.validation as validation
import tmt.util.files as files
import tmt.util.configs as configs

import tmt.model.tokenizers as tokenizers

from pathlib import Path
from rich.status import Status

# commands

@click.command()
@setup.arg_path(folder = True, writable = True)('path', help = 'Workspace path (defaults to cwd)', required = False, default = '.')
@click.option('--wipe', is_flag = True, help = 'Ask to delete the files in each existing runs and data folder')
def init(path: Path, wipe: bool):
    '''Initialize a TMT workspace.

    If the workspace path does not exist, creates a folder at the path.

    Also creates all missing subfolders for datasets and runs, and keeps existing ones as they are.
    With --wipe, asks before deleting the files in each existing runs and data folder.
    '''

    workspace = path.resolve()
    workspace.mkdir(parents = True, exist_ok = True)

    def make_folder(folder: Path, status: Status) -> None:
        if wipe: setup.wipe(folder, status)
        folder.mkdir(parents = True, exist_ok = True)

    with setup.CONSOLE.status('Setting up workspace...') as status:
        for file, value in (('model.json', configs.group_config(configs.DEFAULT_CONFIG)), ('grid.json', configs.DEFAULT_GRID)):
            if setup.can_write(workspace / file, status): files.write_json(workspace / file, value)

        make_folder(workspace / 'runs', status)

    with setup.CONSOLE.status('Fetching datasets...') as status:
        for folder in ('train', 'eval', 'dev', 'cola'): make_folder(workspace / 'data' / folder, status)

    setup.print_done('Workspace initialized.', path)

@click.group()
def tokenizer():
    '''Import and convert tokenizer files.'''
    pass

@tokenizer.command('convert')
@setup.arg_tokenizer('format')
@setup.arg_path(folder = False, exists = True)('input', help = 'Raw tokenizer path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Converted output path')
def tokenizer_convert(format: str, input: Path, output: Path):
    '''Convert third-party tokenizer formats to the TMT format.
    
    The TMT format is a JSON with a nonempty merges list of token ID pairs. 
    '''

    with setup.CONSOLE.status('Converting tokenizer'):
        match format:
            case 'huggingface': merges = tokenizers.BPEConverter.huggingface(files.read_json(input))
            case 'tiktoken':
                merges = tokenizers.BPEConverter.tiktoken(files.read_text(input))

    with setup.CONSOLE.status('Writing converted JSON to file') as status:
        tokenizers.validate_merges(merges, input)
        if not setup.can_write(output, status): raise click.Abort()

        files.write_json(output, {'merges': merges})

    setup.print_done('Tokenizer converted.', output)

@click.group()
def train():
    '''Train and inspect model checkpoints.'''
    pass

@train.command('start')
@setup.arg_path(folder = False, exists = True)('config', help = 'Model config path')
@setup.arg_seed()
@setup.opt_data('train', 'eval')
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps()
@setup.arg_path(folder = False, exists = True, option = True)('--bpe', help = 'BPE tokenizer path')
@click.option('--run', type = str, help = 'Custom run folder name')
@click.option('--name', type = str, default = 'model', help = 'Model checkpoint name')
def train_start(
    config: Path, seed: int, data: str, eval_data: str,
    intervals: configs.Intervals, sample: configs.Sampling,
    length: int, steps: int,
    bpe: Path | None, run: str | None, name: str):
    '''Configure and train a new model.'''

    import tmt.runtime.checkpoint as checkpoint_tmt
    import tmt.runtime.runtime as runtime

    if run is not None: validation.file_name(run)
    validation.file_name(name)

    setup.check_training(seed, intervals, sample, length, steps)
    validation.globs(train = data, eval = eval_data)

    with setup.CONSOLE.status('Loading model config'):
        loaded_config = checkpoint_tmt.load_config(config)
        merges = None

        if bpe is not None:
            loaded_bpe = files.read_json(bpe)
            validation.instance(loaded_bpe, dict, f'BPE tokenizer {str(bpe)!r}')

            merges = tokenizers.BPEConverter.tmt(loaded_bpe)
            tokenizers.validate_merges(merges, bpe)

    file = run or files.stamp('file')
    checkpoint_path = Path('runs') / file / (name + '.safetensors')

    validation.require(
        not checkpoint_path.exists(),
        f'checkpoint {checkpoint_path} exists; use \'train resume\', or remove it'
    )

    with setup.CONSOLE.status('Training model'):
        runtime.TrainingRun(
            checkpoint_path, data, eval_data, loaded_config, merges,
            seed, steps, intervals, sample,
            resume = False, max_bytes = length
        ).run()

    setup.print_done(f'Training for {steps} steps complete.', checkpoint_path)

@train.command('resume')
@setup.arg_path(folder = False, exists = True, writable = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_seed()
@setup.opt_data('train', 'eval')
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps()
def train_resume(
    checkpoint: Path, seed: int, data: str, eval_data: str,
    intervals: configs.Intervals, sample: configs.Sampling, length: int, steps: int
):
    '''Resume training a model.'''

    import tmt.runtime.runtime as runtime

    setup.check_training(seed, intervals, sample, length, steps)
    validation.globs(train = data, eval = eval_data)

    with setup.CONSOLE.status('Training model'):
        runtime.TrainingRun(
            checkpoint, data, eval_data, None, None,
            seed, steps, intervals, sample,
            resume = True, max_bytes = length
        ).run()

    setup.print_done(f'Training for {steps} steps complete.', checkpoint)

@train.command('inspect')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
def train_inspect(checkpoint: Path):
    '''Inspect a checkpoint.'''

    import json
    import tmt.runtime.runtime as runtime

    summary = runtime.inspect(checkpoint)
    click.echo(json.dumps(summary))

@train.command('list')
@setup.arg_module('module')
def train_list(module: str):
    '''List all available modules of a specific type.'''
    
    from tmt.model.blocks import BLOCKS, LOSSES

    from rich.console import Console
    from rich.markup import escape

    registry = {'block': BLOCKS, 'loss': LOSSES}[module]

    # the listing is data, so it goes to stdout, one unwrapped line per module
    console = Console(soft_wrap = True)

    for name, entry in registry.items():
        console.print(f'[bold cyan]{escape(name)}:[/bold cyan] {escape(entry.desc)}')

@click.group()
def bench():
    '''Benchmark a model checkpoint.'''
    pass

@bench.command('eval')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Output JSON path')
@setup.opt_data('eval')
@setup.opt_length()
@click.option(
    '--window', type = int, multiple = True,
    help = 'Bit-per-byte context window, in input bytes before each target (can be set multiple times)'
)
def bench_eval(checkpoint: Path, output: Path, data: str, length: int, window: tuple[int, ...]):
    '''Evaluate a checkpoint using bit-per-byte metrics.'''

    import tmt.runtime.benchmark as benchmark
    import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_eval(length, window)
    validation.file_output(output, checkpoint)
    validation.globs(eval = data)
    checkpoint_tmt.ByteFiles(data).validate(length, 'eval')

    with setup.CONSOLE.status('Evaluating model'):
        files.write_json(output, benchmark.bpb_score(
            checkpoint_tmt.load(checkpoint).model,
            list(checkpoint_tmt.ByteFiles.load(data, length)),
            window
        ))

    setup.print_done('Evaluation complete.', output)

@bench.command('bench')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Output JSON path')
@setup.arg_seed()
@setup.opt_data('cola')
@click.option('--epochs', type = int, default = 1, help = 'CoLA classifier epochs')
@click.option('--split', type = float, default = 0.5, help = 'CoLA train fraction')
def bench_bench(checkpoint: Path, output: Path, seed: int, data: str, epochs: int, split: float):
    '''Benchmark a checkpoint using bit-per-byte metrics and CoLA (corpus of linguistic acceptability).'''

    import tmt.runtime.benchmark as benchmark
    import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_bench(seed, epochs, split)
    validation.file_output(output, checkpoint)
    validation.require(Path(data).is_file(), f'CoLA file {data!r} does not exist')

    with setup.CONSOLE.status('Benchmarking model'):
        files.write_json(output, benchmark.benchmark(
            checkpoint_tmt.load(checkpoint).model,
            data, seed,
            epochs, split
        ))

    setup.print_done('Benchmarking complete.', output)

@click.command()
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Output text path')
@click.argument('prompt', help = 'Generation prompt')
@setup.arg_seed()
@click.option('--length', type = int, default = 512, help = 'Generation length')
@click.option(
    '--temp', type = float, default = -1.0,
    help = 'Generation temperature (any negative value uses the checkpoint\'s temp)'
)
def generate(checkpoint: Path, output: Path, prompt: str, seed: int, length: int, temp: float):
    '''Generate text output using a checkpoint.'''

    import tmt.runtime.runtime as runtime
    import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_generate(prompt, seed, length, temp)
    validation.file_output(output, checkpoint)

    with setup.CONSOLE.status('Generating output'):
        generated = runtime.generate(
            checkpoint_tmt.load(checkpoint).model,
            prompt, length, seed, temp
        )

        with open(output, 'wb') as file: file.write(generated)

    setup.print_done('Generation complete.', output)

@click.command()
@setup.arg_path(folder = False, exists = True)('grid', help = 'Grid JSON path')
@setup.arg_path(folder = False, exists = True)('config', help = 'Base model config JSON path')
@setup.arg_path(folder = True, writable = True)('output', help = 'Output folder')
@setup.arg_seed()
@setup.opt_data('train', 'eval', 'dev')
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps()
@click.option('--name', type = str, default = 'model', help = 'Base model checkpoint name')
def sweep(
    grid: Path, config: Path, output: Path, seed: int,
    data: str, eval_data: str, dev_data: str,
    intervals: configs.Intervals, sample: configs.Sampling,
    length: int, steps: int, name: str
):
    '''Sweep through, train, and compare models of various configurations.'''

    import tmt.runtime.runtime as runtime

    setup.check_training(seed, intervals, sample, length, steps)
    validation.globs(train = data, eval = eval_data, dev = dev_data)

    with setup.CONSOLE.status('Sweeping through grid'):
        runtime.sweep(
            data, eval_data, dev_data,
            grid, config, output,
            name, seed, steps,
            intervals, sample, length
        )

    setup.print_done('Sweep complete.', output)

# registration

for cmd in (
    init, tokenizer, train, bench, generate, sweep
): setup.tmt.add_command(cmd)

@setup.wrap_interrupt
def main():
    # an uncaught KeyboardInterrupt makes Python exit by SIGINT, so shells and loops see the interrupt
    try: setup.tmt()
    except setup.Interrupted: raise KeyboardInterrupt from None