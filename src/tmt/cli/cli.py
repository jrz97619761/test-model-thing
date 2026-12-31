from __future__ import annotations
import tmt.cli.setup as setup
import rich_click as click

from tmt.util import validation, files, configs, progress, interrupts
from tmt.util.base import texts

from tmt.model import tokenizers

from pathlib import Path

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

    def make_folder(folder: Path, status: setup.Status) -> None:
        if wipe: setup.wipe(folder, status)
        folder.mkdir(parents = True, exist_ok = True)

    with setup.Status('Setting up workspace') as status:
        for file, value in (('model.json', configs.DEFAULT_CONFIG.dump()), ('grid.json', configs.DEFAULT_GRID)):
            if setup.can_write(workspace / file, status): files.write_json(workspace / file, value)

        make_folder(workspace / 'runs', status)

        status.title = 'Fetching datasets'
        for folder in ('train', 'eval', 'dev', 'cola'): make_folder(workspace / 'data' / folder, status)

    setup.done('Workspace initialized', path, status)
    setup.note(
        'Next: add text files to data/train/ and data/eval/, then run tmt train start model.json 1 in the workspace\n'
        'data/dev/ is what tmt sweep scores candidates on, data/cola/dev.tsv is what tmt bench bench reads'
    )

@click.group()
def tokenizer():
    '''Convert tokenizer files.'''
    pass

@tokenizer.command('convert')
@setup.arg_tokenizer('format')
@setup.arg_path(folder = False, exists = True)('input', help = 'Raw tokenizer path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Converted output path')
def tokenizer_convert(format: str, input: Path, output: Path):
    '''Convert third-party tokenizer formats to the TMT format.
    
    The TMT format is a JSON with a nonempty merges list of token ID pairs. 
    '''

    setup.check_output(output)

    with setup.Status('Converting tokenizer') as status:
        match format:
            case 'huggingface': merges = tokenizers.BPEConverter.huggingface(files.read_json(input))
            case 'tiktoken':
                merges = tokenizers.BPEConverter.tiktoken(files.read_text(input))

        status.title = 'Writing converted JSON to file'
        tokenizers.validate_merges(merges, input)
        if not setup.can_write(output, status): raise click.Abort()

        files.write_json(output, {'merges': merges})

    setup.done('Tokenizer converted', output, status)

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
@setup.opt_set()
@setup.opt_keep_best()
@setup.opt_time_limit()
def train_start(
    config: Path, seed: int, data: str, eval_data: str,
    intervals: configs.Intervals, sample: configs.Sampling,
    length: int, steps: int,
    bpe: Path | None, run: str | None, name: str, overrides: tuple[str, ...], keep_best: bool, time_limit: float | None):
    '''Configure and train a new model.'''

    with interrupts.held():
        import tmt.runtime.checkpoint as checkpoint_tmt
        import tmt.runtime.runtime as runtime

    if run is not None: validation.string_filename(run)
    validation.string_filename(name)

    setup.check_training(seed, intervals, sample, length, steps, time_limit)
    validation.globs(train = data, eval = eval_data)

    training = None
    with setup.on_interrupt(lambda: setup.saved_note(training)), setup.Status('Loading model config') as status:
        loaded_config = checkpoint_tmt.load_config(config, overrides)
        merges = setup.load_bpe(bpe)

        file = run or files.stamp('file')
        checkpoint_path = Path('runs') / file / (name + '.safetensors')

        validation.path_notexists(checkpoint_path)

        status.title = 'Training model'
        training = runtime.TrainingRun(
            checkpoint_path, data, eval_data, loaded_config, merges,
            seed, steps, intervals, sample,
            resume = False, max_bytes = length, callback = status.report, keep_best = keep_best, time_limit = time_limit
        )
        training.run()

    setup.done(setup.trained_message(training, steps, time_limit), checkpoint_path, status)
    setup.report_trained(training, keep_best)

# what a resume takes from the checkpoint's last run
RESUMED = ('data', 'eval_data', 'intervals', 'sample', 'length', 'keep_best')

@setup.defaults_from_last_run(RESUMED)
@train.command('resume')
@setup.arg_path(folder = False, exists = True, writable = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_seed()
@setup.opt_data('train', 'eval')
@setup.opt_intervals()
@setup.opt_sample()
@setup.opt_length()
@setup.opt_steps(help = 'Optimizer steps to train beyond the checkpoint\'s')
@setup.opt_keep_best()
@setup.opt_time_limit()
@click.pass_context
def train_resume(
    ctx: click.Context, checkpoint: Path, seed: int, data: str, eval_data: str,
    intervals: configs.Intervals, sample: configs.Sampling, length: int, steps: int, keep_best: bool, time_limit: float | None
):
    '''Resume training a model.

    Data globs, --length, --intervals, --sample and --keep-best default to what the checkpoint's last run used.

    A <name>.best checkpoint without a manifest of its own takes them from <name>, except --keep-best.
    Resuming it overwrites that best checkpoint. With no manifest at all, the values after "else" below apply.

    Log rows past the checkpoint's step, which it does not hold, are dropped from the logs after copying them
    to *_old_* files beside them.
    '''

    with interrupts.held():
        import tmt.runtime.runtime as runtime

    def recorded() -> dict:
        setup.report_settings_source(checkpoint, runtime.settings_source(checkpoint))
        return runtime.recorded_settings(checkpoint)

    settings = setup.fill_recorded(ctx, RESUMED, recorded, 'From the last run\'s manifest')
    data, eval_data, intervals, sample, length, keep_best = (settings[name] for name in RESUMED)

    setup.check_training(seed, intervals, sample, length, steps, time_limit)
    validation.globs(train = data, eval = eval_data)

    training = None
    with setup.on_interrupt(lambda: setup.saved_note(training)), setup.Status('Training model') as status:
        training = runtime.TrainingRun(
            checkpoint, data, eval_data, None, None,
            seed, steps, intervals, sample,
            resume = True, max_bytes = length, callback = status.report, keep_best = keep_best, time_limit = time_limit
        )
        training.run()

    setup.done(setup.trained_message(training, steps, time_limit), checkpoint, status)
    setup.report_trained(training, keep_best)

@train.command('inspect')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
def train_inspect(checkpoint: Path):
    '''Inspect a checkpoint.

    For a <name>.best checkpoint without a manifest of its own, kept_best_of names the run that kept it,
    with the eval bpb and opt step it was kept at.
    '''

    import json
    with interrupts.held():
        import tmt.runtime.runtime as runtime

    summary = runtime.inspect(checkpoint)
    click.echo(json.dumps(summary))

@train.command('list')
@setup.arg_module('module')
def train_list(module: str):
    '''List all available modules of a specific type.'''
    
    with interrupts.held():
        from tmt.model.blocks import BLOCKS
        from tmt.model.losses import LOSSES

    from rich.console import Console
    from rich.markup import escape

    registry = {'block': BLOCKS, 'loss': LOSSES}[module]

    # the listing is data, so it goes to stdout, one unwrapped line per module
    console = Console(soft_wrap = True)

    for name, entry in registry.items():
        console.print(f'[bold cyan]{escape(name)}:[/bold cyan] {escape(entry.desc)}')

@click.command('check')
@setup.arg_path(folder = False, exists = True)('config', help = 'Model config path')
@setup.opt_set()
@setup.arg_path(folder = False, exists = True, option = True)('--bpe', help = 'BPE tokenizer path')
@click.option('--steps', type = int, default = 256, help = 'Training steps to time')
@click.option('--traces', is_flag = True, help = 'Compare trace gradients with full backpropagation through time')
@click.option('--format', 'layout', type = click.Choice(['text', 'json']), default = 'text', help = 'Output format')
@click.pass_context
def check_config(
    ctx: click.Context, config: Path, overrides: tuple[str, ...], bpe: Path | None,
    steps: int, traces: bool, layout: str
):
    '''Check a config's blocks and loss before training them.

    Builds the model and trains it on a short text. Reports its size and speed, and whether outputs and
    gradients are finite, every weight gets a gradient, and reset, frozen steps, snapshots and checkpoints
    behave. Exits 1 if anything fails.
    '''

    import json
    with interrupts.held():
        import tmt.runtime.check as check
        import tmt.runtime.checkpoint as checkpoint_tmt
        import tmt.cli.report as view

    validation.positive(steps, '--steps')

    with setup.Status('Checking model') as status:
        status.report(progress.Progress('loading'))
        result = check.check(
            checkpoint_tmt.load_config(config, overrides), setup.load_bpe(bpe),
            steps, traces, callback = status.report
        )

    if layout == 'json':
        click.echo(json.dumps(files.nullify({**result, 'findings': [finding._asdict() for finding in result['findings']]}), indent = 4))
    else:
        loaded = ', '.join(dict.fromkeys(result.get('sources', {}).values())) or 'unknown'
        view.check_result(result, loaded)

    if any(finding.status == 'fail' for finding in result['findings']): ctx.exit(1)

@click.group('config')
def config_group():
    '''Build config files.'''
    pass

@config_group.command('grid')
@click.argument(
    'paths', nargs = -1, required = True, type = click.Path(path_type = Path, exists = True, dir_okay = False),
    help = 'Model config paths'
)
@click.option('--seed', 'seeds', type = int, multiple = True, help = 'RNG seed to repeat every candidate with (can be set multiple times)')
def config_grid(paths: tuple[Path, ...], seeds: tuple[int, ...]):
    '''Print the sweep grid that covers the given configs.

    Each setting lists every value it takes in them. A sweep runs all combinations, which can be more
    candidates than configs. hparams are included only when the configs differ in them.
    '''

    import json
    with interrupts.held():
        import tmt.runtime.checkpoint as checkpoint_tmt

    for seed in seeds: validation.seed(seed, '--seed')
    loaded = [checkpoint_tmt.load_config(path) for path in paths]

    sections = ['core', 'modules', 'custom']
    if len({config.hparams for config in loaded}) > 1: sections.append('hparams')

    grid = configs.create_grid(loaded, seeds, sections)
    click.echo(json.dumps(grid, indent = 4))

    combinations = configs.grid_size({key: value for key, value in grid.items() if key != 'seed'})
    summary = f'{texts.counted(len(loaded), 'config')} -> {texts.counted(combinations, 'combination')}'

    if seeds:
        candidates = texts.counted(combinations * len(seeds), 'candidate')
        summary += f' x {texts.counted(len(seeds), 'seed')} = {candidates}'

    setup.note(summary)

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

    with interrupts.held():
        import tmt.runtime.benchmark as benchmark
        import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_eval(length, window)
    setup.check_output(output, checkpoint)
    validation.globs(eval = data)
    held = checkpoint_tmt.ByteFiles(data).validate(length, 'eval')
    setup.check_output(output, data = held.filenames())

    with setup.Status('Evaluating model') as status:
        status.report(progress.Progress('loading'))
        loaded = checkpoint_tmt.load(checkpoint).model
        score = benchmark.bpb_score(loaded, list(held.get(length)), window, callback = status.report)

        files.write_json(output, {
            **score, 'source': benchmark.source(checkpoint, loaded, held.filenames(), length = length, window = list(window))
        })

    setup.done('Evaluation complete', output, status)
    setup.report_bpb(score)

@bench.command('bench')
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Output JSON path')
@setup.arg_seed()
@setup.opt_data('cola')
@click.option('--epochs', type = int, default = 1, help = 'CoLA classifier epochs')
@click.option('--split', type = float, default = 0.5, help = 'CoLA train fraction')
def bench_bench(checkpoint: Path, output: Path, seed: int, data: str, epochs: int, split: float):
    '''Benchmark a checkpoint using bit-per-byte metrics and CoLA (corpus of linguistic acceptability).'''

    with interrupts.held():
        import tmt.runtime.benchmark as benchmark
        import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_bench(seed, epochs, split)
    setup.check_output(output, checkpoint, [data])
    validation.path_file(data)

    with setup.Status('Benchmarking model') as status:
        status.report(progress.Progress('loading'))
        loaded = checkpoint_tmt.load(checkpoint).model
        result = benchmark.benchmark(loaded, data, seed, epochs, split, callback = status.report)

        source = benchmark.source(checkpoint, loaded, [str(Path(data).resolve())], seed = seed, epochs = epochs, split = split)
        files.write_json(output, {**result, 'source': source})

    setup.done('Benchmarking complete', output, status)
    setup.report_bpb(result['bpb'])
    setup.report_cola(result['cola'])

@click.command()
@click.argument(
    'paths', nargs = -1, type = click.Path(path_type = Path, exists = True),
    help = 'Run folders, sweep folders or checkpoints (defaults to everything under cwd)'
)
@click.option('--sort', type = click.Choice(['run', 'step', 'params', 'bpb', 'best', 'dev', 'speed']), default = 'run', help = 'Row order')
@click.option('--format', 'layout', type = click.Choice(['table', 'json', 'markdown']), default = 'table', help = 'Output format')
@click.option(
    '--baseline', type = click.Path(path_type = Path, exists = True),
    help = 'Run folder or checkpoint to show score differences against'
)
@click.option('--by-seed', is_flag = True, help = 'Average runs that differ only in seed')
@click.option('--curve', is_flag = True, help = 'Plot each run\'s loss and eval scores over time')
@click.option('--samples', is_flag = True, help = 'Print each run\'s latest training sample')
def runs(
    paths: tuple[Path, ...], sort: str, layout: str,
    baseline: Path | None, by_seed: bool, curve: bool, samples: bool
):
    '''List and compare training runs.

    bpb is bits per byte of held-out data, so lower is better. upd/s is training steps per second, and ± is
    the standard deviation over seeds.

    Setting columns show only what differs between the listed runs. A * marks a score measured on
    other data than the rest, and sorting by a score puts those last. The seed is the one that initialised
    the model.

    Scores go up to the last saved step, except that best also counts the score of a kept .best file. A sweep
    candidate trained further since has no dev bpb. A <name>.best checkpoint is not listed; naming one says
    which run kept it. A table too wide for the terminal is split into several, and --format json says which
    scores compare.

    --by-seed merges runs with the same settings, tokenizer, eval data and training history, meaning
    the data file contents, block and loss code and step count of each part, across resumes. A part that
    ran to the end of a --time-limit counts as the steps and limit asked for. Repeats of one seed are
    averaged first and count as one.
    '''

    with interrupts.held():
        import tmt.runtime.report as report
        import tmt.cli.report as view

    paths = paths or (Path('.'), )
    base = None

    if baseline is not None:
        folders = report.find([baseline])
        validation.require(
            len(folders) == 1, lambda: texts.escape(report.kept_best_note(baseline) or '--baseline should name one run: its folder or checkpoint')
        )
        paths = (*paths, baseline)

    found = report.collect(paths, setup.warning)

    notes = [note for path in dict.fromkeys(paths) if (note := report.kept_best_note(path))]
    for note in notes: setup.console().print(texts.escape(texts.one_line(note)), soft_wrap = True, highlight = False)

    if baseline is not None: base = next(run for run in found if run.folder.resolve() == folders[0].resolve())
    found = report.ordered(found, sort, base)

    if not found and layout != 'json':
        if not notes: setup.console().print('No runs found.')

    else: view.show(found, layout, base, by_seed, curve, samples, sort)

@click.command()
@setup.arg_path(folder = False, exists = True)('checkpoint', help = 'Model checkpoint path')
@setup.arg_path(folder = False, writable = True)('output', help = 'Output text path, or - for stdout')
@click.argument('prompt', help = 'Generation prompt')
@setup.arg_seed()
@click.option('--length', type = int, default = 512, help = 'Generation length')
@click.option(
    '--temp', type = float, default = -1.0,
    help = 'Generation temperature (any negative value uses the checkpoint\'s temp)'
)
def generate(checkpoint: Path, output: Path, prompt: str, seed: int, length: int, temp: float):
    '''Generate text output using a checkpoint.'''

    with interrupts.held():
        import tmt.runtime.runtime as runtime
        import tmt.runtime.checkpoint as checkpoint_tmt

    setup.check_generate(prompt, seed, length, temp)

    to_stdout = str(output) == '-'
    # the manifest is only read when there is a file that could be lost
    if not to_stdout: setup.check_output(output, checkpoint, runtime.recorded_data(checkpoint) if output.exists() else ())

    with setup.Status('Generating output') as status:
        status.report(progress.Progress('loading'))
        generated = runtime.generate(
            checkpoint_tmt.load(checkpoint).model,
            prompt, length, seed, temp, callback = status.report
        )

        if not to_stdout: files.write_bytes(output, generated)

    # after the status display has stopped, which would otherwise capture stdout
    if to_stdout: setup.write_stdout(generated)

    setup.done('Generation complete', None if to_stdout else output, status)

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
@setup.opt_set()
@setup.arg_path(folder = False, exists = True, option = True)('--bpe', help = 'BPE tokenizer path, used by every candidate')
@click.option('--dry-run', is_flag = True, help = 'List and check the candidates without training them')
@click.option('--keep-going', is_flag = True, help = 'Continue past a failed candidate')
@click.option('--resume', is_flag = True, help = 'Finish the sweep in OUTPUT, training the candidates it has no result for')
@setup.opt_time_limit()
@click.pass_context
def sweep(
    ctx: click.Context, grid: Path, config: Path, output: Path, seed: int,
    data: str, eval_data: str, dev_data: str,
    intervals: configs.Intervals, sample: configs.Sampling,
    length: int, steps: int, name: str, overrides: tuple[str, ...], bpe: Path | None,
    dry_run: bool, keep_going: bool, resume: bool, time_limit: float | None
):
    '''Sweep through, train, and compare models of various configurations.

    --set changes the base config. The grid's own values still apply on top of it, so --set on a setting the
    grid lists has no effect, and warns.

    Every candidate is built and trained for two steps first, so a broken one stops the sweep before
    it starts. A non-finite loss or gradient there only warns, as it does in training.

    With --keep-going, failed candidates are listed in failures.jsonl and the command exits 1 at the end.
    --time-limit applies to each candidate.

    --resume needs the grid, config, --name, --steps, --time-limit, --length, tokenizer, data file contents
    and block code of the sweep it finishes, and its SEED unless the grid lists seeds. The data and OUTPUT may
    have moved. --intervals and --sample default to the ones that sweep used.
    '''

    with interrupts.held():
        import tmt.runtime.runtime as runtime
        import tmt.runtime.report as report
        import tmt.cli.report as view

    if resume:
        settings = setup.fill_recorded(
            ctx, ('intervals', 'sample'), lambda: runtime.recorded_sweep_settings(output), 'From the sweep\'s record'
        )
        intervals, sample = settings['intervals'], settings['sample']

    setup.check_training(seed, intervals, sample, length, steps, time_limit)
    validation.globs(train = data, eval = eval_data, dev = dev_data)

    if dry_run:
        with setup.Status('Checking grid') as status:
            plan = runtime.plan_sweep(
                data, eval_data, dev_data,
                grid, config, output,
                name, seed, steps,
                intervals, sample, length, callback = status.report,
                overrides = overrides, merges = setup.load_bpe(bpe), resume = resume, time_limit = time_limit
            )

        view.sweep_plan(plan, steps)
        if plan.failed: ctx.exit(1)
        return

    with setup.on_interrupt(lambda: setup.resume_note(output)), setup.Status('Sweeping through grid') as status:
        best = runtime.sweep(
            data, eval_data, dev_data,
            grid, config, output,
            name, seed, steps,
            intervals, sample, length, callback = status.report,
            overrides = overrides, merges = setup.load_bpe(bpe), keep_going = keep_going, resume = resume,
            time_limit = time_limit
        )

    failures = files.read_jsonl(output / 'failures.jsonl')
    setup.done('Sweep finished' if failures else 'Sweep complete', output, status)

    if output.is_dir(): view.sweep_summary(report.collect([output], setup.warning), best and best['run']['checkpoint'])

    validation.require(not failures, f'Sweep finished with {len(failures)} failed candidate(s), retry them with --resume')

# registration

for cmd in (
    init, tokenizer, train, runs, check_config, config_group, bench, generate, sweep
): setup.tmt.add_command(cmd)

@setup.wrap
def main():
    interrupts.raise_on_termination()

    try: setup.tmt(standalone_mode = False)
    finally: setup.flush_stdout()