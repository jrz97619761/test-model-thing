from __future__ import annotations
from pathlib import Path

import functools
import os
import shlex
import sys
import time
from contextlib import contextmanager, suppress
from datetime import timedelta
from typing import Any, BinaryIO, Callable, Generator, Iterable, Iterator

import rich_click as click
from click.core import ParameterSource
from rich.console import Console, ConsoleOptions, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from tmt.util import validation, files, configs, progress, environment
from tmt.util.base import texts

from tmt.runtime import records  # does not load mlx

@functools.cache
def console() -> Console:
    return Console(stderr = True)

CONTEXT_SETTINGS = dict(help_option_names = ['-h', '--help'], show_default = True)

# lets a narrow help table break --x/--no-x at the slash rather than inside a flag
click.rich_click.DELIMITER_SLASH = ' / '

# version

def show_version(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    if not value or ctx.resilient_parsing: return

    click.echo(environment.version())
    ctx.exit()

@click.group(context_settings = CONTEXT_SETTINGS)
@click.option(
    '--version', is_flag = True, is_eager = True, expose_value = False, callback = show_version,
    help = 'Show the version and exit.'
)
def tmt():
    '''test-model-thing command line interface.

    The current model config version is 2.
    '''
    pass

# shortcuts

def arg_path(folder: bool, writable: bool = False, exists: bool = False, option: bool = False) -> functools.partial:
    path = click.Path(path_type = Path, exists = exists, writable = writable, file_okay = not folder, dir_okay = folder)
    return functools.partial(click.option if option else click.argument, type = path)

arg_tokenizer = functools.partial(click.argument, type = click.Choice(
    ['huggingface', 'tiktoken']
), help = 'Tokenizer format')

arg_module = functools.partial(click.argument, type = click.Choice(
    ['block', 'loss']
), help = 'Module type')

arg_seed = functools.partial(click.argument, 'seed', type = int, help = 'RNG seed')

opt_bpe = functools.partial(arg_path(folder = False, exists = True, option = True), '--bpe', help = 'BPE tokenizer path')

def opt_format(*choices: str) -> Callable:
    '''--format, defaulting to the first choice.'''
    return click.option('--format', 'layout', type = click.Choice(choices), default = choices[0], help = 'Output format')

opt_length = functools.partial(
    click.option, '--length', type = int, default = 8192,
    help = 'Held-out evaluation input budget, in bytes'
)
opt_steps = functools.partial(
    click.option, '--steps', type = int, default = 10000,
    help = 'Optimizer steps'
)

opt_intervals = functools.partial(
    click.option, '--intervals', nargs = 4, type = (int, int, int, int), default = (100, 500, 1000, 500),
    help = 'Intervals for logging, saving, evaluating, and sampling',
    metavar = 'LOG SAVE EVAL SAMPLE', callback = lambda ctx, param, value: configs.Intervals(*value)
)
opt_sample = functools.partial(
    click.option, '--sample', nargs = 3, type = (str, int, int), default = ('The ', 11, 256),
    help = 'Sampling prompt, seed, and length',
    metavar = 'PROMPT SEED LENGTH', callback = lambda ctx, param, value: configs.Sampling(*value)
)

opt_set = functools.partial(
    click.option, '--set', 'overrides', multiple = True, metavar = 'PATH=VALUE',
    help = 'Change a config setting, such as core.dim=64 (can be set multiple times)'
)

opt_keep_best = functools.partial(
    click.option, '--keep-best/--no-keep-best', default = False,
    help = 'Also keep the checkpoint with the lowest eval bpb, so the eval data is no longer held out for that file. '
    'A .best file the run did not write is never replaced'
)

opt_time_limit = functools.partial(
    click.option, '--time-limit', type = float, metavar = 'SECONDS',
    help = 'Also stop after this much time in training steps, not counting evals, samples or saves'
)

DATA_ROLES = {
    'train': ('--data', 'data/train/**', 'Training document glob'),
    'eval': ('--eval-data', 'data/eval/**', 'Held-out evaluation document glob'),
    'dev': ('--dev-data', 'data/dev/**', 'Sweep development document glob'),
    'cola': ('--data', 'data/cola/dev.tsv', 'CoLA TSV file path')
}

def opt_data(*roles: str):
    '''Data options, one flag per data set so each can change on its own.

    Training and sweeps take the train glob as --data, plus --eval-data and --dev-data.
    A command with a single data set takes it as --data.
    '''

    def decorate(fn):
        # click lists options in reverse order of application, so apply the last one first
        for role in reversed(roles):
            flag, default, text = DATA_ROLES[role]
            if len(roles) == 1: flag = '--data'

            fn = click.option(flag, type = str, default = default, help = text, metavar = 'PATH' if role == 'cola' else 'GLOB')(fn)

        return fn

    return decorate

# recorded settings

def as_typed(value: Any) -> str:
    '''A flag's value as written on the command line.'''
    return ' '.join(shlex.quote(str(item)) for item in (value if isinstance(value, tuple) else (value, )))

def defaults_from_last_run(names: tuple[str, ...]) -> Callable[[click.Command], click.Command]:
    '''Help shows the last run's value as the default of each named option.'''

    def decorate(command: click.Command) -> click.Command:
        for param in command.params:
            if param.name not in names: continue
            param.show_default = f'last run\'s, else {'off' if param.default is False else as_typed(param.default)}'

        return command

    return decorate

def fill_recorded(
    ctx: click.Context, names: tuple[str, ...], recorded: Callable[[], dict[str, Any]], source: str
) -> dict[str, Any]:
    '''The command's parameters, with recorded values in place of the defaults the user did not override.'''

    # a record that nothing is taken from is not read, so a damaged one does not block a fully typed command
    defaulted = [name for name in names if ctx.get_parameter_source(name) is ParameterSource.DEFAULT]
    if not defaulted: return dict(ctx.params)

    taken = {name: value for name, value in recorded().items() if name in defaulted and value != ctx.params[name]}

    if taken:
        flags = {param.name: param.opts[0] for param in ctx.command.params}
        words = ' '.join(flags[name] if value is True else f'{flags[name]} {as_typed(value)}' for name, value in taken.items())

        console().print(f'{source}: {escape(texts.one_line(words))}', soft_wrap = True)

    return {**ctx.params, **taken}

def report_settings_source(checkpoint: Path, source: Path | None) -> None:
    if source == checkpoint: return

    used = 'the defaults' if source is None else f'the data and reporting settings of {source}, without --keep-best'
    console().print(escape(f'No manifest for {checkpoint}, using {used}'), soft_wrap = True, highlight = False)

# command validation

def check_training(
    seed: int, intervals: configs.Intervals, sample: configs.Sampling, length: int, steps: int,
    time_limit: float | None = None
) -> None:
    validation.seed(seed)
    if time_limit is not None:
        validation.finite(time_limit, '--time-limit')
        validation.positive(time_limit, '--time-limit')

    validation.positive(steps, '--steps')
    validation.positive(length, '--length')

    for part, value in zip(('LOG', 'SAVE', 'EVAL', 'SAMPLE'), intervals): validation.positive(value, f'--intervals {part}')

    prompt, sample_seed, sample_length = sample

    validation.iterable_nonempty(prompt, '--sample PROMPT')
    files.encode_text(prompt, '--sample PROMPT')

    validation.seed(sample_seed, '--sample SEED')
    validation.positive(sample_length, '--sample LENGTH')

def check_output(output: Path, checkpoint: Path | None = None, data: Iterable[str] = ()) -> None:
    '''Refuses, before any work, an output file that cannot be written or would replace an input.'''
    validation.require(str(output) != '-', 'OUTPUT - stands for stdout, which only generate writes to')
    validation.path_writable(output)
    hashes: set[str] = set()

    if checkpoint is not None:
        validation.path_output(output, checkpoint)

        # the manifest is only read when there is a file that could be lost
        if output.is_file():
            recorded = records.recorded_data(checkpoint)
            data, hashes = [*data, *recorded.files], recorded.hashes

    for path in data:
        validation.require(
            not (output.exists() and Path(path).exists() and output.samefile(path)),
            lambda: f'OUTPUT {texts.escape(output)} is a data file, which would be overwritten'
        )

    # a moved or copied workspace holds the same data under paths the record does not name
    if hashes and output.stat().st_size:
        validation.require(
            environment.data_hashes([output])[str(output)]['sha256'] not in hashes,
            lambda: f'OUTPUT {texts.escape(output)} holds the same bytes as a data file of the checkpoint, so it is left as it is'
        )

def check_eval(length: int, window: tuple[int, ...]) -> None:
    validation.positive(length, '--length')
    for value in window: validation.positive(value, '--window')

def check_bench(seed: int, epochs: int, split: float) -> None:
    validation.seed(seed)
    validation.positive(epochs, '--epochs')

    validation.finite(split, '--split')
    validation.bounded(split, 'ge', 0, '--split')
    validation.bounded(split, 'le', 1, '--split')

def check_generate(prompt: str, seed: int, length: int, temp: float) -> None:
    validation.seed(seed)

    validation.iterable_nonempty(prompt, 'PROMPT')
    files.encode_text(prompt, 'PROMPT')

    validation.positive(length, '--length', strict = False)
    validation.finite(temp, '--temp')

# status display

def warning(message: str, where: str = '') -> None:
    console().print(f'[yellow]Warning{where}: {escape(texts.printable(message))}[/yellow]', soft_wrap = True)

def duration(seconds: float) -> str:
    '''Seconds below a minute, and h:mm:ss from there.'''
    return f'{seconds:.2f}s' if seconds < 60 else str(timedelta(seconds = round(seconds)))

class Status:
    '''Shows elapsed time, and a bar while the work is countable. Only draws when stderr is a terminal.'''

    BAR = (10, 40)  # narrowest and widest bar

    def __init__(self, title: str) -> None:
        self.title = title
        self.event = progress.Progress()

        self.started = self.reported = self.counted = time.perf_counter()
        self.working = 0.0  # time spent on the counted work alone, without evals, samples and saves

        self.spinner = Spinner('dots', style = 'status.spinner')

        # FORCE_COLOR makes rich treat a redirected stderr as a terminal
        self.visible = console().is_interactive and console().file.isatty()
        self.live = Live(self, console = console(), refresh_per_second = 10, transient = True)

    def __enter__(self) -> Status:
        self.start()
        return self

    def __exit__(self, *_) -> None: self.stop()

    def start(self) -> None:
        if self.visible: self.live.start()

    def stop(self) -> None:
        # writing to a terminal that has been closed fails, which must not keep a run from saving
        if self.visible:
            with suppress(OSError): self.live.stop()

    @property
    def elapsed(self) -> float: return time.perf_counter() - self.started

    def report(self, event: progress.Progress) -> None:
        if event.note:
            with suppress(OSError): note(event.note)
            return

        if event.warning:
            candidate = f' ({event.run})' if event.run else ''
            with suppress(OSError): warning(event.warning, candidate)
            return

        now = time.perf_counter()
        previous, count = self.event, event.count

        if count is not None and count.done == 0: self.counted, self.working = now, 0.0
        elif previous.count is not None and previous.phase is None: self.working += now - self.reported

        self.reported, self.event = now, event

        # a short phase could otherwise start and end between two refreshes
        if self.visible and event.phase != previous.phase:
            with suppress(OSError): self.live.refresh()

    def details(self, event: progress.Progress) -> Iterator[str]:
        if event.opt_step is not None:
            yield f'opt step {event.opt_step}'

            count = event.count
            if event.loss is not None: yield f'loss {event.loss:.4f}'
            if count.done and self.working: yield f'{count.done / self.working:.1f} updates/s'

            if 0 < count.done < count.total:
                left = (time.perf_counter() - self.counted) / count.done * (count.total - count.done)
                if event.time_left is not None: left = min(left, event.time_left)  # the limit may end it sooner
                yield f'{duration(left)} left{' in this candidate' if event.run else ''}'

        if event.phase: yield f'{event.phase} {event.part}' if event.part else event.phase

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> Iterator[RenderableType]:
        event = self.event  # the training thread can replace it during a refresh

        details = ', '.join(self.details(event))
        info = [str(count) for count in (event.run, event.count) if count]
        if event.count is None and details: info.append(details)

        info = f'({', '.join([*info, f'elapsed {duration(self.elapsed)}'])})'

        if event.count is None:
            self.spinner.update(text = Text(f'{self.title} {info}'))
            yield self.spinner
            return

        # without room for a bar, the text alone wraps
        narrowest, widest = self.BAR
        width = min(widest, options.max_width - len(self.title) - len(info) - 2)

        if width < narrowest: yield Text(f'{self.title} {info}')
        else:
            line = Table.grid(padding = (0, 1))
            line.add_row(self.title, ProgressBar(event.count.total, event.count.done, width), Text(info))
            yield line

        if details: yield Text(details, style = 'dim')

# cli handling

@contextmanager
def pause_status(status: Status) -> Generator[None, None, None]:
    status.stop()
    paused = time.perf_counter()

    try: yield
    finally:
        status.started += time.perf_counter() - paused  # waiting for an answer is not work
        status.start()

def can_write(path: Path, status: Status) -> bool:
    if not path.exists(): return True
    from rich.prompt import Confirm

    action = 'Wipe directory' if path.is_dir() else 'Overwrite file'
    prompt = f'{action} [bold]{escape(str(path))}[/bold]?'

    if sys.stdin is not None:  # None when the shell closed it
        with pause_status(status), suppress(EOFError): return Confirm.ask(prompt, console = console(), default = False)

    validation.require(False, lambda: f'No input to answer \'{action} {texts.escape(path)}?\', so it was left as is')

def wipe(folder: Path, status: Status) -> None:
    if folder.is_symlink(): console().print(f'[yellow]Symlink {escape(str(folder))} detected, leaving as is.[/yellow]', soft_wrap = True)
    elif can_write(folder, status): files.wipe(folder)

def done(message: str, path: Path | None, status: Status) -> None:
    where = '' if path is None else f'\nPath: [bold]{escape(str(path.resolve()))}[/bold]'
    console().print(f'[green]{message} in {duration(status.elapsed)}.{where}[/green]', soft_wrap = True)

def trained_message(training, steps: int, time_limit: float | None) -> str:
    if time_limit is None or training.completed >= steps: return f'Training for {steps} steps complete'
    return f'Training stopped at the time limit after {training.completed} of {steps} steps'

def note(message: str) -> None:
    '''A plain status line.'''
    console().print(escape(message), soft_wrap = True, highlight = False)

def report_trained(training, keep_best: bool) -> None:
    if training.eval_bpb is not None:
        note(f'Eval bpb: {training.eval_bpb:.4f} at opt step {training.opt_step} (bits per byte, lower is better)')

    if keep_best and training.best is not None:
        note(f'Best: {training.best_path.resolve()} (bpb {training.best['bpb']:.4f} at opt step {training.best['opt_step']})')

def report_bpb(score: dict[str, Any], label: str = 'Eval bpb') -> None:
    note(f'{label}: {score['full']['bpb']:.4f} (bits per byte, lower is better)')

    if windows := ', '.join(f'{row['window']} = {row['bpb']:.4f}' for row in score['windows']):
        note(f'By context window in bytes: {windows}')

def report_cola(epochs: list[dict[str, Any]]) -> None:
    held = epochs[-1]['held']

    if not sum(held[count] for count in ('tp', 'tn', 'fp', 'fn')): note('CoLA held-out MCC: none, no sentences were held out')
    else: note(f'CoLA held-out MCC: {held['mcc']:.2f} (from -100 to 100, 0 is chance)')

@contextmanager
def on_interrupt(message: Callable[[], str | None]) -> Generator[None, None, None]:
    # enter it before the status display, so that has stopped when the message prints
    try: yield
    except KeyboardInterrupt:
        if text := message(): note(texts.printable(text))
        raise

def saved_note(training) -> str | None:
    if training is None or training.saved_step is None: return None
    return f'Checkpoint saved at opt step {training.saved_step}\nPath: {training.checkpoint.resolve()}'

def resume_note(output: Path) -> str | None:
    if not (output / 'sweep.json').is_file(): return None  # stopped before there was anything to resume
    return f'Run the same command with --resume to finish the sweep in {output.resolve()}'

def run_training(
    title: str, make: Callable[[Status], Any], path: Path, steps: int, time_limit: float | None, keep_best: bool
) -> None:
    '''Makes a training run under the status display, runs it and reports the result.'''
    training = None
    with on_interrupt(lambda: saved_note(training)), Status(title) as status:
        training = make(status)
        training.run()

    done(trained_message(training, steps, time_limit), path, status)
    report_trained(training, keep_best)

def stdout_is_terminal() -> bool: return sys.stdout.isatty()
def binary_stdout() -> BinaryIO: return sys.stdout.buffer

def write_stdout(data: bytes) -> None:
    '''Raw bytes into a pipe. On a terminal, control characters are escaped so model output cannot drive it.'''
    if stdout_is_terminal(): click.echo(texts.printable(data.decode('utf-8', errors = 'replace')))
    else:
        stream = binary_stdout()
        stream.write(data)
        stream.flush()

        # a pipe can still lead to the terminal, where the next status line would run on from the text
        if console().is_terminal and not data.endswith(b'\n'): console().print()

def flush_stdout() -> None:
    '''A reader that closed early would otherwise only be noticed, and reported at length, while Python exits.'''
    if sys.stdout is None: return

    try: sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)

# tmt

CLICK_HINT = 'Use --help for more information'

INTERRUPTS = (click.exceptions.Abort, KeyboardInterrupt)

def wrap(fn):
    from tmt.util.base import errors

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, int): sys.exit(result)

        except errors.TMTError as e: e.throw()

        except click.FileError as e:
            errors.TMTError.warn(texts.escape(e), title = 'Failed to import file!', hint = CLICK_HINT, code = e.exit_code).throw()

        except click.UsageError as e:
            errors.TMTError.warn(texts.escape(e), title = 'Failed to parse command!', hint = CLICK_HINT, code = e.exit_code).throw()

        except click.ClickException as e:
            errors.TMTError.error(texts.escape(e), title = 'Error!', hint = CLICK_HINT, code = e.exit_code).throw()

        except OSError as e:
            errors.TMTError.error(texts.escape(e), title = 'OS Error!', code = 1).throw()

        except INTERRUPTS:
            excepthook = sys.excepthook

            def interrupted(kind, value, traceback) -> None:
                if issubclass(kind, INTERRUPTS): click.echo('TMT interrupted.\n', err = True)
                else: excepthook(kind, value, traceback)

            sys.excepthook = interrupted
            raise KeyboardInterrupt from None

    return wrapper

tmt.main = wrap(tmt.main)