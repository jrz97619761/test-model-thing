from __future__ import annotations
from pathlib import Path

import functools
from contextlib import contextmanager
from typing import Generator

import rich_click as click
from rich.console import Console
from rich.markup import escape
from rich.status import Status

from tmt.util import validation, files, configs
from tmt.util.base import texts

@functools.cache
def console() -> Console:
    return Console(stderr = True)

CONTEXT_SETTINGS = dict(help_option_names = ['-h', '--help'], show_default = True)

# version

def checkout_commit(url: str) -> str | None:
    '''Return the commit of the git checkout whose top folder is at a file URL, if there is one.'''

    import subprocess

    from urllib.parse import urlparse
    from urllib.request import url2pathname

    command = ['git', '-C', url2pathname(urlparse(url).path), 'rev-parse', '--show-prefix', '--verify', 'HEAD']

    try: result = subprocess.run(command, stdout = subprocess.PIPE, stderr = subprocess.DEVNULL, text = True)
    except OSError: return None

    if result.returncode != 0: return None

    # A folder that only sits inside some other repository has a prefix, and that repository's
    # commit says nothing about tmt.
    prefix, commit = result.stdout.split('\n')[:2]
    return None if prefix else commit

def version() -> str:
    import json
    from importlib.metadata import distribution

    dist = distribution('test-model-thing')
    source = json.loads(dist.read_text('direct_url.json') or '{}')

    # pip records a commit only for an install from a git URL. An editable install runs the
    # checkout's own code, so git can name the commit. Any other folder install is a copy, and
    # the folder may have moved on since.
    commit = source.get('vcs_info', {}).get('commit_id')
    if commit is None and source.get('dir_info', {}).get('editable'): commit = checkout_commit(source['url'])

    return f'tmt {dist.version}, commit {commit or "unknown"}'

def show_version(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    if not value or ctx.resilient_parsing: return

    click.echo(version())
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

# command validation

def check_training(seed: int, intervals: configs.Intervals, sample: configs.Sampling, length: int, steps: int) -> None:
    validation.seed(seed)
    validation.positive(steps, '--steps')
    validation.positive(length, '--length')

    for part, value in zip(('LOG', 'SAVE', 'EVAL', 'SAMPLE'), intervals): validation.positive(value, f'--intervals {part}')

    prompt, sample_seed, sample_length = sample

    validation.iterable_nonempty(prompt, '--sample PROMPT')
    files.encode_text(prompt, '--sample PROMPT')

    validation.seed(sample_seed, '--sample SEED')
    validation.positive(sample_length, '--sample LENGTH')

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

# cli handling

@contextmanager
def pause_status(status: Status) -> Generator[None, None, None]:
    status.stop()

    try: yield
    finally: status.start()

def can_write(path: Path, status: Status) -> bool:
    if not path.exists(): return True
    from rich.prompt import Confirm

    prompt = f'{'Wipe directory' if path.is_dir() else 'Overwrite file'} [bold]{escape(str(path))}[/bold]?'
    with pause_status(status): return Confirm.ask(prompt, console = console(), default = False)

def wipe(folder: Path, status: Status) -> None:
    if folder.is_symlink(): console().print(f'[yellow]Symlink {escape(str(folder))} detected, leaving as is.[/yellow]', soft_wrap = True)
    elif can_write(folder, status): files.wipe(folder)

def done(message: str, path: Path) -> None:
    console().print(f'[green]{message}\nPath: [bold]{escape(str(path.resolve()))}[/bold][/green]', soft_wrap = True)

# tmt

CLICK_HINT = 'Use --help for more information'

INTERRUPTS = (click.exceptions.Abort, KeyboardInterrupt)

def wrap(fn):
    from tmt.util.base import errors
    import sys
    
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, int): sys.exit(result)

        except errors.TMTError as e: e.throw()

        except BrokenPipeError: raise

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