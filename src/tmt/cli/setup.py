from importlib.metadata import distribution
from pathlib import Path

import functools
from contextlib import contextmanager
from typing import Generator

import rich_click as click
from rich.console import Console
from rich.status import Status

CONSOLE = Console(stderr = True)

CONTEXT_SETTINGS = dict(help_option_names = ['-h', '--help'], show_default = True)

@click.group(context_settings = CONTEXT_SETTINGS)
@click.version_option(version = distribution('test-model-thing').version)
def tmt():
    '''test-model-thing command line interface.'''
    pass

# exception handling

invoke = tmt.invoke

@functools.wraps(invoke)
def invoke_wrapper(ctx):
    from tmt.util.validation import ValidationError

    try: return invoke(ctx)
    except click.ClickException: raise
    except click.exceptions.Exit: pass
    except (ValidationError, OSError) as err: raise click.ClickException(str(err)) from err

tmt.invoke = invoke_wrapper

# shortcuts

def command(fn) -> functools.partial:
    return functools.partial(fn, context_settings = CONTEXT_SETTINGS)

def arg_path(folder: bool, writeable: bool = False, exists: bool = False, option: bool = False) -> functools.partial:
    kwargs = {}

    if exists: kwargs['exists'] = True
    if writeable: kwargs['writable'] = True

    if folder: kwargs['file_okay'] = False
    else: kwargs['dir_okay'] = False

    if option: tp = click.option
    else: tp = click.argument

    if exists and writeable: modifier = 'Existing writeable f'
    elif exists: modifier = 'Existing f'
    elif writeable: modifier = 'Writeable f'
    else: modifier = 'F'

    return functools.partial(tp, type = click.Path(
        path_type = Path, **kwargs
    ), help = f'{modifier}{'older' if folder else 'ile'} path')
    
arg_tokenizer = functools.partial(click.argument, type = click.Choice(
    ['huggingface', 'tiktoken']
), help = 'Tokenizer format')

arg_seed = functools.partial(click.argument, 'seed', type = int, help = 'RNG seed')

opt_length = functools.partial(
    click.option, '--length', type = int, default = 8192,
    help = 'Evaluation length, in bytes'
)
opt_steps = functools.partial(
    click.option, '--steps', type = int, default = 10000,
    help = 'Steps'
)

opt_intervals = functools.partial(
    click.option, '--intervals', nargs = 4, type = (int, int, int, int), default = (100, 500, 1000, 500),
    help = 'Intervals for logging, saving, evaluating, and sampling',
    metavar = 'LOG SAVE EVAL SAMPLE'
)
opt_sample = functools.partial(
    click.option, '--sample', nargs = 3, type = (str, int, int), default = ('The ', 11, 256),
    help = 'Sampling prompt, seed, and length',
    metavar = 'PROMPT SEED LENGTH'
)

def opt_data(
    train: bool, eval: bool, dev: bool, cola: bool
) -> functools.partial:
    from tmt.util.validation import format_iterable
    
    globs = {}

    if train: globs['train'] = 'data/train/**'
    if eval: globs['eval'] = 'data/eval/**'
    if dev: globs['dev'] = 'data/dev/**'
    if cola: globs['cola'] = 'data/cola/dev.tsv'

    defaults = tuple(globs.values())

    return functools.partial(
        click.option, '--data', type = str, nargs = len(globs),
        default = defaults if len(globs) > 1 else defaults[0],
        help = f'{len(globs)} dataset glob(s), including: {format_iterable(tuple(globs.keys()))}'
    )

# cli handling

@contextmanager
def pause_status(status: Status) -> Generator[None, None, None]:
    status.stop()

    try: yield
    finally: status.start()

def can_write(path: Path) -> bool:
    if not path.exists(): return True

    else:
        from rich.prompt import Confirm
        return Confirm.ask(f'{'Wipe directory' if path.is_dir() else 'Overwrite file'} [bold]{str(path)}[/bold]?', default = False)