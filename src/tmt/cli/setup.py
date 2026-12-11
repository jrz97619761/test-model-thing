from pathlib import Path

import functools
from contextlib import contextmanager
from typing import Generator

import rich_click as click
from rich.console import Console
from rich.status import Status

CONSOLE = Console(stderr = True)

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

# exception handling

class Interrupted(BaseException):
    '''Carries a KeyboardInterrupt past click, which would turn it into "Aborted!" and exit 1.'''

invoke = tmt.invoke

@functools.wraps(invoke)
def invoke_wrapper(ctx):
    from tmt.util.validation import ValidationError

    try: return invoke(ctx)
    except click.ClickException: raise
    except BrokenPipeError: raise  # click exits quietly when stdout's reader is gone
    except (ValidationError, OSError) as err: raise click.ClickException(str(err)) from err
    except KeyboardInterrupt as err: raise Interrupted() from err

tmt.invoke = invoke_wrapper

def wrap_interrupt(fn):
    def wrapper(*args, **kwargs):
        try: fn(*args, **kwargs)

        except KeyboardInterrupt:
            import sys
            previous_hook = sys.excepthook

            def interrupted(kind, value, traceback) -> None:
                if issubclass(kind, KeyboardInterrupt): print('tmt: interrupted', file = sys.stderr)
                else: previous_hook(kind, value, traceback)

            sys.excepthook = interrupted
            raise

    return wrapper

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

def opt_data(train: bool, eval: bool, dev: bool, cola: bool):
    '''Data options, one flag per data set so each can change on its own.

    Training and sweeps take the train glob as --data, plus --eval-data and --dev-data.
    A command with a single data set takes it as --data.
    '''

    roles = {}

    if train: roles['train'] = ('data/train/**', 'Training document glob')
    if eval: roles['eval'] = ('data/eval/**', 'Held-out evaluation document glob')
    if dev: roles['dev'] = ('data/dev/**', 'Sweep development document glob')
    if cola: roles['cola'] = ('data/cola/dev.tsv', 'CoLA TSV file path')

    flags = {'train': '--data', 'eval': '--eval-data', 'dev': '--dev-data', 'cola': '--data'}
    if len(roles) == 1: flags = dict.fromkeys(roles, '--data')

    def decorate(fn):
        # click lists options in reverse order of application, so apply the last one first
        for role, (default, text) in reversed(roles.items()):
            fn = click.option(
                flags[role], type = str, default = default, help = text,
                metavar = 'PATH' if role == 'cola' else 'GLOB'
            )(fn)

        return fn

    return lambda: decorate

# cli handling

@contextmanager
def pause_status(status: Status) -> Generator[None, None, None]:
    status.stop()

    try: yield
    finally: status.start()

def can_write(path: Path) -> bool:
    if not path.exists(): return True

    else:
        from rich.markup import escape
        from rich.prompt import Confirm

        prompt = f'{'Wipe directory' if path.is_dir() else 'Overwrite file'} [bold]{escape(str(path))}[/bold]?'
        return Confirm.ask(prompt, console = CONSOLE, default = False)