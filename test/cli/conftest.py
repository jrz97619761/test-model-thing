import pytest

import json, sys
from pathlib import Path

from typing import NamedTuple
from collections.abc import Callable

# invocation

class CLIResult(NamedTuple):
    code: int
    stdout: str
    stderr: str

    @staticmethod
    def include(received: str, expected: str) -> bool: return expected in received

    @staticmethod
    def exclude(received: str, expected: str) -> bool: return expected not in received

    @staticmethod
    def equal(received: str, expected: str) -> bool: return expected == received

    @staticmethod
    def unequal(received: str, expected: str) -> bool: return expected != received

    def check(
        self, expected: CLIResult,
        out_handler: Callable[[str, str], bool] = include,
        err_handler: Callable[[str, str], bool] = include
    ): return all(
        self.code == expected.code,
        out_handler(self.stdout, expected.stdout),
        err_handler(self.stderr, expected.stderr)
    )

@pytest.fixture
def run_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    from click.testing import CliRunner

    # importing cli registers the commands on the group
    from tmt.cli import cli

    monkeypatch.chdir(tmp_path)

    def run(*argv, input = None) -> CLIResult:
        runner = CliRunner()
        try: result = runner.invoke(
            cli.setup.tmt, list(argv), input = input, standalone_mode = False
        )

        except KeyboardInterrupt as e:
            sys.excepthook(type(e), e, e.__traceback__)
            captured = capsys.readouterr()
            return CLIResult(1, captured.out, captured.err)

        if isinstance(result.exception, SystemExit):
            code = result.exception.code
            print(repr(result.exception))
            result.exit_code = code if isinstance(code, int) else (1 if code else 0)

        return CLIResult(result.exit_code, result.stdout, result.stderr)

    return run

@pytest.fixture
def record_calls(monkeypatch):
    def record(module, name, result = None):
        calls = []

        def fake(*args, **kwargs):
            calls.append((args, kwargs))
            return result

        monkeypatch.setattr(module, name, fake)
        return calls

    return record

# output

@pytest.fixture(autouse = True)
def plain_output(monkeypatch):
    from rich.console import Console
    import rich_click.rich_click
    from tmt.cli import setup

    # Subprocesses inherit the plain environment, but rich-click and the shared console read it at import
    for name in ('GITHUB_ACTIONS', 'FORCE_COLOR', 'PY_COLORS'):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(rich_click.rich_click, 'FORCE_TERMINAL', None)
    #monkeypatch.setattr(setup, 'console', Console(stderr = True))

@pytest.fixture
def unwrap():
    # Rich wraps long lines and draws box borders, so compare text with both removed
    def join(text): return ' '.join(text.replace('│', '').split())
    return join

# workspace

@pytest.fixture
def workspace(tmp_path: Path, model_settings) -> Path:
    from tmt.runtime.checkpoint import validate_config
    from tmt.util.configs import group_config

    (tmp_path / 'model.json').write_text(json.dumps(group_config(validate_config(model_settings))))
    (tmp_path / 'grid.json').write_text(json.dumps({'seed': [11, 22]}))
    
    for name, data in (('train', b'abcd'), ('eval', b'efgh'), ('dev', b'ijkl')):
        (tmp_path / f'{name}.bin').write_bytes(data)

    return tmp_path

@pytest.fixture
def data_folders(tmp_path):
    def fill(*roles):
        for role in roles:
            folder = tmp_path / 'data' / role
            folder.mkdir(parents = True, exist_ok = True)
            (folder / 'a').write_bytes(b'abcd')

    return fill

@pytest.fixture
def saved_model(workspace, model_init):
    from tmt.runtime.checkpoint import save

    model = model_init()
    path = workspace / 'model.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    return path
