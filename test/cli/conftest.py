from __future__ import annotations
import pytest

import json, sys
from pathlib import Path
from typing import Any

import helpers.util as helpers

# invocation

@pytest.fixture
def run_cli(
    mock_workspace: helpers.MockWorkspace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> helpers.CLIFixture:
    from click.testing import CliRunner

    # importing cli registers the commands on the group
    from tmt.cli import cli

    monkeypatch.chdir(mock_workspace.cwd)

    def run(*argv, input = None) -> helpers.CLIResult:
        runner = CliRunner()
        try: result = runner.invoke(
            cli.setup.tmt, list(argv), input = input, standalone_mode = False
        )

        except KeyboardInterrupt as e:
            sys.excepthook(type(e), e, e.__traceback__)
            captured = capsys.readouterr()
            return helpers.CLIResult(1, captured.out, captured.err)

        if isinstance(result.exception, SystemExit):
            code = result.exception.code
            result.exit_code = code if isinstance(code, int) else (1 if code else 0)

        return helpers.CLIResult(result.exit_code, result.stdout, result.stderr)

    return run

@pytest.fixture
def record_call_helper(monkeypatch: pytest.MonkeyPatch) -> helpers.RecordCallHelper:
    def record(module: Any, name: str, result: Any | None = None) -> list[tuple[Any, Any]]:
        calls = []

        def fake(*args, **kwargs) -> Any | None:
            calls.append((args, kwargs))
            return result

        monkeypatch.setattr(module, name, fake)
        return calls

    return record

# output

@pytest.fixture(autouse = True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    ### plain output contributed by reyvvon ###
    import rich_click.rich_click

    # subprocesses inherit the plain environment,
    # but rich-click and the shared console read it at import

    for name in ('GITHUB_ACTIONS', 'FORCE_COLOR', 'PY_COLORS', 'TTY_COMPATIBLE'):
        monkeypatch.delenv(name, raising = False)

    monkeypatch.setattr(rich_click.rich_click, 'FORCE_TERMINAL', None)

@pytest.fixture
def no_panel() -> helpers.StringFixture:
    # rich wraps long lines and draws box borders, so compare text with both removed
    
    from tmt.util.base import texts
    def join(text: str) -> str: return texts.unwrap(text.replace('│', ''))

    return join

# workspace

@pytest.fixture
def base_workspace(mock_workspace: helpers.MockWorkspace) -> helpers.MockWorkspace:
    from tmt.runtime.checkpoint import validate_config

    mock = helpers.MockConfig()
    mock_workspace.write(mock_workspace.config, json.dumps(validate_config(mock.config).dump()))
    mock_workspace.write(mock_workspace.grid, json.dumps(mock.grid))

    for subpath, data in (
        ('train.bin', b'abcd'),
        ('eval.bin', b'efgh'),
        ('dev.bin', b'ijkl')
    ): mock_workspace.write(subpath, data)

    return mock_workspace

@pytest.fixture
def mock_data(mock_workspace: helpers.MockWorkspace) -> helpers.MockDataFixture:
    def prepare_data(*roles: str) -> None:
        for role in roles:
            mock_workspace.mkdir(f'data/{role}', exist_ok = True)
            mock_workspace.write(f'data/{role}/a', b'abcd')

    return prepare_data

@pytest.fixture
def checkpoint(
    mock_workspace: helpers.MockWorkspace, model_create: helpers.CreateModel
) -> Path:
    from tmt.runtime.checkpoint import save
    from tmt.model.model import Model

    model: Model = model_create()
    path = mock_workspace.cwd / mock_workspace.checkpoint

    save(path, model, model.config, model.tokenizer.mergelist())
    return path
