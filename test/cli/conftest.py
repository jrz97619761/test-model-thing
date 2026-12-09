import pytest

import json
from pathlib import Path

# invocation

@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    from click.testing import CliRunner
    # Importing cli is what registers the commands on the group.
    from tmt.cli import cli

    monkeypatch.chdir(tmp_path)

    def run(*argv, input = None):
        runner = CliRunner()
        result = runner.invoke(cli.setup.tmt, list(argv), input = input)

        return result.exit_code, result.output, result.stderr

    return run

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
def saved_model(workspace, model_init):
    from tmt.runtime.checkpoint import save

    model = model_init()
    path = workspace / 'model.safetensors'
    save(path, model, model.config, model.tokenizer.mergelist())
    return path
