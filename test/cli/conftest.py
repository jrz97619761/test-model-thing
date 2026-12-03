import json

import pytest

# invocation

@pytest.fixture
def run_cli(tmp_path, monkeypatch, capsys):
    from tmt.cli.cli import main

    monkeypatch.chdir(tmp_path)

    def run(*argv):
        try:
            main(argv)
            code = 0
        except SystemExit as error:
            code = error.code
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run

# workspace

@pytest.fixture
def workspace(tmp_path, model_settings):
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
