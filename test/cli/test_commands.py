import argparse
import shlex

import pytest

@pytest.mark.parametrize(('argv', 'expected'), [
    ('init', {'output': None}),
    ('tokenizer-convert tiktoken source output', {'format': 'tiktoken', 'input': 'source', 'output': 'output'}),
    ('train --seed 11', {'checkpoint': None, 'config': None, 'resume': False, 'run': None, 'bpe': None}),
    ('sweep grid.json output --seed 11', {'grid': 'grid.json', 'output': 'output', 'config': 'model.json', 'dev_data': 'data/dev/**'}),
    ('evaluate model score.json', {'checkpoint': 'model', 'output': 'score.json', 'data': 'data/eval/**', 'max_bytes': 8192, 'windows': ()}),
    ('benchmark model result.json --seed 11', {'output': 'result.json', 'cola_data': 'data/cola/dev.tsv', 'epochs': 1, 'split': 0.5}),
    ('generate model sample.bin X --seed 11', {'output': 'sample.bin', 'prompt': 'X', 'steps': 512, 'temperature': -1.0}),
    ('inspect model', {'checkpoint': 'model'}),
    ('help', {}),
], ids=['init', 'convert', 'train', 'sweep', 'evaluate', 'benchmark', 'generate', 'inspect', 'help'])
def test_parser_command_defaults(argv, expected):
    from tmt.cli import cli

    args = vars(cli.setup().parse_args(shlex.split(argv)))
    assert args['command'] == shlex.split(argv)[0]
    assert {name: args[name] for name in expected} == expected

@pytest.mark.parametrize('argv', [['train'], ['sweep', 'grid.json', 'output']], ids=['train', 'sweep'])
def test_shared_training_arguments(argv):
    from tmt.cli import cli

    parser = cli.setup()
    defaults = vars(parser.parse_args([*argv, '--seed', '11']))
    expected = {
        'data': 'data/train/**', 'eval_data': 'data/eval/**', 'name': 'model',
        'updates': 10000, 'batch': 1, 'max_bytes': 8192, 'log_interval': 100,
        'save_interval': 500, 'eval_interval': 1000, 'sample_interval': 500,
        'sample_prompt': 'The ', 'sample_seed': 11, 'sample_length': 256,
    }
    assert {key: defaults[key] for key in expected} == expected
    options = shlex.split('--seed 22 --data train/* --eval-data eval/* --name custom --updates 3 --batch 4 --max-bytes 8 --log-interval 2 --save-interval 5 --eval-interval 6 --sample-interval 1 --sample-prompt X --sample-seed 33 --sample-length 4')
    args = vars(parser.parse_args([*argv, *options]))
    overrides = {
        'seed': 22, 'data': 'train/*', 'eval_data': 'eval/*', 'name': 'custom',
        'updates': 3, 'batch': 4, 'max_bytes': 8, 'log_interval': 2, 'save_interval': 5,
        'eval_interval': 6, 'sample_interval': 1, 'sample_prompt': 'X',
        'sample_seed': 33, 'sample_length': 4,
    }
    assert {key: args[key] for key in overrides} == overrides

def test_every_command_has_handler_and_manual_section():
    from tmt.cli import cli, commands

    parser = cli.setup()
    subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    names = [command.name for command in commands.COMMANDS]
    assert list(subparsers.choices) == names
    assert set(cli.HANDLERS) == set(names)
    manual = cli.manual()
    for name in names:
        assert subparsers.choices[name].get_default('handler') is cli.HANDLERS[name]
        assert manual.count(f'\n## {name}\n') == 1
