from __future__ import annotations

import json
import math

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from tmt.runtime import report
from tmt.util import files
from tmt.util.base import texts

def stdout() -> Console:
    # piped output is data, so it gets a width no table reaches and nothing is wrapped or cut
    console = Console(soft_wrap = True)
    return console if console.is_terminal else Console(soft_wrap = True, width = 10_000)

def cell(value) -> str:
    if value is None: return '-'
    if isinstance(value, float): return f'{value:.4f}' if math.isfinite(value) else 'nan'
    if isinstance(value, (list, tuple)): return ','.join(map(str, value))
    return str(value)

def columns(runs: list[report.Run]) -> tuple[list[str], list[list[str]]]:
    settings = report.differing(runs)
    held, dev = (report.reference(run.eval for run in runs), report.reference(run.dev for run in runs))

    def score(value: report.Score | None, on: tuple | None) -> str:
        if value is None: return '-'
        return cell(value.bpb) + ('' if value.on == on else ' *')

    header = ['run', 'status', 'step', 'params', 'eval bpb', 'best']
    if dev is not None: header.append('dev bpb')
    header += ['upd/s', *settings]

    rows = []
    for run in runs:
        row = [
            run.name, run.status, cell(run.step), '-' if run.params is None else f'{run.params:,}',
            score(run.eval, held), cell(run.best)
        ]
        if dev is not None: row.append(score(run.dev, dev))
        row += ['-' if run.speed is None else f'{run.speed:.0f}', *(cell(run.settings.get(name)) for name in settings)]

        rows.append([texts.printable(value) for value in row])

    return header, rows

def table(header: list[str], rows: list[list[str]]) -> None:
    view = Table(box = None, pad_edge = False)
    for name in header: view.add_column(escape(name), overflow = 'fold')
    for row in rows: view.add_row(*(escape(value) for value in row))

    stdout().print(view)

def markdown(header: list[str], rows: list[list[str]]) -> None:
    for row in (header, ['---'] * len(header), *rows):
        print(f'| {' | '.join(value.replace('|', '\\|') for value in row)} |')

def record(run: report.Run) -> dict:
    return files.nullify({
        'run': run.name, 'checkpoint': str(run.checkpoint.resolve()), 'status': run.status,
        'step': run.step, 'params': run.params, 'updates_per_sec': run.speed,
        'eval_bpb': run.eval and run.eval.bpb, 'best_bpb': run.best, 'dev_bpb': run.dev and run.dev.bpb,
        'settings': run.settings
    })

def show(runs: list[report.Run], layout: str) -> None:
    if layout == 'json': print(json.dumps([record(run) for run in runs], indent = 4))
    elif layout == 'markdown': markdown(*columns(runs))
    else: table(*columns(runs))

    if layout != 'json' and any(value.endswith(' *') for row in columns(runs)[1] for value in row):
        print('\n* measured on different data from the rest, so it does not compare')
