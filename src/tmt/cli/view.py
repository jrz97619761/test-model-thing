from __future__ import annotations

import json
import math

import rich_click as click

from rich.cells import cell_len
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typing import NamedTuple, TYPE_CHECKING

from tmt.runtime import report
from tmt.util import files
from tmt.util.base import texts

if TYPE_CHECKING: from tmt.runtime import sweep  # it loads mlx, which tmt runs does without

def stdout() -> Console:
    # piped output is data, so it gets a width no table reaches and nothing is wrapped or cut
    console = Console(soft_wrap = True)
    return console if console.is_terminal else Console(soft_wrap = True, width = 10_000)

def cell(value) -> str:
    if value is None: return '-'
    if isinstance(value, float):
        if not math.isfinite(value): return 'nan'
        # four places, unless that hides what tells small values apart or writes out every digit of a huge one
        plain = 0.1 <= abs(value) < 1e6 or abs(value) < 0.1 and round(value, 4) == value
        return f'{value:.4f}' if plain else f'{value:g}'
    if isinstance(value, (list, tuple)): return ','.join(map(str, value))
    return str(value)

BARS = '▁▂▃▄▅▆▇█'

def sparkline(values: list[float], width: int = 40) -> str:
    if len(values) > width: values = [values[index * (len(values) - 1) // (width - 1)] for index in range(width)]

    finite = [value for value in values if math.isfinite(value)]
    low, high = (min(finite), max(finite)) if finite else (0.0, 0.0)

    return ''.join(
        '×' if not math.isfinite(value) else BARS[int((value - low) / ((high - low) or 1) * (len(BARS) - 1))]
        for value in values
    )

class Listing(NamedTuple):
    header: list[str]
    rows: list[list[str]]
    marked: bool  # some score was measured on other data than the rest

def columns(runs: list[report.Run], base: report.Run | None = None) -> Listing:
    '''The header and cells of a listing of runs.'''
    grouped = any(len(run.members) > 1 for run in runs)
    settings = report.differing(runs)
    compared = report.compare(runs, base)

    def score(run: report.Run, value: report.Score | None, comparable: bool | None, column: str) -> str:
        if value is None: return '-'

        text = cell(value.bpb)
        if column in run.spread: text += f' ± {run.spread[column]:.4f}'
        return text if comparable else text + ' *'

    dev = any(run.dev for run in runs)
    changed = any(each.code_changed for each in compared.values())

    header = ['run', 'seeds' if grouped else 'status', 'step', 'params', 'eval bpb', 'best']
    if dev: header.append('dev bpb')
    if base is not None: header.append('vs base')
    if changed: header.append('code changed')
    header += ['upd/s', *settings]

    rows = []
    for run in runs:
        against = compared[run.folder]
        row = [
            run.name, str(run.seeds) if grouped else run.status, cell(run.step),
            '-' if run.params is None else f'{run.params:,}',
            score(run, run.eval, against.eval_comparable, 'bpb'),
            score(run, run.best, against.best_comparable, 'best')
        ]

        if dev: row.append(score(run, run.dev, against.dev_comparable, 'dev'))
        if base is not None: row.append('-' if against.vs_base is None else f'{against.vs_base:+.4f}')
        if changed: row.append(','.join(against.code_changed) or '-')

        row += ['-' if run.speed is None else f'{run.speed:.0f}', *(cell(run.settings.get(name)) for name in settings)]
        rows.append([texts.one_line(value) for value in row])

    marked = any(False in (each.eval_comparable, each.best_comparable, each.dev_comparable) for each in compared.values())
    return Listing(header, rows, marked)

# columns that hold lists or sentences, which may wrap at their spaces
WRAPPING = ('settings', 'preflight')
# columns that are moved to a later block first when a table is too wide
LAST = ('params', 'upd/s')

GAP = 2  # between two columns

def total(widths: list[int]) -> int: return sum(widths) + GAP * (len(widths) - 1)

def blocks(widths: list[int], order: list[int], limit: int) -> list[list[int]]:
    '''The columns of each table needed to show them all within limit, each led by the first column.'''
    found = [[0]]

    for index in order[1:]:
        if len(found[-1]) > 1 and total([widths[i] for i in (*found[-1], index)]) > limit: found.append([0])
        found[-1].append(index)

    return found

def table(header: list[str], rows: list[list[str]]) -> None:
    '''A table that never splits a name or a number across lines. A narrow terminal gets it in several parts.'''
    console = stdout()
    columns = list(zip(header, *rows))

    widest = [max(map(cell_len, column)) for column in columns]
    least = [
        max(cell_len(part) for value in column for part in (value.split() if column[0] in WRAPPING else [value]))
        for column in columns
    ]

    # a first column too wide to stand beside any other puts each value on its own line instead
    if len(header) > 1 and total([least[0], max(least[1:])]) > console.width:
        for row in rows:
            console.print(escape(row[0]), highlight = False)
            for name, value in zip(header[1:], row[1:]): console.print(escape(f'  {name}: {value}'), highlight = False)

        return

    order = list(range(len(header)))
    if total(least) > console.width: order.sort(key = lambda index: header[index] in LAST)

    for number, block in enumerate(blocks(least, order, console.width)):
        widths = {index: least[index] for index in block}
        spare = console.width - total(list(widths.values()))

        # what is left goes to the wrapping columns, the least hungry first so that it can get all it wants
        wrapping = sorted((i for i in block if header[i] in WRAPPING), key = lambda i: widest[i] - least[i])
        for done, index in enumerate(wrapping):
            extra = min(widest[index] - least[index], spare // (len(wrapping) - done))
            widths[index] += extra
            spare -= extra

        view = Table(box = None, pad_edge = False)
        for index in block:
            view.add_column(escape(header[index]), width = widths[index], overflow = 'fold', no_wrap = header[index] not in WRAPPING)
        for row in rows: view.add_row(*(escape(row[index]) for index in block))

        if number: console.print()
        console.print(view)

def markdown(header: list[str], rows: list[list[str]]) -> None:
    for row in (header, ['---'] * len(header), *rows):
        click.echo(f'| {' | '.join(value.replace('|', '\\|') for value in row)} |')

def record(run: report.Run, compared: report.Comparison, baseline: bool, curve: bool = False, sample: bool = False) -> dict:
    data = {
        'run': run.name, 'checkpoint': str(run.checkpoint.resolve()), 'status': run.status, 'seeds': run.seeds,
        'step': run.step, 'params': run.params, 'updates_per_sec': run.speed,
        'eval_bpb': run.eval and run.eval.bpb, 'best_bpb': run.best and run.best.bpb, 'dev_bpb': run.dev and run.dev.bpb,
        'spread': run.spread, 'settings': run.settings, 'sources': run.sources,
        'baseline': baseline, **compared._asdict()
    }

    if curve: data['history'] = run.history
    if sample and run.sample: data['sample'] = run.sample.path.read_bytes().decode('utf-8', errors = 'replace')

    return files.nullify(data)

def details(runs: list[report.Run], curve: bool, sample: bool) -> None:
    for run in runs:
        click.echo(f'\n{texts.one_line(run.name)}')

        if curve:
            for name, values in run.history.items():
                if values: click.echo(f'  {name:4} {sparkline(values)}  {cell(values[0])} -> {cell(values[-1])}')

        if sample and run.sample:
            click.echo(f'  sample at opt step {run.sample.opt_step}:')
            text = run.sample.path.read_bytes().decode('utf-8', errors = 'replace')
            for line in texts.printable(text).split('\n'): click.echo(f'    {line}')

def show(
    runs: list[report.Run], layout: str, base: report.Run | None = None,
    grouped: bool = False, curve: bool = False, sample: bool = False, sort: str = 'run'
) -> None:
    listed = runs

    if grouped:
        listed = report.by_seed(runs)
        if base is not None: base = next((row for row in listed if base.folder in row.members), base)
        listed = report.ordered(listed, sort, base)

    if layout == 'json':
        compared = report.compare(listed, base)
        click.echo(json.dumps([record(run, compared[run.folder], run is base, curve, sample) for run in listed], indent = 4))
        return

    listing = columns(listed, base)
    (markdown if layout == 'markdown' else table)(listing.header, listing.rows)

    if listing.marked: click.echo('\n* measured on different data from the rest, so it does not compare')

    if curve or sample:
        if layout == 'markdown': click.echo('\n```')
        details(runs, curve, sample)
        if layout == 'markdown': click.echo('```')

def sweep_summary(runs: list[report.Run], best: str | None) -> None:
    '''A sweep's candidates from best to worst dev score, what each setting did on average, and the winner.'''
    ranked = report.ordered(runs, 'dev')
    listing = columns(ranked)
    table(listing.header, listing.rows)

    # echo flushes, so that these stay ahead of an error printed to stderr after them
    for setting in report.by_setting(ranked):
        values = ', '.join(f'{cell(each.value)} = {each.dev:.4f} (n={each.count})' for each in setting.values)
        click.echo(texts.printable(f'By {setting.name}: {values}'))

    click.echo(texts.one_line(f'Best: {best}' if best else 'No candidate has a finite dev score.'))

def check_result(result: dict, loaded: str) -> None:
    '''What tmt check found, one line per fact. `loaded` says which files the code came from.'''
    stack = f'{', '.join(result['pattern'])} x{len(result['stack']) // len(result['pattern'])}'
    click.echo(texts.printable(f'stack: {stack}, loss: {result['loss']}    from {loaded}'))

    if params := result.get('params'):
        parts = ', '.join(f'{name} {params[name]:,}' for name in ('encoder', 'blocks', 'decoder'))
        click.echo(f'params  {params['total']:,}  ({parts})')

    if 'updates_per_sec' in result:
        memory = result['peak_memory'] / 2 ** 20
        click.echo(f'speed   about {result['updates_per_sec']:.0f} updates/s, peak memory {memory:.1f} MiB')

    for status, text in result['findings']:
        click.echo(texts.printable(f'{status.upper() if status == 'fail' else status:5} {text}'))

    if similarity := result.get('traces'):
        low = {name: value for name, value in similarity.items() if value < 0.995}
        parts = [f'{name} {value:.2f}' for name, value in sorted(low.items(), key = lambda item: item[1])]
        if len(low) < len(similarity): parts.append(f'{'others' if low else 'all'} 1.00')

        click.echo(f'info  trace vs full BPTT (cosine): {', '.join(parts)}')

def sweep_plan(plan: sweep.SweepPlan) -> None:
    '''The candidates a sweep would train, and whether each passed its preflight.'''
    def outcome(candidate: sweep.SweepCandidate) -> str:
        if candidate.index in plan.done: return 'done'
        if candidate.error: return f'FAIL: {candidate.error}'
        return f'WARN: {candidate.warning}' if candidate.warning else 'ok'

    rows = [
        [str(each.index), each.label, str(each.seed), '-' if each.params is None else f'{each.params:,}', outcome(each)]
        for each in plan.candidates
    ]
    table(['#', 'settings', 'seed', 'params', 'preflight'], [[texts.one_line(value) for value in row] for row in rows])

    if plan.failed: click.echo(f'{len(plan.failed)} of {len(plan.candidates)} candidates failed. Nothing was trained.')
    else:
        passed = texts.counted(len(plan.candidates), 'candidate')
        click.echo(f'{passed} passed, {plan.steps_to_train} training steps to run. Nothing was trained.')
