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

BARS = '▁▂▃▄▅▆▇█'

def sparkline(values: list[float], width: int = 40) -> str:
    if len(values) > width: values = [values[index * (len(values) - 1) // (width - 1)] for index in range(width)]

    finite = [value for value in values if math.isfinite(value)]
    low, high = (min(finite), max(finite)) if finite else (0.0, 0.0)

    return ''.join(
        '×' if not math.isfinite(value) else BARS[int((value - low) / ((high - low) or 1) * (len(BARS) - 1))]
        for value in values
    )

def columns(runs: list[report.Run], base: report.Run | None = None) -> tuple[list[str], list[list[str]], bool]:
    '''The header and cells of a listing, and whether any score was marked as measured on other data.'''
    grouped = any(len(run.members) > 1 for run in runs)
    settings = report.differing(runs)

    each = report.weighted(runs)

    held = base.eval.on if base and base.eval else report.reference(run.eval for run in each)
    dev = base.dev.on if base and base.dev else report.reference(run.dev for run in each)
    marked = False

    def score(run: report.Run, value: report.Score | None, on: str | None, column: str) -> str:
        nonlocal marked
        if value is None: return '-'

        text = cell(value.bpb)
        if column in run.spread: text += f' ± {run.spread[column]:.4f}'
        if value.on == on: return text

        marked = True
        return text + ' *'

    header = ['run', 'seeds' if grouped else 'status', 'step', 'params', 'eval bpb', 'best']
    if dev is not None: header.append('dev bpb')
    if base is not None: header.append('vs base')
    changed = report.changed_code(runs, base)
    if changed: header.append('code changed')
    header += ['upd/s', *settings]

    rows = []
    for run in runs:
        row = [
            run.name, str(run.seeds) if grouped else run.status, cell(run.step),
            '-' if run.params is None else f'{run.params:,}',
            score(run, run.eval, held, 'bpb'), cell(run.best) + (f' ± {run.spread['best']:.4f}' if 'best' in run.spread else '')
        ]

        if dev is not None: row.append(score(run, run.dev, dev, 'dev'))
        if base is not None:
            comparable = run.eval and base.eval and run.eval.on == base.eval.on
            row.append(f'{run.eval.bpb - base.eval.bpb:+.4f}' if comparable and math.isfinite(run.eval.bpb - base.eval.bpb) else '-')

        if changed: row.append(','.join(changed.get(run.folder, [])) or '-')

        row += ['-' if run.speed is None else f'{run.speed:.0f}', *(cell(run.settings.get(name)) for name in settings)]
        rows.append([texts.printable(value) for value in row])

    return header, rows, marked

def table(header: list[str], rows: list[list[str]]) -> None:
    view = Table(box = None, pad_edge = False)
    for name in header: view.add_column(escape(name), overflow = 'fold')
    for row in rows: view.add_row(*(escape(value) for value in row))

    stdout().print(view)

def markdown(header: list[str], rows: list[list[str]]) -> None:
    for row in (header, ['---'] * len(header), *rows):
        print(f'| {' | '.join(value.replace('|', '\\|') for value in row)} |')

def record(run: report.Run, curve: bool = False, sample: bool = False) -> dict:
    data = {
        'run': run.name, 'checkpoint': str(run.checkpoint.resolve()), 'status': run.status, 'seeds': run.seeds,
        'step': run.step, 'params': run.params, 'updates_per_sec': run.speed,
        'eval_bpb': run.eval and run.eval.bpb, 'best_bpb': run.best, 'dev_bpb': run.dev and run.dev.bpb,
        'spread': run.spread, 'settings': run.settings, 'sources': run.sources
    }

    if curve: data['history'] = report.history(run)
    if sample and (latest := report.latest_sample(run)): data['sample'] = latest[1].decode('utf-8', errors = 'replace')

    return files.nullify(data)

def details(runs: list[report.Run], curve: bool, sample: bool) -> None:
    for run in runs:
        print(f'\n{texts.printable(run.name)}')

        if curve:
            for name, values in report.history(run).items():
                if values: print(f'  {name:4} {sparkline(values)}  {cell(values[0])} -> {cell(values[-1])}')

        if sample and (latest := report.latest_sample(run)):
            step, data = latest
            print(f'  sample at opt step {step}:')
            for line in texts.printable(data.decode('utf-8', errors = 'replace')).split('\n'): print(f'    {line}')

def show(
    runs: list[report.Run], layout: str, base: report.Run | None = None,
    grouped: bool = False, curve: bool = False, sample: bool = False, sort: str = 'run'
) -> None:
    listed = runs

    if grouped:
        listed = report.ordered(report.by_seed(runs), sort)
        if base is not None: base = next((row for row in listed if base.folder in row.members), base)

    if layout == 'json':
        print(json.dumps([record(run, curve, sample) for run in listed], indent = 4))
        return

    header, rows, marked = columns(listed, base)
    (markdown if layout == 'markdown' else table)(header, rows)

    if marked: print('\n* measured on different data from the rest, so it does not compare')

    if curve or sample:
        if layout == 'markdown': print('\n```')
        details(runs, curve, sample)
        if layout == 'markdown': print('```')

def sweep_summary(runs: list[report.Run], best: str | None) -> None:
    '''A sweep's candidates from best to worst dev score, what each setting did on average, and the winner.'''
    ranked = report.ordered(runs, 'dev')
    table(*columns(ranked)[:2])

    for name, means in report.by_setting(ranked):
        values = ', '.join(f'{cell(value)} = {mean:.4f} (n={count})' for value, mean, count in means)
        print(texts.printable(f'By {name}: {values}'))

    print(texts.printable(f'Best: {best}' if best else 'No candidate has a finite dev score.'))

def check_result(result: dict, loaded: str) -> None:
    '''What tmt check found, one line per fact. `loaded` says which files the code came from.'''
    stack = f'{', '.join(result['pattern'])} x{len(result['stack']) // len(result['pattern'])}'
    print(texts.printable(f'stack: {stack}, loss: {result['loss']}    from {loaded}'))

    if params := result.get('params'):
        parts = ', '.join(f'{name} {params[name]:,}' for name in ('encoder', 'blocks', 'decoder'))
        print(f'params  {params['total']:,}  ({parts})')

    if 'updates_per_sec' in result:
        memory = result['peak_memory'] / 2 ** 20
        print(f'speed   about {result['updates_per_sec']:.0f} updates/s, peak memory {memory:.1f} MiB')

    for status, text in result['findings']:
        print(texts.printable(f'{status.upper() if status == 'fail' else status:5} {text}'))

    if similarity := result.get('traces'):
        low = {name: value for name, value in similarity.items() if value < 0.995}
        parts = [f'{name} {value:.2f}' for name, value in sorted(low.items(), key = lambda item: item[1])]
        if len(low) < len(similarity): parts.append(f'{'others' if low else 'all'} 1.00')

        print(f'info  trace vs full BPTT (cosine): {', '.join(parts)}')

def sweep_plan(plan) -> None:
    '''The candidates a sweep would train, and whether each passed its preflight.'''
    def outcome(index: int, error: str | None, warning: str | None) -> str:
        if index in plan.done: return 'done'
        if error: return f'FAIL: {error}'
        return f'WARN: {warning}' if warning else 'ok'

    rows = [
        [str(candidate.index), label, str(candidate.seed), '-' if count is None else f'{count:,}', outcome(candidate.index, error, warning)]
        for candidate, label, count, error, warning in zip(plan.candidates, plan.labels, plan.params, plan.errors, plan.warnings)
    ]
    table(['#', 'settings', 'seed', 'params', 'preflight'], [[texts.printable(value) for value in row] for row in rows])

    if plan.failed: print(f'{len(plan.failed)} of {len(plan.candidates)} candidates failed. Nothing was trained.')
    else: print(f'{len(plan.candidates)} candidates passed. Nothing was trained.')
