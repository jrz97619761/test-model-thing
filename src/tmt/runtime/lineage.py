'''The stretches of training behind a checkpoint, oldest first, each with its data identity, its code sources and
the opt step it reached. One that ran to the end of a time limit also holds what was asked of it.'''
from __future__ import annotations

from tmt.runtime import records

from tmt.util import validation
from tmt.util.base import types, errors

from typing import Any, NamedTuple

type Lineage = list[dict[str, Any]]

def lineage_to(lineage: Lineage, opt_step: int) -> Lineage | None:
    '''The training that led to a checkpoint at opt_step, or None when the record stops short of it.'''
    kept, reached = [], 0

    for segment in lineage:
        if reached >= opt_step: break

        # taken part way, as a kept best can be, so what was asked of the segment does not describe it
        if segment['end'] > opt_step: segment = {'data': segment['data'], 'sources': segment['sources'], 'end': opt_step}

        kept.append(segment)
        reached = segment['end']

    return kept if reached == opt_step else None

def extend_lineage(
    lineage: Lineage, data: str, sources: dict[str, str], end: int, asked: dict[str, Any] | None = None
) -> Lineage:
    '''Adds the training that reached `end`. It stays a segment of its own, even on the same data and code as
    the one before it, since a resume starts the data again.'''
    if end == (lineage[-1]['end'] if lineage else 0): return lineage

    segment = {'data': data, 'sources': sources, 'end': end}
    if asked: segment['asked'] = asked

    return [*lineage, segment]

class Inherited(NamedTuple):
    '''What a resume carries forward from the last manifest, None where that does not say.'''
    init_seed: int | None = None
    lineage: Lineage | None = None

def inherited(path: types.FilePath, opt_step: int) -> Inherited:
    if (source := records.settings_source(path)) is None: return Inherited()

    # a damaged manifest must not stop a resume that takes nothing else from it
    try:
        training = records.read_manifest(source)['training']
        seed, lineage = training.get('init_seed'), training.get('lineage')

        validation.Number(seed, 'Seed').valid_seed()
        if lineage is not None: lineage = lineage_to(lineage, opt_step)

    except (errors.TMTError, KeyError, TypeError): return Inherited()

    return Inherited(seed, lineage)
