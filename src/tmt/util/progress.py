from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

class Count(NamedTuple):
    unit: str
    done: int
    total: int

    def __str__(self) -> str: return f'{self.unit} {self.done} / {self.total}'

class Progress(NamedTuple):
    '''How far a long call has got, passed to its progress callback.'''

    phase: str | None = None    # None while the counted work itself advances
    count: Count | None = None
    part: Count | None = None   # progress within the phase, when it counts something else
    run: Count | None = None    # the sweep candidate

    opt_step: int | None = None
    loss: float | None = None
    warning: str | None = None
    note: str | None = None     # a line to keep, such as how much there is to do
    time_left: float | None = None  # of a training time limit, in seconds

type Callback = Callable[[Progress], None]

def ignore(event: Progress) -> None: pass

def tag(callback: Callback, **fields: Any) -> Callback:
    '''A callback that sets fields on each event before passing it on.'''
    return lambda event: callback(event._replace(**fields))
