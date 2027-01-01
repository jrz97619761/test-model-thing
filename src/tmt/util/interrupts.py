'''The signals that ask tmt to stop: Ctrl-C, kill and a closed terminal, where the platform has them.'''
from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Any, Callable, Generator

SIGNALS = tuple(getattr(signal, name) for name in ('SIGINT', 'SIGTERM', 'SIGHUP') if hasattr(signal, name))

def raise_on_termination() -> None:
    '''Makes kill and a closed terminal raise KeyboardInterrupt as Ctrl-C does, so that cleanup runs.'''
    for signum in SIGNALS:
        if signal.getsignal(signum) is signal.SIG_DFL: signal.signal(signum, signal.default_int_handler)

def install(handler: Callable[..., None]) -> dict[int, Any]:
    '''Sends the signals to handler and returns what restore needs. Only the main thread can do that.'''
    previous: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread(): return previous

    for signum in SIGNALS:
        old = signal.getsignal(signum)

        # nohup ignores a closed terminal, which has to stay that way
        if old is None or (old is signal.SIG_IGN and signum.name == 'SIGHUP'): continue

        previous[signum] = old
        signal.signal(signum, handler)

    return previous

def restore(previous: dict[int, Any]) -> None:
    for signum, handler in previous.items(): signal.signal(signum, handler)

@contextmanager
def held() -> Generator[None, None, None]:
    '''Delivers a signal that arrives within the block only after it. mlx swallows one that arrives while it
    loads, or fails to load, so a command imports what needs it within such a block.'''
    if not hasattr(signal, 'pthread_sigmask'):
        yield
        return

    mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
    try: yield
    finally: signal.pthread_sigmask(signal.SIG_SETMASK, mask)
