from __future__ import annotations
from typing import NamedTuple, Any, NoReturn, TYPE_CHECKING, Generator
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tmt.util.base import types, texts
from tmt.util.base.errors import TMTError
from tmt.util import configs

if TYPE_CHECKING: from tmt.model.model import Model

# errors

@contextmanager
def fails(message: str) -> Generator[pytest.ExceptionInfo[TMTError], None, None]:
    '''Expects a TMTError that holds the given text, which a template in texts.py makes.'''
    with pytest.raises(TMTError) as info: yield info
    assert texts.strip_markup(message) in str(info.value)

# cli result

type CLIArgs = tuple[str, ...]

class CLIResult(NamedTuple):
    code: int = 0
    stdout: str = ''
    stderr: str = ''

    def clean(self) -> CLIResult:
        from tmt.util.base.texts import strip_markup
        return CLIResult(self.code, strip_markup(self.stdout), strip_markup(self.stderr))

    @staticmethod
    def include(received: str, expected: str) -> bool: return expected in received

    @staticmethod
    def exclude(received: str, expected: str) -> bool: return expected not in received

    @staticmethod
    def equal(received: str, expected: str) -> bool: return expected == received

    @staticmethod
    def unequal(received: str, expected: str) -> bool: return expected != received

    @staticmethod
    def ignore(received: str, expected: str) -> bool: return True

    @staticmethod
    def exists(received: str, expected: str) -> bool: return bool(received)

    @staticmethod
    def notexists(received: str, expected: str) -> bool: return not bool(received)

    def check(
        self, expected: CLIResult,
        stdout: Callable[[str, str], bool] | None = None,
        stderr: Callable[[str, str], bool] | None = None
    ) -> bool:
        '''Defaults to ```CLIResult.ignore``` for out handler and ```CLIResult.include``` for err handler.'''

        out = self.ignore if stdout is None else stdout
        err = self.include if stderr is None else stderr
        
        return all([
            self.code == expected.code,
            out(self.stdout, expected.stdout),
            err(self.stderr, expected.stderr)
        ])

    def zero(self) -> bool:
        '''Shortcut for ```CLIResult.check(CLIResult(), stderr = CLIResult.ignore).```'''
        return self.check(CLIResult(), stderr = self.ignore)

    def notraceback(self, code: int = 1) -> bool:
        '''Shortcut for ```CLIResult.check(CLIResult(code, stderr = 'Traceback'), stderr = CLIResult.exclude).```'''
        return self.check(CLIResult(code, stderr = 'Traceback'), stderr = self.exclude)

    def error(self, err: str, code: int = 1) -> bool:
        '''Shortcut for ```CLIResult.check(CLIResult(code, stderr = err)).```'''
        return self.check(CLIResult(code, stderr = err))

    def fails(self, message: str) -> bool:
        '''```CLIResult.error``` for a message that a template in texts.py makes.'''
        return self.error(texts.strip_markup(message))
    
type CLIFixture = Callable[..., CLIResult]

# mock workspace

@dataclass(frozen = True)
class MockWorkspace:
    cwd: Path

    def write(self, subpath: types.FilePath, data: str | types.ByteData) -> None:
        if isinstance(data, str): self.get(subpath).write_text(data)
        else: self.get(subpath).write_bytes(data)

    def read(self, subpath: types.FilePath, binary: bool = False) -> str | bytes:
        if binary: return self.get(subpath).read_bytes()
        else: return self.get(subpath).read_text()

    def mkdir(self, subpath: types.FilePath, exist_ok: bool = False) -> None:
        self.get(subpath).mkdir(parents = True, exist_ok = exist_ok)

    def symlink(self, subpath: types.FilePath, link: types.FilePath, dir: bool = True) -> None:
        self.get(subpath).symlink_to(self.cwd / link, target_is_directory = dir)

    def iterdir(self, subpath: types.FilePath = '') -> Generator[Path, None, None]:
        return self.get(subpath).iterdir()

    def iternames(self, subpath: types.FilePath = '') -> set[str]:
        return {path.name for path in self.iterdir(subpath)}

    def rglob(self, pattern: str, subpath: types.FilePath = ''):
        return self.get(subpath).rglob(pattern)

    def resolve(self, subpath: types.FilePath = '') -> Path:
        return self.get(subpath).resolve()

    def unlink(self, subpath: types.FilePath, missing_ok: bool = False) -> None:
        self.get(subpath).unlink(missing_ok = missing_ok)

    def as_uri(self, subpath: types.FilePath = '') -> str:
        return self.get(subpath).as_uri()

    def is_file(self, subpath: types.FilePath) -> bool:
        return self.get(subpath).is_file()

    def is_dir(self, subpath: types.FilePath) -> bool:
        return self.get(subpath).is_dir()

    def is_symlink(self, subpath: types.FilePath) -> bool:
        return self.get(subpath).is_symlink()

    def exists(self, subpath: types.FilePath) -> bool:
        return self.get(subpath).exists()

    def set_cwd(self, subpath: types.FilePath = '') -> MockWorkspace:
        return MockWorkspace(self.get(subpath))

    def get(self, subpath: types.FilePath) -> Path:
        return self.cwd / subpath

    @property
    def config(self) -> str: return 'model.json'

    @property
    def grid(self) -> str: return 'grid.json'

    @property
    def score(self) -> str: return 'score.json'

    @property
    def checkpoint(self) -> str: return 'model.safetensors'

    @property
    def runs(self) -> str: return 'runs'

type MockDataFixture = Callable[..., None]
type MockWorkspaceFactory = Callable[[str], MockWorkspace]

# mock config

@dataclass(frozen = True)
class MockConfig:
    config: configs.Config = field(default_factory = lambda: configs.override(configs.DEFAULT_CONFIG, {
        ('core', 'dim'): 4,
        ('core', 'layers'): 1,
        ('custom', 'tmt0', 'spread'): 4
    }))

    grid: configs.Grid = field(default_factory = lambda: {
        'seed': [11, 22]
    })

    def override(self, overrides: dict[str, Any]) -> MockConfig:
        # settings are named by dotted path, as in error messages: 'core.dim', 'custom.tmt0.spread'
        changes = {tuple(name.split('.')): value for name, value in overrides.items()}
        return MockConfig(configs.override(self.config, changes), self.grid)

    def seeds(self, seeds: list[int]) -> MockConfig:
        return MockConfig(self.config, {**self.grid, 'seed': seeds})

# other things

type ForbidCall = Callable[..., NoReturn]
type CreateModel = Callable[..., Model]
type StubScores = Callable[[Iterable[float]], None]
type SnapshotModel = Callable[[Model], dict[str, Any]]
type AssertSnapshots = Callable[[dict[str, Any], dict[str, Any]], None]

type RecordCall = list[tuple[Any, Any]]
type RecordCallHelper = Callable[[Any, str, Any | None], RecordCall]

type VersionFixture = Callable[[str | None], None]
type StringFixture = Callable[[str], str]