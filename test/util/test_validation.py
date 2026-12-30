from __future__ import annotations
import pytest

from tmt.util import validation
from tmt.util import files
from tmt.util.base.errors import TMTError


def test_utf8():
    assert files.encode_text('café', 'prompt') == 'café'.encode('utf-8')
    with pytest.raises(TMTError, match = "Received invalid UTF8 text: prompt"): files.encode_text('\udcff', 'prompt')

@pytest.mark.parametrize(('actual', 'missing', 'extra'), [
    ({'a': 1, 'b': 2}, True, False),
    ({}, False, True),
], ids = ['allow-extra', 'allow-missing'])
def test_key_difference_flags(actual: dict[str, int], missing: bool, extra: bool):
    validation.key_difference(actual, ['a'], 'map', missing = missing, extra = extra)

def test_keys():
    validation.key_optional({'a': 1, 'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(TMTError, match = "for map, instead of having missing keys 'a'"): validation.key_optional({'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(TMTError, match = "for map, instead of having extra keys 'c'"): validation.key_optional({'a': 1, 'c': 3}, ['a'], ['b'], 'map')
