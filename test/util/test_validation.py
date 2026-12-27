import pytest

from tmt.util import validation
from tmt.util import files
from tmt.util.errors import TMTError


def test_utf8():
    assert files.encode_text('café', 'prompt') == 'café'.encode('utf-8')
    with pytest.raises(TMTError, match = "'prompt' is not valid UTF-8"): files.encode_text('\udcff', 'prompt')

@pytest.mark.parametrize(('actual', 'missing', 'extra'), [
    ({'a': 1, 'b': 2}, True, False),
    ({}, False, True),
], ids = ['allow-extra', 'allow-missing'])
def test_key_difference_flags(actual, missing, extra):
    validation.key_difference(actual, ['a'], 'map', missing = missing, extra = extra)

def test_keys():
    validation.keys({'a': 1, 'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(TMTError, match = "'map' has missing keys: 'a'"): validation.keys({'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(TMTError, match = "'map' has extra keys: 'c'"): validation.keys({'a': 1, 'c': 3}, ['a'], ['b'], 'map')
