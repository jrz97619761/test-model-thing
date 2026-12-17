import pytest

from tmt.util import validation
from tmt.util.validation import ValidationError

def test_utf8():
    assert validation.utf8('café', 'prompt') == 'café'.encode('utf-8')
    with pytest.raises(ValidationError, match = "'prompt' is not valid UTF-8"): validation.utf8('\udcff', 'prompt')

@pytest.mark.parametrize(('actual', 'missing', 'extra'), [
    ({'a': 1, 'b': 2}, True, False),
    ({}, False, True),
], ids = ['allow-extra', 'allow-missing'])
def test_key_difference_flags(actual, missing, extra):
    validation.key_difference(actual, ['a'], 'map', missing = missing, extra = extra)

def test_keys():
    validation.keys({'a': 1, 'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(ValidationError, match = "'map' has missing keys: 'a'"): validation.keys({'b': 2}, ['a'], ['b'], 'map')
    with pytest.raises(ValidationError, match = "'map' has extra keys: 'c'"): validation.keys({'a': 1, 'c': 3}, ['a'], ['b'], 'map')
