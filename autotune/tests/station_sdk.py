"""Mark tests that use the station SDK's concrete types, even with fake hardware."""
from importlib.util import find_spec

import pytest

MISSING = find_spec("hebbian_rua") is None
REASON = "requires the external Hebbian RUA station SDK"
requires_station = pytest.mark.skipif(MISSING, reason=REASON)


def require_station_module():
    """Skip before importing SDK classes at module scope."""
    if MISSING:
        pytest.skip(REASON, allow_module_level=True)
