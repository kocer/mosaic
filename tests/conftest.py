"""Pin the astrometry.net index location before any test moves HOME to a temporary directory,
so tests that need the (read-only) index files find them."""
import os

import pytest

from mosaic.core.solver import default_index_dir

os.environ.setdefault("MOSAIC_INDEX_DIR", str(default_index_dir()))


@pytest.fixture(autouse=True)
def _isolated_qsettings(tmp_path):
    """Qt caches the settings location per process, so XDG_CONFIG_HOME alone neither separates
    the tests from each other nor protects the user's own window layout."""
    try:
        from PyQt6 import QtCore
    except ImportError:
        yield
        return
    S = QtCore.QSettings
    S.setPath(S.Format.NativeFormat, S.Scope.UserScope, str(tmp_path / "qsettings"))
    yield
