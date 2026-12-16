"""Pin the astrometry.net index location before any test moves HOME to a temporary directory,
so tests that need the (read-only) index files find them."""
import os

from mosaic.core.solver import default_index_dir

os.environ.setdefault("MOSAIC_INDEX_DIR", str(default_index_dir()))
