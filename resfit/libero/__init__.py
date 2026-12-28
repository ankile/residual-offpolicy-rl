import os
import sys
from pathlib import Path

# LIBERO writes its install paths to a config file on first import, by default in the home directory. Keep one per
# Python environment, so that installs on different machines cannot pick up each other's paths. This has to be set
# before anything imports `libero`.
os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path(sys.prefix) / "libero_config"))
