"""Use the collector's numerical libraries for camera-observer replay and deployment."""
from importlib import import_module
from pathlib import Path
import sys


def use_collector_runtime():
    # Transformers and its compatible Hub remain in the project environment.
    # NumPy and SciPy affect subpixel fit results and subsequent contact choices.
    packages=Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()
    sys.path.insert(0,str(packages))
    try:
        versions={}
        for name in ('numpy','scipy','shapely','mujoco','gymnasium','torch'):
            module=import_module(name)
            if not Path(module.__file__).resolve().is_relative_to(packages):
                raise RuntimeError(f'Import the original camera runtime before importing {name}')
            versions[name]=module.__version__
        return versions
    finally:
        sys.path.pop(0)
        if str(packages) not in sys.path:
            sys.path.append(str(packages))
