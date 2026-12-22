"""Repository, data, run and board locations.

Every location comes from an environment variable with a default, so no code in
this repository holds an absolute path:

- ``REGAIN_ROOT``: repository root (default: the parent of this package).
- ``REGAIN_DATA``: data root (default ``/data/regain_dataset`` on the desktop; board scripts set ``~/regain_dataset``).
- ``REGAIN_RUNS``: run output root (default ``~/regain_runs``).
- ``REGAIN_BOARD``: ssh target of the Jetson Xavier NX, an ~/.ssh/config alias or user@host (default ``xavier``).
- ``REGAIN_BOARD_ROOT``: repository copy on the board (default ``~/REGAIN``).
- ``REGAIN_BOARD_PYTHON`` / ``REGAIN_BOARD_TORCH_PYTHON``: board interpreters.
"""
import os
import platform
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent

BOARD_DEFAULT = 'xavier'
BOARD_ROOT_DEFAULT = '~/REGAIN'
BOARD_PYTHON_DEFAULT = '~/h56_geovins_msckf/runtime/env36/bin/python'
BOARD_TORCH_PYTHON_DEFAULT = '~/h56_geovins_msckf/runtime/sp_lg_py36/bin/python'


def _directory(variable, default):
    value = os.environ.get(variable)
    return Path(value).expanduser() if value else Path(default).expanduser()


def root():
    """Repository root."""
    return _directory('REGAIN_ROOT', str(_PACKAGE.parent)).resolve()


def data():
    """Data root (the REGAIN dataset)."""
    return _directory('REGAIN_DATA', '/data/regain_dataset')


def runs():
    """Run output root."""
    return _directory('REGAIN_RUNS', '~/regain_runs')


def configs():
    """Versioned settings shipped with the repository."""
    return root() / 'configs'


def build():
    """Build outputs for this machine architecture."""
    return root() / 'build' / platform.machine()


def binary(name):
    """A native executable built by ``native/<component>/build.sh``."""
    return build() / 'bin' / name


def data_path(relative):
    """Resolve a path relative to ``REGAIN_DATA``; absolute paths are returned unchanged."""
    path = Path(relative).expanduser()
    return path if path.is_absolute() else data() / path


def config_path(relative):
    """Resolve a path relative to ``configs/``; absolute paths are returned unchanged."""
    path = Path(relative).expanduser()
    return path if path.is_absolute() else configs() / path


def board():
    return os.environ.get('REGAIN_BOARD', BOARD_DEFAULT)


def board_root():
    return os.environ.get('REGAIN_BOARD_ROOT', BOARD_ROOT_DEFAULT)


def board_python():
    return os.environ.get('REGAIN_BOARD_PYTHON', BOARD_PYTHON_DEFAULT)


def board_torch_python():
    return os.environ.get('REGAIN_BOARD_TORCH_PYTHON', BOARD_TORCH_PYTHON_DEFAULT)
