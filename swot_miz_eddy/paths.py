"""Configuration discovery: in-package recipe + paths (bundled defaults + local overrides).

Two layers of convention (see REPO_LAYOUT_PLAN.md §5.2):

- **Recipe** ``swot_miz_eddy/configs/preprocessing.yaml``: shipped with the package and contains
  no absolute paths, so its contents are the same on every machine (variable tables,
  interpolation methods, band order, number of processes, ...).
- **Paths**:
  * ``swot_miz_eddy/configs/paths.default.yaml``: default paths shipped with the package, all
    relative to the project root and pointing to ``data/`` in the repository (``data/raw`` for
    downloads, ``data/processed`` for intermediate products, ``data/results`` for results);
  * ``configs/paths.yaml`` (repository root, not tracked): local overrides, which may mix
    absolute paths (e.g. keeping .nc/.npz/.tif files on another drive) and relative paths
    (e.g. ``results_dir: data/results``);
  * ``SWOTMIZ_<KEY>`` environment variables: override individual entries in the file.

Priority for resolving the paths file (high → low):

1. Function argument ``paths_path`` (command-line ``--paths``)
2. File pointed to by the environment variable ``SWOTMIZ_PATHS``
3. ``$CWD/configs/paths.yaml``
4. ``<repository root>/configs/paths.yaml`` (editable / source checkout runs)
5. ``~/.config/swot_miz_eddy/paths.yaml``
6. Bundled default ``swot_miz_eddy/configs/paths.default.yaml``

Base for resolving relative paths (``project_root()``, high → low):

1. Environment variable ``SWOTMIZ_ROOT`` (explicitly specifies the project root)
2. Source checkout root: when ``pyproject.toml`` exists under ``PACKAGE_ROOT`` (the parent directory)
3. Current working directory ``CWD`` (when installed in site-packages and there is no repository root)

Absolute paths are kept as-is (normalized via ``resolve()``). Individual keys in the file can
also be overridden by ``SWOTMIZ_<KEY>``, for example:
``SWOTMIZ_OUTPUT_NPZ_DIR=D:/data/npz``,
``SWOTMIZ_RESULTS_DIR=D:/results``,
``SWOTMIZ_EXTENT=0.5,35,58.5,78``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = PACKAGE_DIR.parent
DEFAULT_RECIPE_PATH = PACKAGE_DIR / 'configs' / 'preprocessing.yaml'
DEFAULT_PATHS_PATH = PACKAGE_DIR / 'configs' / 'paths.default.yaml'

ENV_PATHS_FILE = 'SWOTMIZ_PATHS'
ENV_ROOT = 'SWOTMIZ_ROOT'

#: Keys that depend on the machine or run location and must be provided by the paths layer
PATH_KEYS = (
    'unsmoothed_nc_dir',
    'expert_nc_dir',
    'mask_path',
    'download_mask_path',
    'extent',
    'output_npz_dir',
    'output_tif_dir',
    'output_marker_dir',
    'results_dir',
)

#: Keys in PATH_KEYS that are actual filesystem paths (extent is a longitude/latitude range)
PATH_VALUE_KEYS = tuple(key for key in PATH_KEYS if key != 'extent')

#: Recipe keys shipped with the package
RECIPE_KEYS = (
    'variables',
    'extra_variables',
    'expert_variables',
    'expert_variable_clip',
    'tif_band_order',
    'crossover_calibration',
    'generate_tif',
    'cores',
    'worker_max_tasks_per_child',
)

#: Environment variable name corresponding to each path key
ENV_OVERRIDES = {key: f'SWOTMIZ_{key.upper()}' for key in PATH_KEYS}


def project_root() -> Path:
    """Base directory for relative paths: SWOTMIZ_ROOT > source checkout root > current working directory."""
    env_root = os.environ.get(ENV_ROOT)
    if env_root:
        return Path(env_root).expanduser().resolve()
    if (PACKAGE_ROOT / 'pyproject.toml').is_file():
        return PACKAGE_ROOT
    return Path.cwd()


def candidate_paths_files() -> Iterator[Path]:
    """List candidate paths.yaml locations in priority order (excluding the bundled default, the final fallback)."""
    env_file = os.environ.get(ENV_PATHS_FILE)
    if env_file:
        yield Path(env_file).expanduser()
    yield Path.cwd() / 'configs' / 'paths.yaml'
    yield PACKAGE_ROOT / 'configs' / 'paths.yaml'
    yield Path.home() / '.config' / 'swot_miz_eddy' / 'paths.yaml'


def resolve_paths_file(explicit: str | os.PathLike | None = None) -> Path | None:
    """Locate the paths.yaml actually in use (the highest-priority override file).

    - If ``explicit`` is provided or ``SWOTMIZ_PATHS`` is set but the file does not exist, raise an
      error immediately instead of silently falling back to the defaults (to avoid writing data
      into the repository directory);
    - If neither is provided, return the first candidate file that exists, or ``None`` if none is
      found; the caller then falls back to the bundled default.
    """
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'paths file not found: {path}')
        return path
    env_file = os.environ.get(ENV_PATHS_FILE)
    if env_file:
        path = Path(env_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'{ENV_PATHS_FILE} points to a missing file: {path}')
        return path
    for candidate in candidate_paths_files():
        if candidate.is_file():
            return candidate
    return None


def read_mapping(path: Path, kind: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'{kind} not found: {path}')
    with path.open(encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raise ValueError(f'{kind} is empty: {path}')
    if not isinstance(raw, dict):
        raise ValueError(f'{kind} must be a mapping, got {type(raw).__name__}: {path}')
    return raw


def load_recipe(explicit: str | os.PathLike | None = None) -> tuple[dict, Path]:
    """Read the recipe shipped with the package (read-only); ``explicit`` overrides it for ablation experiments."""
    path = Path(explicit).expanduser() if explicit is not None else DEFAULT_RECIPE_PATH
    return read_mapping(path, 'preprocessing recipe'), path


def _parse_extent_env(value: str) -> list[float] | None:
    text = value.strip()
    if not text or text.lower() in {'none', 'null'}:
        return None
    parts = [item for item in text.replace(';', ',').split(',') if item.strip()]
    if len(parts) != 4:
        raise ValueError(f'{ENV_OVERRIDES["extent"]} must have 4 comma-separated values, got {value!r}')
    return [float(item) for item in parts]


def env_overrides() -> dict:
    """Read SWOTMIZ_<KEY> environment variable overrides."""
    overrides: dict = {}
    for key, env_name in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value is None or value == '':
            continue
        if key == 'extent':
            overrides[key] = _parse_extent_env(value)
        elif key == 'mask_path' and value.strip().lower() in {'none', 'null'}:
            overrides[key] = None
        else:
            overrides[key] = value
    return overrides


def resolve_path_values(mapping: dict, base: Path | None = None) -> dict:
    """Resolve relative paths in mapping to absolute paths relative to ``base`` (default ``project_root()``).

    Only filesystem path keys in PATH_KEYS are processed; ``extent`` and ``None`` are kept as-is.
    Returns a new dict without modifying the input.
    """
    base = base if base is not None else project_root()
    resolved = dict(mapping)
    for key in PATH_VALUE_KEYS:
        value = resolved.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        path = Path(value.strip()).expanduser()
        if not path.is_absolute():
            path = base / path
        resolved[key] = str(path.resolve())
    return resolved


def load_paths(explicit: str | os.PathLike | None = None) -> tuple[dict, Path]:
    """Read the paths configuration, apply environment variable overrides, and return ``(mapping, source)``.

    ``source`` is the file actually read: the local override file, or the bundled default
    ``swot_miz_eddy/configs/paths.default.yaml`` when no override is found. Relative paths have been
    resolved to absolute paths using :func:`project_root`.
    """
    source = resolve_paths_file(explicit)
    if source is None:
        source = DEFAULT_PATHS_PATH
        mapping = read_mapping(source, 'default paths config')
    else:
        mapping = read_mapping(source, 'paths config')

    mapping.update(env_overrides())
    mapping = resolve_path_values(mapping)
    return mapping, source
