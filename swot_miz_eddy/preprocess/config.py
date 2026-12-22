"""Reading, merging, and validation of the preprocessing recipe and path configuration.

Parameters are split into two layers (see ``swot_miz_eddy/paths.py`` and REPO_LAYOUT_PLAN.md §5.2):

* Recipe: ``swot_miz_eddy/configs/preprocessing.yaml`` (bundled, read-only, contains no paths);
* Paths: by default, the bundled ``swot_miz_eddy/configs/paths.default.yaml`` (all relative to the repository's
  ``data/``); locally, the repository-root ``configs/paths.yaml`` can override it as a whole (not committed), or
  ``SWOTMIZ_*`` environment variables can override individual keys.

This module only reads the configuration and validates it into a plain dict; the actual conversion algorithms live in
:mod:`swot_miz_eddy.preprocess.nc_to_npz_and_tif`, and run orchestration lives in
``scripts/02_L2_nc_to_npz.py``. Importing this module does not read local configuration automatically.
"""
import logging
import os
from pathlib import Path

from swot_miz_eddy import paths as config_paths


DEFAULT_RECIPE_PATH = config_paths.DEFAULT_RECIPE_PATH
# Kept for backwards compatibility: there used to be a single combined config, which logs and docs may still refer to
DEFAULT_CONFIG_PATH = DEFAULT_RECIPE_PATH

# Path keys and recipe keys are validated separately, and after merging the full list is checked for missing keys.
# The old version used try: except ImportError fallbacks for extra_variables /
# expert_variables / tif_band_order / expert_variable_clip / output_marker_dir /
# worker_max_tasks_per_child, silently falling back to defaults when a key name was misspelled;
# here a missing key raises an error immediately.
REQUIRED_PATH_KEYS = config_paths.PATH_KEYS      # input/output/results directories, mask, extent
REQUIRED_RECIPE_KEYS = config_paths.RECIPE_KEYS  # variables, interpolation, band order, process count

REQUIRED_CONFIG_KEYS = (
    'unsmoothed_nc_dir',       # directory containing the Unsmoothed (L2) nc files
    'expert_nc_dir',           # directory containing the Expert nc files
    'mask_path',               # ROI mask (GeoPackage / Shapefile); null means use extent instead
    'download_mask_path',      # simplified mask for download search / quick filtering (unused in this step; provided by the paths layer)
    'extent',                  # [lon_min, lon_max, lat_min, lat_max]; applies when mask_path is null
    'output_npz_dir',          # npz output directory
    'output_tif_dir',          # tif output directory
    'output_marker_dir',       # directory for "no valid data inside mask" markers (json)
    'results_dir',             # results directory for subsequent analyses (unused in this step, but provided by the paths layer)
    'variables',               # variables participating in the valid-value intersection
    'extra_variables',         # additional variables outside the intersection, each retaining its own NaNs
    'expert_variables',        # {variable name: cubic | nearest}
    'expert_variable_clip',    # {variable name: [valid_min, valid_max]}; null means no limit at that bound
    'tif_band_order',          # tif band order; null means variables + derived bands
    'crossover_calibration',   # L2 crossover calibration switch
    'generate_tif',            # whether to generate tif; when false, output only npz
    'cores',                   # number of processes
    'worker_max_tasks_per_child',  # number of files each worker processes before restarting; null means no restart
)


def _config_str(config: dict, key: str, allow_none: bool = False) -> str | None:
    """Get a string configuration value: paths are returned as-is (write Windows paths in YAML single quotes; backslashes are not escaped).

    When allow_none=True, empty values (null or an empty string) return None; for example, an empty mask_path means use extent instead.
    """
    value = config[key]
    if isinstance(value, str):
        value = value.strip()
        if value:
            return value
        if allow_none:
            return None
    elif value is None and allow_none:
        return None
    raise ValueError(f'config key "{key}" must be a non-empty string'
                     f'{"" if not allow_none else " or null"}, got {config[key]!r}')


def _config_str_list(config: dict, key: str, allow_none: bool = False) -> list | None:
    value = config[key]
    if value is None:
        if allow_none:
            return None
        raise ValueError(f'config key "{key}" must be a list of strings, got null')
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f'config key "{key}" must be a list of non-empty strings, got {value!r}')
    return [item.strip() for item in value]


def _config_extent(config: dict, key: str) -> list | None:
    value = config[key]
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f'config key "{key}" must be [lon_min, lon_max, lat_min, lat_max] '
                         f'or null, got {value!r}')
    lon_min, lon_max, lat_min, lat_max = (float(bound) for bound in value)
    if lon_min > lon_max or lat_min > lat_max:
        raise ValueError(f'config key "{key}" bounds must satisfy lon_min <= lon_max and '
                         f'lat_min <= lat_max, got {value!r}')
    return [lon_min, lon_max, lat_min, lat_max]


def _config_expert_variables(config: dict, key: str) -> dict:
    """{variable name: 'cubic' | 'nearest'}; an empty dict (or an empty value) means only the built-in Expert variables are used."""
    value = config[key]
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'config key "{key}" must be a mapping {{variable: method}}, got {value!r}')
    methods = {}
    for name, method in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'config key "{key}": variable name must be a non-empty string, '
                             f'got {name!r}')
        method = str(method).strip().lower()
        if method not in ('cubic', 'nearest', 'nn'):
            raise ValueError(f'config key "{key}": method of "{name}" must be "cubic" or '
                             f'"nearest", got {method!r}')
        methods[name.strip()] = method
    return methods


def _config_clip_ranges(config: dict, key: str) -> dict:
    """{variable name: [valid_min, valid_max]} normalized to {variable name: (low, high)}; None means no limit at that bound."""
    value = config[key]
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'config key "{key}" must be a mapping {{variable: [min, max]}}, '
                         f'got {value!r}')
    ranges = {}
    for name, clip_range in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'config key "{key}": variable name must be a non-empty string, '
                             f'got {name!r}')
        if (not isinstance(clip_range, (list, tuple))) or len(clip_range) != 2:
            raise ValueError(f'config key "{key}": range of "{name}" must be [min, max] '
                             f'(either bound may be null), got {clip_range!r}')
        low = None if clip_range[0] is None else float(clip_range[0])
        high = None if clip_range[1] is None else float(clip_range[1])
        if low is None and high is None:
            raise ValueError(f'config key "{key}": range of "{name}" has no bound')
        if low is not None and high is not None and low > high:
            raise ValueError(f'config key "{key}": range of "{name}" has min {low} > max {high}')
        ranges[name.strip()] = (low, high)
    return ranges


def _config_bool(config: dict, key: str) -> bool:
    value = config[key]
    if not isinstance(value, bool):
        raise ValueError(f'config key "{key}" must be true/false, got {value!r}')
    return value


def _config_int(config: dict, key: str, allow_none: bool = False) -> int | None:
    value = config[key]
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'config key "{key}" must be a positive integer, got {value!r}')
    return value


def load_preprocessing_config_with_sources(config_path: str | os.PathLike | None = None,
                                           paths_path: str | os.PathLike | None = None) -> tuple[dict, dict]:
    """Read and validate the preprocessing configuration, returning both sources so logs can clearly state "which two files were read".

    ``config_path`` is the recipe, defaulting to the bundled ``swot_miz_eddy/configs/preprocessing.yaml``;
    paths default to the local ``configs/paths.yaml`` and fall back to the bundled
    ``swot_miz_eddy/configs/paths.default.yaml`` when absent (see
    :mod:`swot_miz_eddy.paths` for the resolution order and relative-path rules).
    If the recipe already contains path keys (legacy single-file configuration), paths.yaml is not searched, preserving backwards compatibility.

    All keys must be explicitly present in the two files (there are no fallback defaults); the same key appearing in both files raises an error;
    unknown keys only produce a warning, so parameters for other steps can be stored in the same file. Paths remain str, and ranges are normalized into
    (low, high) tuples.
    """
    recipe_path = Path(config_path) if config_path is not None else DEFAULT_RECIPE_PATH
    recipe = config_paths.read_mapping(recipe_path, 'preprocessing recipe')

    if any(key in recipe for key in REQUIRED_PATH_KEYS):
        # Legacy single-file format: paths and recipe are written together
        paths, paths_source = {}, None
        legacy_single_file = True
    else:
        paths, paths_source = config_paths.load_paths(paths_path)
        legacy_single_file = False

    overlap = sorted(set(recipe) & set(paths))
    if overlap:
        raise KeyError(
            f'{overlap} defined in both {recipe_path} and '
            f'{paths_source or "environment"}; keep each key in exactly one place'
        )

    raw = {**paths, **recipe}
    if legacy_single_file:
        # The legacy single file has no results_dir: supply a default under the project root; its relative paths are likewise resolved against the project root.
        raw.setdefault('results_dir', 'data/results')
        raw = config_paths.resolve_path_values(raw)
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in raw]
    if missing:
        raise KeyError(
            f'missing required keys {missing} '
            f'(recipe: {recipe_path}; paths: {paths_source or "environment"})'
        )
    unknown = sorted(set(raw) - set(REQUIRED_CONFIG_KEYS))
    if unknown:
        logging.warning(f'ignoring unknown keys: {unknown}')

    config = {
        'unsmoothed_nc_dir': _config_str(raw, 'unsmoothed_nc_dir'),
        'expert_nc_dir': _config_str(raw, 'expert_nc_dir'),
        'mask_path': _config_str(raw, 'mask_path', allow_none=True),
        'download_mask_path': _config_str(raw, 'download_mask_path', allow_none=True),
        'extent': _config_extent(raw, 'extent'),
        'output_npz_dir': _config_str(raw, 'output_npz_dir'),
        'output_tif_dir': _config_str(raw, 'output_tif_dir'),
        'output_marker_dir': _config_str(raw, 'output_marker_dir'),
        'results_dir': _config_str(raw, 'results_dir'),
        'variables': _config_str_list(raw, 'variables'),
        'extra_variables': _config_str_list(raw, 'extra_variables'),
        'expert_variables': _config_expert_variables(raw, 'expert_variables'),
        'expert_variable_clip': _config_clip_ranges(raw, 'expert_variable_clip'),
        'tif_band_order': _config_str_list(raw, 'tif_band_order', allow_none=True),
        'crossover_calibration': _config_bool(raw, 'crossover_calibration'),
        'generate_tif': _config_bool(raw, 'generate_tif'),
        'cores': _config_int(raw, 'cores'),
        'worker_max_tasks_per_child': _config_int(raw, 'worker_max_tasks_per_child',
                                                  allow_none=True),
    }
    return config, {'recipe': recipe_path, 'paths': paths_source}


def load_preprocessing_config(config_path: str | os.PathLike | None = None,
                              paths_path: str | os.PathLike | None = None) -> dict:
    """Same as :func:`load_preprocessing_config_with_sources`, but returns only the normalized configuration dict."""
    return load_preprocessing_config_with_sources(config_path, paths_path)[0]
