"""Command-line entry point for SWOT L2 Unsmoothed nc -> npz (optionally also tif).

This module only handles run orchestration: reading the recipe/path configuration, logging,
enumerating inputs and pairing Expert files, checking whether local products are complete,
writing no-valid-data markers, single-process/process-pool execution, and file-level summaries.
The actual array extraction, preprocessing, Expert interpolation, and npz/tif writing live in
:mod:`swot_miz_eddy.preprocess.nc_to_npz_and_tif`.

Usage (from the repository root)::

    python scripts/02_L2_nc_to_npz.py
    python scripts/02_L2_nc_to_npz.py --no-tif
    python scripts/02_L2_nc_to_npz.py --recipe path/to/preprocessing.yaml --paths path/to/paths.yaml

Whether to generate tif is controlled by the recipe key ``generate_tif`` (bool), and can also be
overridden for this run with ``--tif`` / ``--no-tif``. When disabled, no tif is written, the tif output
directory is not created, and local tif files are not checked.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import xarray as xr
from tqdm import tqdm

from swot_miz_eddy.common.geo_utils import get_extent
from swot_miz_eddy.common.swot_filename import get_swot_filename_info
from swot_miz_eddy.common.utils import initial_logging_formatter, init_worker_logger, save_log
from swot_miz_eddy.preprocess.config import load_preprocessing_config_with_sources
from swot_miz_eddy.preprocess.nc_to_npz_and_tif import (
    NO_VALID_DATA_ERRORS,
    PreprocessOptions,
    build_expert_interpolator,
    extract_and_preprocess,
    resolve_npz_variables,
    write_npz,
    write_tif,
)


# ---------------------------------------------------------------------------
# Module-level caches (maintained separately by each worker process)
# ---------------------------------------------------------------------------
_expert_filename_index_cache: dict = {}


# ---------------------------------------------------------------------------
# Local output checks (done only in the outer orchestration; the core writers always write)
# ---------------------------------------------------------------------------
def get_group_output_paths(nc_basename: str, group_name: str | None,
                           output_npz_dir, output_tif_dir) -> tuple[str, str]:
    """Output npz / tif paths for one nc file and group (group is None for L3)."""
    stem = nc_basename.replace('.nc', '')
    suffix = f'_{group_name}' if group_name else ''
    return (os.path.join(output_npz_dir, f'{stem}{suffix}.npz'),
            os.path.join(output_tif_dir, f'{stem}{suffix}.tif'))


def group_output_exists(nc_basename: str, group_name: str | None,
                        output_npz_dir, output_tif_dir, generate_tif: bool) -> bool:
    """Check whether the outputs for this group are already complete.

    When generate_tif=False, only the npz must exist; local tif files are not checked at all.
    """
    output_npz_path, output_tif_path = get_group_output_paths(
        nc_basename, group_name, output_npz_dir, output_tif_dir)
    if not os.path.exists(output_npz_path):
        return False
    return (not generate_tif) or os.path.exists(output_tif_path)


def check_output_files_existence(nc_basename, output_npz_dir, output_tif_dir, groups,
                                 generate_tif: bool = True):
    """Check whether all groups of an nc file already have outputs.

    When generate_tif=False, only the npz must exist; local tif files are not checked.
    """
    data_level = get_swot_filename_info(nc_basename)['data_level']
    if data_level == 2:
        return all(group_output_exists(nc_basename, group_name, output_npz_dir,
                                       output_tif_dir, generate_tif)
                   for group_name in groups)
    if data_level == 3:
        # TODO: L3 Data support
        if group_output_exists(nc_basename, None, output_npz_dir, output_tif_dir, generate_tif):
            return True
        raise RuntimeWarning('L3 data is not supported yet')
    return False


# ---------------------------------------------------------------------------
# Input pairing: index Expert files by filename
# ---------------------------------------------------------------------------
def find_associated_expert_filename(unsmoothed_filename, expert_filenames: Sequence[str]) -> str | None:
    unsmoothed_file_info = get_swot_filename_info(unsmoothed_filename)
    data_level = unsmoothed_file_info['data_level']
    cycle_id = unsmoothed_file_info['cycle_id']
    pass_id = unsmoothed_file_info['pass_id']
    start_date = unsmoothed_file_info['start_date']
    need_suffix = f'SWOT_L{data_level}_LR_SSH_Expert_{cycle_id}_{pass_id}_{start_date}'
    for i, item in enumerate(expert_filenames):
        if item.startswith(need_suffix):
            return item
    return None


def get_expert_filename_index(expert_nc_dir) -> dict:
    """Cache the expert filename index per directory: {(level, cycle, pass, start_date): filename}.

    Each worker process scans the directory only once. If multiple entries match the same track, the first match in the directory is kept.
    """
    cache_key = str(expert_nc_dir)
    index = _expert_filename_index_cache.get(cache_key)
    if index is None:
        index = {}
        for name in os.listdir(expert_nc_dir):
            if not name.endswith('.nc'):
                continue
            try:
                file_info = get_swot_filename_info(name)
            except RuntimeError:
                continue
            index.setdefault((file_info['data_level'], file_info['cycle_id'],
                              file_info['pass_id'], file_info['start_date']), name)
        _expert_filename_index_cache[cache_key] = index
        logging.info(f'indexed {len(index)} expert files in {expert_nc_dir}')
    return index


def find_associated_expert_filename_cached(unsmoothed_filename, expert_nc_dir) -> str | None:
    """Find the corresponding expert file using the cached index (replaces os.listdir + linear scan)."""
    file_info = get_swot_filename_info(unsmoothed_filename)
    file_key = (file_info['data_level'], file_info['cycle_id'],
                file_info['pass_id'], file_info['start_date'])
    return get_expert_filename_index(expert_nc_dir).get(file_key)


# ---------------------------------------------------------------------------
# Local product state: "no valid data inside mask" markers
# ---------------------------------------------------------------------------
def get_no_valid_data_marker_path(output_marker_dir, nc_basename: str,
                                  group_name: str | None = None) -> Path:
    """Marker file path: <output_marker_dir>/<nc name>[_<group>].no_valid_data.json."""
    stem = Path(nc_basename).stem
    if group_name:
        stem = f'{stem}_{group_name}'
    return Path(output_marker_dir) / f'{stem}.no_valid_data.json'


def build_no_valid_data_signature(input_nc_path, group_name, data_level, mask_gpkg_path,
                                  extent, options: PreprocessOptions) -> dict:
    """Signature recorded in the marker file: any change to the input file, mask, extent, variables, etc. invalidates the marker."""
    signature = {
        'nc_file': os.path.basename(input_nc_path),
        'nc_size': int(os.path.getsize(input_nc_path)),
        'nc_mtime': round(os.path.getmtime(input_nc_path), 3),
        'group': group_name,
        'data_level': int(data_level),
        'mask_path': str(mask_gpkg_path) if mask_gpkg_path is not None else None,
        'extent': [float(value) for value in extent] if extent is not None else None,
        'variables': [str(variable) for variable in options.variables],
        'extra_variables': [str(variable) for variable in options.extra_variables],
        'expert_variables': {str(name): str(method)
                             for name, method in (options.expert_variables or {}).items()},
        'crossover_calibration': bool(options.crossover_calibration),
    }
    if mask_gpkg_path is not None and os.path.exists(mask_gpkg_path):
        signature['mask_size'] = int(os.path.getsize(mask_gpkg_path))
        signature['mask_mtime'] = round(os.path.getmtime(mask_gpkg_path), 3)
    return signature


def no_valid_data_marker_is_valid(output_marker_dir, input_nc_path, nc_basename, group_name,
                                  data_level, mask_gpkg_path, extent,
                                  options: PreprocessOptions) -> bool:
    """Check whether an existing marker is still valid for the current input and configuration; if not, delete it and return False."""
    marker_path = get_no_valid_data_marker_path(output_marker_dir, nc_basename, group_name)
    if not marker_path.exists():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding='utf8'))
    except Exception:
        logging.warning(f'unreadable marker {marker_path}, will reprocess')
        marker_path.unlink(missing_ok=True)
        return False
    signature = build_no_valid_data_signature(input_nc_path, group_name, data_level,
                                              mask_gpkg_path, extent, options)
    if any(marker.get(key) != value for key, value in signature.items()):
        logging.info(f'marker {marker_path.name} no longer matches current input/config, reprocess')
        marker_path.unlink(missing_ok=True)
        return False
    return True


def write_no_valid_data_marker(output_marker_dir, input_nc_path, nc_basename, group_name,
                               reason, data_level, mask_gpkg_path, extent,
                               options: PreprocessOptions):
    """Write a "no valid data inside mask" marker (atomic write) to avoid reprocessing the same group on every run."""
    marker_path = get_no_valid_data_marker_path(output_marker_dir, nc_basename, group_name)
    marker = build_no_valid_data_signature(input_nc_path, group_name, data_level,
                                           mask_gpkg_path, extent, options)
    marker['reason'] = reason
    marker['created_at'] = datetime.now().isoformat(timespec='seconds')
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = marker_path.with_suffix('.json.tmp')
        temp_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding='utf8')
        os.replace(temp_path, marker_path)
        logging.info(f'no valid data ({reason}), wrote marker {marker_path}')
    except Exception as e:
        logging.warning(f'failed to write marker {marker_path}: {e}')


# ---------------------------------------------------------------------------
# File-level summary
# ---------------------------------------------------------------------------
def log_file_summary(nc_basename: str, processed_groups: Sequence, elapsed_seconds: float,
                     npz_dir, tif_dir, generate_tif: bool = True):
    """Log a one-line summary after each file is processed: which groups were processed, elapsed time, and output sizes.

    This makes throughput and output sizes directly measurable from the logs, without digging through multiple log lines per file.
    Note that this uses the output directories actually passed by the caller, not the default directories in the config.
    When generate_tif=False, tif existence is not checked, and only npz sizes are included in the summary.
    """
    stem = Path(nc_basename).stem
    details = []
    total_npz_mb = total_tif_mb = 0.0
    for group_name in processed_groups:
        npz_path, tif_path = get_group_output_paths(nc_basename, group_name, npz_dir, tif_dir)
        npz_mb = Path(npz_path).stat().st_size / 1e6 if Path(npz_path).exists() else 0.0
        total_npz_mb += npz_mb
        if not generate_tif:
            details.append(f'{group_name or "file"}(npz {npz_mb:.1f} MB, tif disabled)')
            continue
        tif_mb = Path(tif_path).stat().st_size / 1e6 if Path(tif_path).exists() else 0.0
        total_tif_mb += tif_mb
        details.append(f'{group_name or "file"}(npz {npz_mb:.1f} MB, tif {tif_mb:.1f} MB)')
    if generate_tif:
        total_text = f'npz {total_npz_mb:.1f} MB + tif {total_tif_mb:.1f} MB = {total_npz_mb + total_tif_mb:.1f} MB'
    else:
        total_text = f'npz {total_npz_mb:.1f} MB (tif disabled)'
    logging.info(f'[summary] {nc_basename}: {len(processed_groups)} group(s) done in '
                 f'{elapsed_seconds:.1f}s, {total_text}  |  ' + ', '.join(details))


# ---------------------------------------------------------------------------
# Single-file processing / process-pool worker
# ---------------------------------------------------------------------------
def process_nc_to_npz_and_tif(input_nc_path, output_npz_dir, output_tif_dir, output_marker_dir,
                              associated_expert_nc_path,
                              mask_gpkg_path: str | None,
                              options: PreprocessOptions,
                              extent: Sequence | None = None,
                              groups: Sequence | None = ('left', 'right'),
                              generate_tif: bool = True,
                              tif_band_order: Sequence | None = None):
    """Process all pending groups of one Unsmoothed nc file: check/skip, extract, write npz, and optionally write tif.

    When generate_tif=False, no tif is written and local tif existence is not checked; an existing npz is treated as completion of that group.
    """
    if not isinstance(generate_tif, bool):
        raise TypeError(f'generate_tif must be a bool, got {generate_tif!r}')
    nc_basename = os.path.basename(input_nc_path)
    processing_start = time.perf_counter()
    processed_groups = []
    try:
        logging.info(f"input nc file: {nc_basename}")
        data_level = get_swot_filename_info(nc_basename)['data_level']
        # ROI bbox: clip expert source points to near the ROI (B1). Prefer the mask; use extent otherwise.
        expert_source_extent = get_extent(mask_gpkg_path) if mask_gpkg_path is not None else extent
        if data_level == 2:
            pending_groups = []
            for group_name in groups:
                if group_output_exists(nc_basename, group_name, output_npz_dir,
                                       output_tif_dir, generate_tif):
                    logging.info(f'output {"npz" if not generate_tif else "npz and tif"} for '
                                 f'"{group_name}" group of {nc_basename} exists, skip')
                    continue
                if no_valid_data_marker_is_valid(output_marker_dir, input_nc_path, nc_basename,
                                                 group_name, data_level, mask_gpkg_path, extent,
                                                 options):
                    logging.info(f'marker says no valid data in mask for "{group_name}" group of '
                                 f'{nc_basename}, skip')
                    continue
                pending_groups.append(group_name)
            if not pending_groups:
                return
            # Open/read the Expert file only once; the interpolator (including Delaunay) is shared by left/right (B2/B4)
            with xr.open_dataset(associated_expert_nc_path, engine='h5netcdf') as expert_dataset:
                expert_interpolator = build_expert_interpolator(
                    expert_dataset, expert_source_extent, options.expert_variables)
                for group_name in pending_groups:
                    output_npz_path, output_tif_path = get_group_output_paths(
                        nc_basename, group_name, output_npz_dir, output_tif_dir)
                    with xr.open_dataset(input_nc_path, engine='h5netcdf',
                                         group=group_name) as unsmoothed_dataset:
                        prepared = extract_and_preprocess(unsmoothed_dataset, expert_interpolator,
                                                          data_level, mask_gpkg_path, options,
                                                          extent)

                    if isinstance(prepared, str):
                        error_message = prepared
                        logging.info(f'{error_message} for "{group_name}" group of {nc_basename}')
                        if error_message in NO_VALID_DATA_ERRORS:
                            write_no_valid_data_marker(output_marker_dir, input_nc_path,
                                                       nc_basename, group_name, error_message,
                                                       data_level, mask_gpkg_path, extent, options)
                    else:
                        # On resuming, the npz may already exist while only the tif is missing: keep the existing npz and write only the missing tif.
                        if not os.path.exists(output_npz_path):
                            write_npz(prepared, output_npz_path, data_level)
                        if generate_tif:
                            write_tif(prepared, output_tif_path, options.variables, tif_band_order)
                        processed_groups.append(group_name)
        elif data_level == 3:
            # TODO: L3 product not support yet
            pass

    except Exception as e:
        logging.info(f"Error reading NetCDF file: {e}")
        import traceback
        traceback.print_exc()
        return
    finally:
        # Log a one-line summary after each file (D: makes elapsed time and output sizes easy to aggregate from logs)
        if processed_groups:
            log_file_summary(nc_basename, processed_groups, time.perf_counter() - processing_start,
                             output_npz_dir, output_tif_dir, generate_tif=generate_tif)


def process_nc_to_npz_and_tif_partial(input_root_path, output_npz_dir, output_tif_dir,
                                      output_marker_dir, expert_nc_dir, mask_gpkg_path,
                                      extent, groups, options: PreprocessOptions,
                                      generate_tif, tif_band_order, item):
    """Process-pool worker: locate the input file and its paired Expert file by filename, then hand off to single-file orchestration."""
    input_nc_path = os.path.join(input_root_path, item)
    associated_expert_nc_filename = find_associated_expert_filename_cached(item, expert_nc_dir)
    if associated_expert_nc_filename is None:
        print(f'associated expert file of {item} does not exist')
        return
    associated_expert_nc_path = Path(expert_nc_dir) / Path(associated_expert_nc_filename)

    process_nc_to_npz_and_tif(input_nc_path, output_npz_dir, output_tif_dir, output_marker_dir,
                              associated_expert_nc_path, mask_gpkg_path, options,
                              extent=extent, groups=groups, generate_tif=generate_tif,
                              tif_band_order=tif_band_order)


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Batch preprocessing of SWOT L2 Unsmoothed nc -> npz (optionally tif)')
    parser.add_argument('--recipe', default=None,
                        help='Preprocessing recipe YAML; defaults to the bundled swot_miz_eddy/configs/preprocessing.yaml')
    parser.add_argument('--paths', default=None,
                        help='Local paths YAML; by default, searched using the priority order in swot_miz_eddy.paths')
    parser.add_argument('--tif', dest='generate_tif', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Whether to generate tif for this run (overrides generate_tif in the recipe); '
                             'with --no-tif, only npz is written and local tif files are not checked')
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    initial_logging_formatter()
    config, sources = load_preprocessing_config_with_sources(args.recipe, args.paths)
    if args.generate_tif is not None:
        config['generate_tif'] = args.generate_tif

    unsmoothed_nc_dir = config['unsmoothed_nc_dir']
    expert_nc_dir = config['expert_nc_dir']
    mask_path = config['mask_path']
    extent = config['extent']
    output_npz_dir = config['output_npz_dir']
    output_tif_dir = config['output_tif_dir']
    output_marker_dir = config['output_marker_dir']
    generate_tif = config['generate_tif']
    tif_band_order = config['tif_band_order']
    cores = config['cores']
    worker_max_tasks_per_child = config['worker_max_tasks_per_child']
    options = PreprocessOptions(
        variables=config['variables'],
        extra_variables=config['extra_variables'],
        expert_variables=config['expert_variables'],
        expert_variable_clip=config['expert_variable_clip'],
        crossover_calibration=config['crossover_calibration'],
    )

    logging.info(f'Recipe: {sources["recipe"]}')
    logging.info(f'Paths : {sources["paths"] or "environment variables"}')
    logging.info(f'generate_tif: {generate_tif}')
    if mask_path is None and extent is None:
        # When both mask and extent are None, extract_and_preprocess raises
        # RuntimeError('no mask or extent provided') on every file; fail early here.
        raise SystemExit('paths config needs either mask_path or extent')
    # variables must contain sig0* / ssha* / ssha*_qual (fixed npz keys), otherwise every file will
    # raise RuntimeError in extract_and_preprocess and then be skipped silently.
    resolve_npz_variables(options.variables)

    Path(output_npz_dir).mkdir(parents=True, exist_ok=True)
    # When tif is disabled, do not create or check the tif output directory.
    if generate_tif:
        Path(output_tif_dir).mkdir(parents=True, exist_ok=True)
    Path(output_marker_dir).mkdir(parents=True, exist_ok=True)

    time_begin = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())

    # save log
    log_file_path = Path(output_npz_dir) / Path(f'{time_begin}.log')
    save_log(log_file_path)
    logging.info(f'Output dir: {output_npz_dir}')
    logging.info(f'Start time: {time_begin}')

    nc_file_list = [item.name for item in Path(unsmoothed_nc_dir).iterdir() if
                    item.suffix == '.nc'
                    and not check_output_files_existence(item.name, output_npz_dir, output_tif_dir,
                                                         groups=['left', 'right'],
                                                         generate_tif=generate_tif)]
    logging.info(f'{len(nc_file_list) = }')

    if cores > 1:
        init_worker_logger_partial = partial(init_worker_logger, log_file_path)
        groups = ['left', 'right']
        logging.info(f'Pool: processes={cores}, maxtasksperchild={worker_max_tasks_per_child}')
        # maxtasksperchild: restart each worker after it processes a number of files, avoiding fragmented-memory buildup on long runs over thousands of files.
        with Pool(processes=cores, initializer=init_worker_logger_partial,
                  maxtasksperchild=worker_max_tasks_per_child) as pool:
            func = partial(
                process_nc_to_npz_and_tif_partial,
                unsmoothed_nc_dir, output_npz_dir, output_tif_dir, output_marker_dir,
                expert_nc_dir, mask_path, extent, groups, options, generate_tif,
                tif_band_order,
            )
            results = []
            for result in tqdm(pool.imap_unordered(func, nc_file_list), total=len(nc_file_list)):
                results.append(result)
    elif cores == 1:
        init_worker_logger(log_file_path)
        for item in tqdm(nc_file_list):
            input_nc_path = os.path.join(unsmoothed_nc_dir, item)
            associated_expert_nc_filename = find_associated_expert_filename_cached(item, expert_nc_dir)
            if associated_expert_nc_filename is None:
                print(f'associated expert file of {item} does not exist')
                continue
            associated_expert_nc_path = Path(expert_nc_dir) / Path(associated_expert_nc_filename)
            process_nc_to_npz_and_tif(input_nc_path, output_npz_dir, output_tif_dir,
                                      output_marker_dir, associated_expert_nc_path, mask_path,
                                      options, extent=extent, groups=['left', 'right'],
                                      generate_tif=generate_tif, tif_band_order=tif_band_order)


if __name__ == '__main__':
    main()
