"""Core conversion functions for SWOT L2 Unsmoothed nc -> npz (optionally also tif).

This module handles only the conversion itself: extracting and preprocessing one swath from an xarray Dataset,
building the Expert interpolator, and writing PreparedSwath as npz or GeoTIFF. Configuration loading and validation live in
:mod:`swot_miz_eddy.preprocess.config`; run orchestration such as logging setup, input enumeration, local output checks,
no-valid-data markers, single-process/process-pool execution, and summaries lives in ``scripts/02_L2_nc_to_npz.py``.

Core functions do not read module-level configuration globals: variable lists, clipping ranges, the crossover switch, etc.
are passed explicitly by the caller through :class:`PreprocessOptions` or function arguments. Importing this module does not
read local configuration, nor does it create directories or enumerate files.
"""
import copy
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
# compared to NetCDF4, xarray is recommend, for it is compatible with future streaming load
import xarray as xr

from osgeo import gdal
gdal.UseExceptions()
gdal.SetConfigOption("GDAL_CACHEMAX", "12288")
gdal.SetConfigOption("OGR_SQLITE_CACHE", "4096")
gdal.SetConfigOption("SQLITE_USE_OGR_VFS", "YES")

from swot_miz_eddy.common.geo_utils import check_points_array_in_polygon, get_extent
from swot_miz_eddy.preprocess.expert_interp import ExpertInterpolator, interpolate_1d_maskedarray
from swot_miz_eddy.common.array_to_rotate_tif import reproject_array_to_single_tif
from swot_miz_eddy.common.incidence_angle_correction import calculate_incidence_angle, calibrate_sigma0_brightness


# ---------------------------------------------------------------------------
# Module-level constants and return states
# ---------------------------------------------------------------------------


time_zero = datetime.timestamp(datetime.strptime("2000-01-01 00:00:00", '%Y-%m-%d %H:%M:%S'))
need_crossover_calibration_variables_dict = {'ssh_karin', 'ssh_karin_2', 'ssha_karin', 'ssha_karin_2'}
# ssha_*_qual / ssh_*_qual are bitmask quality flags and must be saved with integer precision
# (see qualify_flag_to_uint32); they must not be included in this set, otherwise float32 would erase the low-order flag bits.
double_to_float_variables_dict = {'ssh_karin', 'ssh_karin_2', 'ssh_karin_uncert', 'sea_state_bias_cor_2',
                                  'volumetric_correlation', 'volumetric_correlation_uncert',
                                  'ssha_karin', 'ssha_karin_2'}

# Quality flag bits to exclude (from the flag_masks attribute): bad_karin_telem, bad_very_large_attitude,
# bad_outside_of_range, bad_not_usable
exclude_qualify_bit_mask = np.uint64(np.power(2, 24) + np.power(2, 25) + np.power(2, 29)
                                      + np.power(2, 31))
# Fill value for invalid pixels in uint32 quality flags (greater than the flag valid_max)
qualify_flag_fill_value = np.uint32(np.iinfo(np.uint32).max)

# Rounding precision for tif bands: affects only tif; npz keeps full precision.
# Reason: tif uses chunky interleaving + one LZW strip per row (the LZW dictionary is reset for each strip),
# so low-order bits that change from pixel to pixel make the band almost impossible to compress.
#   - time_value is rounded to 0.5 s: absolute seconds in float32 already have only 128 s resolution;
#     here we store relative seconds, and rounding to 0.5 s saves 2.5-6 MB per file;
#   - ice_concentration is rounded to 1e-3 (relative error <1e-5 on the 0-100 scale),
#     removing the low-order noise introduced by ROI clipping and saving 0-6.5 MB per file.
TIF_TIME_VALUE_STEP_SECONDS = 0.5
TIF_ICE_CONCENTRATION_DECIMALS = 3
# Derived bands placed after variables in the tif (preserving existing band indices; see tif_band_dict below)
TIF_DERIVED_BANDS = ('ice_concentration', 'incidence_angle_in_degree', 'wind_speed_u',
                     'wind_speed_v', 'adt', 'time_value')


# Return values of extract_and_preprocess when there is no valid data: in these two cases the group has no output
# under the current mask / extent, so a marker file is written (in a separate directory) and subsequent runs skip it without rereading the file.
NO_VALID_DATA_IN_EXTENT = 'no valid data in extent'
NO_VALID_DATA_IN_MASK = 'no valid data in mask'
NO_VALID_DATA_ERRORS = frozenset({NO_VALID_DATA_IN_EXTENT, NO_VALID_DATA_IN_MASK})


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreprocessOptions:
    """Algorithm options for preprocessing one swath (constructed explicitly by the caller from the recipe and passed in).

    The core module no longer holds module-level configuration globals; these fields have the same names as the validated recipe keys in
    ``swot_miz_eddy/preprocess/config.py``.
    """
    variables: Sequence[str]
    extra_variables: Sequence[str] = ()
    expert_variables: dict[str, str] = field(default_factory=dict)
    expert_variable_clip: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    crossover_calibration: bool = True

    def __post_init__(self):
        object.__setattr__(self, 'variables', tuple(self.variables))
        object.__setattr__(self, 'extra_variables', tuple(self.extra_variables or ()))
        object.__setattr__(self, 'expert_variables', dict(self.expert_variables or {}))
        object.__setattr__(self, 'expert_variable_clip', dict(self.expert_variable_clip or {}))


@dataclass
class PreparedSwath:
    """Result of one :func:`extract_and_preprocess` call: only arrays and metadata, with no file output.

    ``bands`` keeps sigma0 at its raw .nc value (without GMF incidence-angle correction); that correction is a
    tif-writing-specific step performed by :func:`write_tif` on a copy; see the two writers' documentation for the differences between npz and tif.
    """
    longitude: np.ndarray
    latitude: np.ndarray
    time_value: np.ndarray          # absolute time (float64 seconds since the Unix epoch)
    bands: dict[str, np.ndarray]    # raw NC variables + extra + expert + derived variables
    extra_npz_arrays: dict[str, np.ndarray]  # additional variables written to npz (_qual already converted to uint32)
    polarization: str
    cross_track_mask: np.ndarray
    time_reference: float
    clipped_notes: list[str]
    sig0_variable: str
    ssha_variable: str


# ---------------------------------------------------------------------------
# Data-processing helper functions
# ---------------------------------------------------------------------------


def qualify_flag_invalid_mask(qualify_flag: np.ndarray,
                              bit_mask: np.uint64 = exclude_qualify_bit_mask) -> np.ndarray:
    """Bitwise check whether a quality flag hits any bit to be excluded; returns a boolean mask.

    The flag_masks attribute indicates that these quality flags are bitmasks, so a bitwise AND is required:
    (flag & mask) != 0
    """
    invalid_mask = np.zeros(qualify_flag.shape, dtype=np.bool_)
    finite_values = np.isfinite(qualify_flag)
    if finite_values.any():
        flags = qualify_flag[finite_values].astype(np.uint64)
        invalid_mask[finite_values] = np.bitwise_and(flags, bit_mask) != 0
    return invalid_mask


def qualify_flag_to_uint32(qualify_flag: np.ndarray,
                           fill_value: np.uint32 = qualify_flag_fill_value) -> np.ndarray:
    """Convert quality flags to uint32 (preserving bit information exactly), with fill_value for invalid pixels."""
    flags = np.full(qualify_flag.shape, fill_value, dtype=np.uint32)
    finite_values = np.isfinite(qualify_flag)
    if finite_values.any():
        flags[finite_values] = qualify_flag[finite_values].astype(np.uint32)
    return flags


def clip_expert_variable(variable_name: str, values: np.ndarray, notes: list,
                         clip_ranges: dict | None = None) -> np.ndarray:
    """Clamp interpolated results back to the product-declared valid_min/valid_max (recipe expert_variable_clip).

    Why this is needed: CloughTocher overshoots near the boundaries of valid source points; measurements show swh_model is interpolated to a
    negative significant wave height of -1.43 m near the coast and ice_concentration to -3 (both products have valid_min = 0). NaN (invalid pixels) is unaffected.
    notes collects the variables that were actually clipped, for the CLIPPED_VARIABLES metadata in the tif.
    clip_ranges is {variable name: (low, high)}, passed explicitly by the caller.
    """
    clip_range = (clip_ranges or {}).get(variable_name)
    if clip_range is None:
        return values
    low, high = clip_range
    below = int(np.count_nonzero(values < low)) if low is not None else 0
    above = int(np.count_nonzero(values > high)) if high is not None else 0
    if below or above:
        np.clip(values, low, high, out=values)
        notes.append(f'{variable_name} -> [{low}, {high}] ({below + above} px)')
    return values


def resolve_npz_variables(variables: Sequence) -> tuple:
    """Infer the variable names corresponding to the fixed npz keys (sigma0 / ssha / quality flag) from config's variables list."""
    sig0_variable = next((name for name in variables if name.startswith('sig0')), None)
    ssha_variable = next((name for name in variables
                          if name.startswith('ssha') and not name.endswith('qual')), None)
    ssha_qual_variable = next((name for name in variables
                               if name.startswith('ssha') and name.endswith('qual')), None)
    missing = [label for label, name in (('sig0*', sig0_variable),
                                         ('ssha*', ssha_variable),
                                         ('ssha*_qual', ssha_qual_variable)) if name is None]
    if missing:
        raise RuntimeError(f'variables {list(variables)} must contain {missing} for level-2 output')
    return sig0_variable, ssha_variable, ssha_qual_variable


def finite_mask(values: np.ndarray) -> np.ndarray:
    """Valid-pixel mask.

    xarray has already replaced _FillValue with NaN during decoding, so isfinite is sufficient for floating-point variables;
    non-floating-point variables (integers, etc.) have no concept of NaN and are treated as entirely valid.
    """
    if values.dtype.kind == 'f':
        return np.isfinite(values)
    return np.ones(values.shape, dtype=np.bool_)


# ---------------------------------------------------------------------------
# Expert interpolator
# ---------------------------------------------------------------------------


def build_expert_interpolator(expert_dataset: xr.Dataset,
                              source_extent: Sequence | None = None,
                              extra_expert_variables: dict | None = None) -> ExpertInterpolator:
    """Read Expert variables and build the interpolator (shared by left/right of the same track).

    When source_extent is given, expert source points are clipped to that bbox (+margin), reducing Delaunay and
    CloughTocher cost from the whole track to the ROI part (measured ~12x speedup,
    with numerical results matching the full source-point set down to float noise).

    extra_expert_variables comes from the recipe's expert_variables: {variable name: 'cubic' | 'nearest'};
    these variables are also output to npz / tif under their original nc names. Variables absent from the data level or product version are skipped.
    """
    expert_lon = expert_dataset['longitude'][:].to_masked_array().astype(np.float32)
    expert_lat = expert_dataset['latitude'][:].to_masked_array().astype(np.float32)
    expert_shape = expert_lon.shape

    # sc_altitude is a 1-D along-track variable in the Expert file: first interpolate along-track to fill gaps, then repeat across cross-track to make it 2-D.
    sc_altitude = expert_dataset['sc_altitude'][:].to_masked_array().astype(np.float32)
    sc_altitude_fill = interpolate_1d_maskedarray(sc_altitude)
    del sc_altitude
    sc_altitude_fill = np.ma.repeat(sc_altitude_fill[:, np.newaxis], expert_shape[1], axis=1)

    expert_vars = {
        'ice_concentration': expert_dataset['ice_conc'][:].to_masked_array().astype(np.float32),
        'mean_dynamic_topography': expert_dataset['mean_dynamic_topography'][:].to_masked_array().astype(np.float32),
        'sc_altitude': sc_altitude_fill,
        'wind_speed_u': expert_dataset['wind_speed_model_u'][:].to_masked_array().astype(np.float32),
        'wind_speed_v': expert_dataset['wind_speed_model_v'][:].to_masked_array().astype(np.float32),
    }
    nearest_variables = []
    for variable_name, method in (extra_expert_variables or {}).items():
        if variable_name not in expert_dataset:
            logging.warning(f'expert variable "{variable_name}" not in this expert file, skipped')
            continue
        if expert_dataset[variable_name].shape != expert_shape:
            logging.warning(f'expert variable "{variable_name}" has shape '
                            f'{expert_dataset[variable_name].shape}, expected {expert_shape}, skipped')
            continue
        expert_vars[variable_name] = expert_dataset[variable_name][:].to_masked_array().astype(np.float32)
        if str(method).lower() in ('nearest', 'nn'):
            nearest_variables.append(variable_name)
    return ExpertInterpolator(expert_lon, expert_lat, expert_vars, source_extent=source_extent,
                              nearest_variables=nearest_variables)


# ---------------------------------------------------------------------------
# Main conversion: extract variables and preprocess
# ---------------------------------------------------------------------------


def extract_and_preprocess(unsmoothed_dataset: xr.Dataset,
                           expert_interpolator: ExpertInterpolator,
                           data_level: int,
                           mask_gpkg_path: str | None,
                           options: PreprocessOptions,
                           extent: Sequence | None = None) -> PreparedSwath | str:
    """Step 1: extract variables from a .nc file (one group's xarray Dataset) and preprocess them.

    Read longitude/latitude → locate the ROI window → read variables / extra_variables → crossover calibration,
    dtype conversion, quality-bit rejection → secondary mask filtering and clipping → Expert interpolation (ice concentration, MDT, wind speed, ...)
    → derived variables such as incidence angle and ADT. **Only returns PreparedSwath; does not write any files.**

    Returns :class:`PreparedSwath` on success; returns an error string when there is no valid data or the polarization is invalid
    (following the ``NO_VALID_DATA_IN_EXTENT`` / ``NO_VALID_DATA_IN_MASK`` conventions), and the caller
    decides whether to write a no-valid-data marker.

    :param unsmoothed_dataset: one Unsmoothed group (xarray Dataset)
    :param expert_interpolator: ExpertInterpolator already built for the file (reused by left/right)
    :param data_level: SWOT product level (2 = L2)
    :param mask_gpkg_path: ROI mask (GeoPackage / Shapefile) path or None
    :param options: algorithm options such as variable lists, extra/Expert variables, clipping ranges, and crossover switch
    :param extent: [lon_min, lon_max, lat_min, lat_max]; used when mask_gpkg_path is None
    """
    variables = options.variables
    extra_variables = options.extra_variables
    expert_variables = options.expert_variables
    expert_variable_clip = options.expert_variable_clip
    crossover_calibration = options.crossover_calibration

    longitude: np.ndarray = np.ma.getdata(unsmoothed_dataset['longitude'][:].to_masked_array().astype(np.float32))
    longitude = np.where(((0 <= longitude) & (longitude <= 180)), longitude, longitude - 360)
    latitude: np.ndarray = np.ma.getdata(unsmoothed_dataset['latitude'][:].to_masked_array().astype(np.float32))

    cross_track_length = longitude.shape[1]
    if cross_track_length != 240 and data_level == 2:
        raise RuntimeError(f'cross_track_length is {cross_track_length}, not 240')
    cross_track_mask = np.ones(cross_track_length, dtype=np.bool_)

    # quickly filter points by extent
    if mask_gpkg_path is not None:
        extent = get_extent(mask_gpkg_path)
        longitude_mask = (longitude >= extent[0]) & (longitude <= extent[1])
        latitude_mask = (latitude >= extent[2]) & (latitude <= extent[3])
    else:
        if extent is not None:
            longitude_mask = (longitude >= extent[0]) & (longitude <= extent[1])
            latitude_mask = (latitude >= extent[2]) & (latitude <= extent[3])
        else:
            raise RuntimeError(f'no mask or extent provided')

    valid_mask_geo = longitude_mask & latitude_mask
    del longitude_mask, latitude_mask
    if np.sum(valid_mask_geo) == 0:
        return NO_VALID_DATA_IN_EXTENT

    # B3: first use longitude/latitude to determine the ROI row/column window; each variable is then read only within that window.
    # A full track often has 80,000+ rows while the ROI covers only ~10%, so windowed reads save most of the I/O and memory.
    window_row_index = np.flatnonzero(valid_mask_geo.any(axis=1))
    window_col_index = np.flatnonzero(valid_mask_geo.any(axis=0))
    window_y_min, window_y_max = int(window_row_index[0]), int(window_row_index[-1])
    window_x_min, window_x_max = int(window_col_index[0]), int(window_col_index[-1])
    del window_row_index, window_col_index
    line_window = slice(window_y_min, window_y_max + 1)
    pixel_window = slice(window_x_min, window_x_max + 1)

    def read_windowed(variable_name: str, is_2d: bool = True) -> np.ndarray:
        """Read only the variable within the ROI window and return a plain ndarray.

        xarray has already decoded _FillValue to NaN during reading, so a masked array is no longer needed
        (.to_masked_array() allocates an extra bool mask array per variable, which only wastes memory).
        """
        if is_2d:
            return unsmoothed_dataset[variable_name].isel(num_lines=line_window,
                                                          num_pixels=pixel_window).values
        return unsmoothed_dataset[variable_name].isel(num_lines=line_window).values

    # Each variable is read only once within the window; the valid-value mask and the data used for later clipping share the same copy
    windowed_variable_dict = {}
    value_valid_mask = None
    for variable in variables:
        windowed_variable_dict[variable] = read_windowed(variable)
        variable_valid_mask = finite_mask(windowed_variable_dict[variable])
        if value_valid_mask is None:
            value_valid_mask = variable_valid_mask
        else:
            value_valid_mask = np.logical_and(variable_valid_mask, value_valid_mask)

    # Extra variables: also read only within the window, but do not participate in the valid-value intersection (each keeps its own NaN distribution),
    # nor in crossover calibration / the dtype-conversion whitelist (they are all converted to float32 here; see below).
    windowed_extra_dict = {}
    for variable in extra_variables:
        if variable not in unsmoothed_dataset:
            logging.warning(f'extra variable "{variable}" not in this dataset, skipped')
            continue
        windowed_extra_dict[variable] = read_windowed(variable)

    valid_index_geo = valid_mask_geo[line_window, pixel_window] & value_valid_mask
    del valid_mask_geo, value_valid_mask
    if not np.any(valid_index_geo):
        return NO_VALID_DATA_IN_EXTENT

    # get prelimit range ([y_min:y_max + 1, x_min:x_max + 1]); all indices below are relative to the window
    index_y, index_x = np.where(valid_index_geo)
    y_min = int(np.min(index_y))
    y_max = int(np.max(index_y))
    x_min = int(np.min(index_x))
    x_max = int(np.max(index_x))
    del index_y, index_x

    # use .copy() to free memory
    clipped_valid_index = valid_index_geo[y_min:y_max + 1, x_min:x_max + 1].copy()
    del valid_index_geo

    latitude = latitude[line_window, pixel_window][y_min:y_max + 1, x_min:x_max + 1].copy()
    latitude[~clipped_valid_index] = np.nan
    # if np.nanmean(latitude[..., 0]) > np.nanmean(latitude[..., -1]):
    #     ascending = True
    # else:
    #     ascending = False
    longitude = longitude[line_window, pixel_window][y_min:y_max + 1, x_min:x_max + 1].copy()
    longitude[~clipped_valid_index] = np.nan

    data_shape = longitude.shape
    # extract time (in UTC) and reshape it to the same shape as other variable
    # time is datetime64[ns]; convert to float64 seconds since Unix epoch.
    # Must be float64: at magnitudes around 1.7e9, float32 has only 128 s resolution and would collapse an entire track's time to a few values.
    time_value_1d = np.ma.getdata(unsmoothed_dataset['time'][:].to_masked_array().astype(np.float64)) / 1e9
    # Start time of this half-swath track (group), used only as the reference for relative time in the tif
    # Compatible with split subset .nc files
    epoch_start = unsmoothed_dataset.attrs.get("subset_time_epoch")
    time_reference = float(epoch_start) if epoch_start is not None else float(np.nanmin(time_value_1d))
    time_value = time_value_1d[line_window][y_min:y_max + 1].copy()
    del time_value_1d
    time_value = np.repeat(time_value[:, np.newaxis], data_shape[1], axis=1)
    time_value[~clipped_valid_index] = np.nan

    # cross_track_distance is required to calculate the incidence angle; if it is in variables, reuse the windowed read result
    if 'cross_track_distance' in windowed_variable_dict:
        cross_track_distance = windowed_variable_dict['cross_track_distance'][
                y_min:y_max + 1, x_min:x_max + 1].copy()
    else:
        cross_track_distance = read_windowed('cross_track_distance')[
                y_min:y_max + 1, x_min:x_max + 1].copy()

    # read variables data (reuse the arrays already read within the window above)
    variable_value_dict = {}
    # variable_mask_dict = {}
    # fill_value_dict = {}
    for variable in variables:
        variable_value_dict[variable] = windowed_variable_dict[variable][
            y_min:y_max + 1, x_min:x_max + 1].copy()
        variable_value_dict[variable][~clipped_valid_index] = np.nan
        # variable_mask_dict[variable] = data_masked_array.mask
        # fill_value_dict[variable] = data_masked_array.fill_value
    del windowed_variable_dict

    # Extra variables: first clip to the same window range as the core variables, then clip a second time to the optimized range.
    # Only add NaN values (where core variables/ROI are invalid); this never affects the core variables.
    extra_value_dict = {}
    for variable, values in windowed_extra_dict.items():
        values = values[y_min:y_max + 1, x_min:x_max + 1].astype(np.float32, copy=True)
        values[~clipped_valid_index] = np.nan
        extra_value_dict[variable] = values
    del windowed_extra_dict

    # apply crossover calibration
    if crossover_calibration:
        variables_dict = set(variables)
        need_crossover_calibration_variables = variables_dict & need_crossover_calibration_variables_dict
        del variables_dict
        if len(need_crossover_calibration_variables) > 0:
            height_cor_xover_value: np.ndarray = read_windowed('height_cor_xover')[
                y_min:y_max + 1, x_min:x_max + 1].copy()
            height_cor_xover_qualify_flag_value: np.ndarray = \
                read_windowed('height_cor_xover_qual')[y_min:y_max + 1, x_min:x_max + 1].copy()
            exclude_height_cor_xover_mask = height_cor_xover_qualify_flag_value == 2
            del height_cor_xover_qualify_flag_value
            height_cor_xover_value[exclude_height_cor_xover_mask] = 0
            del exclude_height_cor_xover_mask
            for need_crossover_calibration_variable in need_crossover_calibration_variables:
                variable_value_dict[need_crossover_calibration_variable] += height_cor_xover_value
            del need_crossover_calibration_variables, height_cor_xover_value

    # convert dtype
    variables_dict = set(variables)
    need_convert_dtype_calibration_variables = variables_dict & double_to_float_variables_dict
    del variables_dict
    if len(need_convert_dtype_calibration_variables) > 0:
        for need_convert_dtype_calibration_variable in need_convert_dtype_calibration_variables:
            variable_value_dict[need_convert_dtype_calibration_variable] = \
                variable_value_dict[need_convert_dtype_calibration_variable].astype(np.float32)
    # handle qualify flag
    qualify_mask = clipped_valid_index

    if data_level == 2:
        # Quality flags are bitmasks: reject any pixel for which any bit in exclude_qualify_bit_mask is set
        # (bad_karin_telem, bad_very_large_attitude, bad_outside_of_range, degraded, bad_not_usable)
        for variable, qualify_flag_variable in (('sig0_karin', 'sig0_karin_qual'),
                                                ('sig0_karin_2', 'sig0_karin_2_qual'),
                                                ('ssh_karin', 'ssh_karin_qual'),
                                                ('ssh_karin_2', 'ssh_karin_2_qual'),
                                                ('ssha_karin', 'ssha_karin_qual'),
                                                ('ssha_karin_2', 'ssha_karin_2_qual')):
            if variable not in variables:
                continue
            qualify_flag = read_windowed(qualify_flag_variable)[
                y_min:y_max + 1, x_min:x_max + 1].copy()
            qualify_mask[qualify_flag_invalid_mask(qualify_flag)] = False
            del qualify_flag

    # Only need to determine the polarization of this track; the first two records suffice (no need to read the whole object array)
    polarization_data = np.ma.getdata(
        unsmoothed_dataset['polarization_karin'].isel(num_lines=slice(0, 2)).to_masked_array())
    polarization = b''.join(polarization_data).decode()
    if not (polarization == 'HH' or polarization == 'VV'):
        error_message = 'detected polarization is not HH or VV'
        return error_message
    del unsmoothed_dataset

    if mask_gpkg_path is not None:
        longitude_and_latitude_valid = np.concatenate((longitude[:, :, np.newaxis], latitude[:, :, np.newaxis]), axis=2)
        optimized_valid_index_geo = check_points_array_in_polygon(longitude_and_latitude_valid, mask_gpkg_path,
                                                                    known_valid_index=qualify_mask)
        # logging.info(f'{np.sum(valid_index) = }, {np.sum(optimized_valid_index) = }')
        del longitude_and_latitude_valid
        if np.sum(optimized_valid_index_geo) == 0:
            return NO_VALID_DATA_IN_MASK
    else:
        optimized_valid_index_geo = copy.deepcopy(qualify_mask)
    del clipped_valid_index, qualify_mask
    # get prelimit range ([y_min:y_max + 1, x_min:x_max + 1])
    optimized_index_y, optimized_index_x = np.where(optimized_valid_index_geo)
    optimized_y_min = np.min(optimized_index_y)
    optimized_y_max = np.max(optimized_index_y)
    optimized_x_min = np.min(optimized_index_x)
    optimized_x_max = np.max(optimized_index_x)

    # left: window_x_min + x_min + optimized_x_min (x_min is a relative index within the window, so the window start must be added back)
    cross_track_mask[0: window_x_min + x_min + optimized_x_min] = False
    # right: window_x_min + x_min + optimized_x_max
    cross_track_mask[window_x_min + x_min + optimized_x_max + 1: cross_track_length] = False
    # use .copy() to free memory
    clipped_optimized_valid_index = optimized_valid_index_geo[
        optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
    del optimized_index_y, optimized_index_x, optimized_valid_index_geo

    latitude = latitude[optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
    latitude[~clipped_optimized_valid_index] = np.nan

    longitude = longitude[optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
    longitude[~clipped_optimized_valid_index] = np.nan

    time_value = time_value[optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
    time_value[~clipped_optimized_valid_index] = np.nan

    cross_track_distance = cross_track_distance[optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
    cross_track_distance[~clipped_optimized_valid_index] = np.nan

    for variable in variables:
        variable_value_dict[variable] = variable_value_dict[variable][
            optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
        variable_value_dict[variable][~clipped_optimized_valid_index] = np.nan

    # Extra variables are clipped a second time to the same optimized range; their existing NaNs (fill values in the nc file) are preserved,
    # so they have "fewer pixels" than the core variables but do not affect the set of valid core-variable pixels.
    for variable, values in extra_value_dict.items():
        values = values[optimized_y_min:optimized_y_max + 1, optimized_x_min:optimized_x_max + 1].copy()
        values[~clipped_optimized_valid_index] = np.nan
        variable_value_dict[variable] = values
    del extra_value_dict

    # add expert
    # The interpolator (including the ROI-clipped Delaunay / CloughTocher) is built once per file by the caller
    # and shared by the left / right groups of this track, avoiding duplicate triangulation (B1/B2)

    # Outside valid, the interpolator already returns NaN directly, so no manual NaN assignment is needed
    interpolated = expert_interpolator.interpolate(longitude, latitude, clipped_optimized_valid_index)

    clipped_notes = []
    ice_concentration_interpolated = clip_expert_variable('ice_concentration',
                                                          interpolated['ice_concentration'],
                                                          clipped_notes, expert_variable_clip)
    mean_dynamic_topography_interpolated = clip_expert_variable('mean_dynamic_topography',
                                                                interpolated['mean_dynamic_topography'],
                                                                clipped_notes, expert_variable_clip)
    sc_altitude_interpolated = clip_expert_variable('sc_altitude', interpolated['sc_altitude'],
                                                    clipped_notes, expert_variable_clip)
    wind_speed_u_interpolated = clip_expert_variable('wind_speed_u', interpolated['wind_speed_u'],
                                                     clipped_notes, expert_variable_clip)
    wind_speed_v_interpolated = clip_expert_variable('wind_speed_v', interpolated['wind_speed_v'],
                                                     clipped_notes, expert_variable_clip)
    # Additional Expert variables configured in config.expert_variables (swh_model / swh_ssb_cor_source_2, etc.);
    # only those explicitly listed in the configuration are processed. The built-in ice_concentration / sc_altitude / mean_dynamic_topography
    # each serve their own purpose (incidence angle, adt) and are not output as standalone bands.
    configured_expert_variables = [name for name in (expert_variables or {})
                                   if name in expert_interpolator.variable_names]
    for expert_variable_name in configured_expert_variables:
        variable_value_dict[expert_variable_name] = clip_expert_variable(
            expert_variable_name, interpolated[expert_variable_name], clipped_notes,
            expert_variable_clip)
    del interpolated

    incidence_angle_in_degree = calculate_incidence_angle(cross_track_distance, sc_altitude_interpolated, latitude).astype(np.float32)
    del cross_track_distance, sc_altitude_interpolated
    incidence_angle_in_degree[~clipped_optimized_valid_index] = np.nan

    del clipped_optimized_valid_index
    # del longitude_masked_array, latitude_masked_array

    variable_value_dict['ice_concentration'] = ice_concentration_interpolated
    variable_value_dict['incidence_angle_in_degree'] = incidence_angle_in_degree
    variable_value_dict['wind_speed_u'] = wind_speed_u_interpolated
    variable_value_dict['wind_speed_v'] = wind_speed_v_interpolated
    del ice_concentration_interpolated, incidence_angle_in_degree, wind_speed_u_interpolated, wind_speed_v_interpolated

    sig0_variable, ssha_variable, _ = resolve_npz_variables(variables)

    variable_value_dict['adt'] = variable_value_dict[ssha_variable] + mean_dynamic_topography_interpolated
    del mean_dynamic_topography_interpolated

    # Quality flags are stored in npz as uint32, with qualify_flag_fill_value for invalid pixels.
    # All bands in the tif are Float32 (TIFF does not support mixed band types); the tif writer converts flag bands itself.
    # Besides the fixed keys, variables in variables / extra_variables / expert_variables are stored under their original nc names.
    # Any name ending in _qual is converted to uint32 (ssh_karin_2_qual values can exceed 2^31).
    extra_npz_arrays = {}
    for npz_variable in list(variables) + list(extra_variables) + list(configured_expert_variables):
        if npz_variable in (sig0_variable, ssha_variable) or npz_variable in extra_npz_arrays:
            continue  # core variables are already saved under the downstream key names sigma0 / ssha
        if npz_variable in TIF_DERIVED_BANDS:
            continue  # ice_concentration / wind_speed_u / wind_speed_v are already saved under fixed key names
        if npz_variable not in variable_value_dict:
            continue
        if npz_variable.endswith('_qual'):
            extra_npz_arrays[npz_variable] = qualify_flag_to_uint32(variable_value_dict[npz_variable])
        else:
            extra_npz_arrays[npz_variable] = variable_value_dict[npz_variable]

    return PreparedSwath(
        longitude=longitude,
        latitude=latitude,
        time_value=time_value,
        bands=variable_value_dict,
        extra_npz_arrays=extra_npz_arrays,
        polarization=polarization,
        cross_track_mask=cross_track_mask,
        time_reference=time_reference,
        clipped_notes=clipped_notes,
        sig0_variable=sig0_variable,
        ssha_variable=ssha_variable,
    )


# ---------------------------------------------------------------------------
# Write npz / tif
# ---------------------------------------------------------------------------


def write_npz(prepared: PreparedSwath, output_npz_path, data_level: int = 2) -> None:
    """Save PreparedSwath as a compressed .npz file (always written; the caller decides whether to skip existing files).

    This writes the raw full-precision contents: sigma0 has no GMF incidence-angle correction, time_value is absolute float64 seconds,
    ice_concentration is not rounded; _qual variables have already been converted to uint32.
    """
    if data_level == 2:
        np.savez_compressed(output_npz_path,
                            latitude=prepared.latitude,
                            longitude=prepared.longitude,
                            time_value=prepared.time_value,
                            sigma0=prepared.bands[prepared.sig0_variable],
                            ssha=prepared.bands[prepared.ssha_variable],
                            adt=prepared.bands['adt'],
                            ice_concentration=prepared.bands['ice_concentration'],
                            wind_speed_u=prepared.bands['wind_speed_u'],
                            wind_speed_v=prepared.bands['wind_speed_v'],
                            incidence_angle_in_degree=prepared.bands['incidence_angle_in_degree'],
                            polarization=np.asarray(prepared.polarization),
                            cross_track_mask=prepared.cross_track_mask,
                            **prepared.extra_npz_arrays,
                            )
    elif data_level == 3:
        # TODO: L3 product not support yet
        pass
    logging.info(f'create {output_npz_path}')


def write_tif(prepared: PreparedSwath, output_tif_path, variables: Sequence,
              tif_band_order: Sequence | None = None) -> None:
    """Write PreparedSwath as a multiband GeoTIFF (all tif-specific transformations happen here).

    Unlike npz, in the tif:
    - sigma0 receives GMF incidence-angle correction (calibrate_sigma0_brightness);
    - ice_concentration is rounded to TIF_ICE_CONCENTRATION_DECIMALS decimal places;
    - time_value is written as float32 seconds relative to the start of the track, rounded to TIF_TIME_VALUE_STEP_SECONDS;
    - band order follows tif_band_order, with remaining variables appended after it.

    Does not modify prepared: sigma0 is copied first before in-place calibration.
    """
    # Copy the top-level dict: the assignments below (sigma0 / ice_concentration / time_value) do not write back into prepared.bands
    variable_value_dict = dict(prepared.bands)
    # calibrate_sigma0_brightness sets sigma0 < 0 to 0 in place, so the arrays must be copied first
    variable_value_dict[prepared.sig0_variable] = calibrate_sigma0_brightness(
        prepared.bands[prepared.sig0_variable].copy(),
        variable_value_dict['wind_speed_u'],
        variable_value_dict['wind_speed_v'],
        prepared.polarization,
        prepared.cross_track_mask,
        variable_value_dict['incidence_angle_in_degree'],
    )
    # The next two steps change only the tif contents (npz keeps full precision).
    # (d) Round ice_concentration to 1e-3: ROI clipping makes differences jitter in the last digits and doubles the number of distinct values,
    #     so LZW can barely compress this band (measured 0.5-6.5 MB extra per file).
    if TIF_ICE_CONCENTRATION_DECIMALS is not None:
        variable_value_dict['ice_concentration'] = np.round(
            variable_value_dict['ice_concentration'], TIF_ICE_CONCENTRATION_DECIMALS)
    # (b) Write the tif time band as float32 seconds relative to the start time of this half-swath track, rounded to 0.5 s:
    # absolute seconds (1.7e9) have only 128 s resolution in float32, so relative seconds are required;
    # rounding to TIF_TIME_VALUE_STEP_SECONDS removes pixel-by-pixel low-bit jitter and saves 2.5-6 MB per file.
    time_value_relative = prepared.time_value - prepared.time_reference
    if TIF_TIME_VALUE_STEP_SECONDS:
        time_value_relative = np.round(time_value_relative / TIF_TIME_VALUE_STEP_SECONDS) * TIF_TIME_VALUE_STEP_SECONDS
    variable_value_dict['time_value'] = time_value_relative.astype(np.float32)
    time_reference_iso = datetime.fromtimestamp(prepared.time_reference, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    # tif band order: first follow config.tif_band_order (if configured), then append the remaining variables.
    # The default order is variables + TIF_DERIVED_BANDS, consistent with previous versions;
    # configuring the original 9 bands preserves existing QGIS styles (which are keyed by band number).
    preferred_order = list(tif_band_order) if tif_band_order else list(variables) + list(TIF_DERIVED_BANDS)
    tif_band_dict = {}
    for band_variable in list(preferred_order) + list(TIF_DERIVED_BANDS):
        if band_variable in variable_value_dict:
            tif_band_dict[band_variable] = variable_value_dict[band_variable]
    for band_variable, band_values in variable_value_dict.items():
        if band_variable not in tif_band_dict:
            tif_band_dict[band_variable] = band_values

    dataset_metadata = {
        'TIME_VALUE_UNITS': f'seconds since {time_reference_iso}',
        'TIME_VALUE_RESOLUTION': f'{TIF_TIME_VALUE_STEP_SECONDS} s (tif only; npz keeps exact float64 seconds)',
        'ICE_CONCENTRATION_NOTE': f'rounded to {TIF_ICE_CONCENTRATION_DECIMALS} decimals in this tif '
                                  f'(npz keeps full precision)',
        'BAND_ORDER_NOTE': 'bands 1-9 keep the original order; variables added later are appended',
    }
    if prepared.clipped_notes:
        # Variables whose interpolated results were clipped to the product's valid_min/valid_max (same treatment for npz and tif)
        dataset_metadata['CLIPPED_VARIABLES'] = '; '.join(prepared.clipped_notes)

    reproject_array_to_single_tif(
        tif_band_dict, prepared.longitude, prepared.latitude, output_tif_path,
        dataset_metadata=dataset_metadata)
