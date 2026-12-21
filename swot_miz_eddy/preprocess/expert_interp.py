# refence: # https://github.com/SWOT-community/SWOT-OpenToolkit/blob/main/src/swot_ssh_utils.py, L31-91

import logging
from typing import Sequence

import numpy as np
from scipy.interpolate import LinearNDInterpolator, CloughTocher2DInterpolator, NearestNDInterpolator, griddata
from scipy.spatial import Delaunay

# xarray / matplotlib are only used by the __main__ example, so they are imported
# there rather than at module level (every worker process imports this module).

def interpolate_1d_maskedarray(masked_array: np.ma.MaskedArray):
    """Fill masked positions along the 1-D axis with np.interp.

    If everything is masked (e.g. sc_altitude is invalid along the whole track),
    np.interp raises "array of sample points is empty"; return an all-masked array
    instead so downstream code treats it as "no expert data".
    """
    valid_idx = np.where(~masked_array.mask)[0]
    if len(valid_idx) == 0:
        logging.warning('no valid value to interpolate, return a fully masked array')
        return np.ma.masked_all(masked_array.shape, dtype=masked_array.dtype)
    valid_vals = masked_array.data[valid_idx]

    # interpolate at every position
    x = np.arange(len(masked_array))
    y_interp = np.interp(x, valid_idx, valid_vals)

    # build a new array, replacing only the masked positions
    new_data = masked_array.data.copy()
    new_data[masked_array.mask] = y_interp[masked_array.mask]
    # clear the mask
    new_masked_array = np.ma.array(new_data, mask=False)
    return new_masked_array


class ExpertInterpolator:
    """Interpolator from Expert variables to Unsmoothed target points; build once, reuse
    for several groups of the same track.

    B1: Delaunay / CloughTocher are built only from the expert source points inside the
        ROI bbox (+margin), which reduces the source count from the whole track to the
        ROI part (~11% in practice), with numerically identical results (float noise).
    B2: the left / right groups of one track share a single interpolator, so the
        triangulation and the cubic coefficients are computed only once.

    sc_altitude is deliberately not approximated in 1-D: it can vary by 25 km along a
    track (up to ~7 m per row), and picking the nearest row by longitude/latitude is
    distorted by the sqrt scale at high latitudes (errors of several km), so it still
    goes through the normal 2-D cubic interpolation (sharing the triangulation with the
    other variables, which costs very little).

    Variables in nearest_variables use nearest-neighbour interpolation
    (NearestNDInterpolator): cubic interpolation of categorical values / bit flags
    (e.g. swh_ssb_cor_source_2 with values 0/1/2/4) creates illegal intermediate
    values (1.5, 2.7, ... between 0 and 4 near the coastline), whereas nearest
    neighbour keeps the codes unchanged.
    """

    def __init__(self, expert_lon, expert_lat, expert_vars: dict,
                 source_extent: Sequence | None = None, source_margin: float = 1.0,
                 output_dtype=np.float32, nearest_variables: Sequence = ()):
        """
        :param expert_lon: 2-D masked array, expert longitudes
        :param expert_lat: 2-D masked array, expert latitudes
        :param expert_vars: {variable name: 2-D masked array}
        :param source_extent: (lon_min, lon_max, lat_min, lat_max); only source points
                              inside this bbox are used
        :param source_margin: bbox margin in degrees (keeps the triangulation around the
                              target points complete)
        :param output_dtype: dtype of the output arrays
        :param nearest_variables: variables to interpolate with nearest neighbour
                                  (categorical values / bit flags)
        """
        if not (np.ma.isMaskedArray(expert_lon) and len(expert_lon.shape) == 2):
            raise Exception("expert_lon must be a 2D numpy masked array")
        if not (np.ma.isMaskedArray(expert_lat) and len(expert_lat.shape) == 2):
            raise Exception("expert_lat must be a 2D numpy masked array")

        self.expert_shape = expert_lon.shape
        self.output_dtype = output_dtype
        self.source_extent = source_extent
        self.nearest_variables = set(nearest_variables)

        var_names = list(expert_vars.keys())
        unknown = self.nearest_variables.difference(var_names)
        if unknown:
            raise Exception(f"nearest_variables {sorted(unknown)} not in expert_vars {var_names}")
        # names of the interpolated variables, so callers can take what they need
        # (the variables available differ between data levels)
        self.variable_names = tuple(var_names)
        for name in var_names:
            var = expert_vars[name]
            if not np.ma.isMaskedArray(var):
                raise Exception(f"expert_vars['{name}'] must be a numpy masked array")
            if var.shape != expert_lon.shape:
                raise Exception(
                    f"expert_vars['{name}'] shape {var.shape} does not match "
                    f"expert_lon shape {expert_lon.shape}")

        # normalise longitude to -180..180 so it can be compared with the ROI bbox
        lon_2d = expert_lon.data.astype(np.float32, copy=False)
        lon_2d = np.where((0 <= lon_2d) & (lon_2d <= 180), lon_2d, lon_2d - 360)
        lat_2d = expert_lat.data.astype(np.float32, copy=False)

        source_mask = None
        if source_extent is not None:
            margin = float(source_margin)
            source_mask = ((lon_2d >= source_extent[0] - margin) & (lon_2d <= source_extent[1] + margin) &
                           (lat_2d >= source_extent[2] - margin) & (lat_2d <= source_extent[3] + margin))
            # logging.info(f'expert source limited to ROI bbox(+{margin} deg): '
            #              f'{int(source_mask.sum()):,} / {source_mask.size:,} grid points')

        # --- group by mask: variables with exactly the same mask share one triangulation ---
        mask_groups = []  # list of (mask_array, [var_names])
        for name in var_names:
            var_mask = ~np.ma.getmaskarray(expert_vars[name])
            for group in mask_groups:
                if np.array_equal(var_mask, group[0]):
                    group[1].append(name)
                    break
            else:
                mask_groups.append((var_mask, [name]))

        self._groups = []
        for group_mask, names_in_group in mask_groups:
            mask = group_mask if source_mask is None else (group_mask & source_mask)
            # centre on the median of the full (unclipped) source points so the
            # coordinate shift matches the all-source implementation
            center_lon = float(np.median(lon_2d[group_mask])) if group_mask.any() else 0.0
            lon_in = lon_2d[mask] - center_lon
            lat_in = lat_2d[mask]

            if len(lon_in) == 0:
                logging.warning(f'no valid expert data point for {names_in_group}, returning NaN arrays')
                self._groups.append({'names': names_in_group, 'center_lon': center_lon, 'interpolators': {}})
                continue

            src_pts = np.column_stack([lon_in, lat_in])

            # only build a triangulation when some variable needs continuous
            # interpolation; skip Delaunay entirely if the whole group is nearest-neighbour
            use_cubic = (any(name not in self.nearest_variables for name in names_in_group)
                         and len(lon_in) >= 4)
            tri = None
            if use_cubic:
                try:
                    tri = Delaunay(src_pts)
                except Exception:
                    logging.warning('Delaunay triangulation failed, falling back to linear method')
                    use_cubic = False

            interpolators = {}
            for name in names_in_group:
                values = expert_vars[name][mask].data
                if name in self.nearest_variables:
                    interpolators[name] = NearestNDInterpolator(src_pts, values)
                elif use_cubic:
                    interpolators[name] = CloughTocher2DInterpolator(tri, values, fill_value=np.nan)
                else:
                    interpolators[name] = LinearNDInterpolator(src_pts, values, fill_value=np.nan)
            self._groups.append({'names': names_in_group, 'center_lon': center_lon,
                                 'interpolators': interpolators})

    def interpolate(self, target_lon: np.ndarray, target_lat: np.ndarray,
                    valid_index: np.ndarray) -> dict:
        """Evaluate at the target points, returning {variable name: 2-D array}; NaN outside valid_index.

        Cubic / linear interpolation returns NaN outside the source convex hull; nearest
        neighbour has no "outside hull" notion (it always returns the nearest source
        value), and source_margin (1 degree by default) guarantees that target points
        inside the ROI have source points nearby.
        """
        target_lon_0 = target_lon[valid_index]
        target_lat_0 = target_lat[valid_index]

        results = {}
        for group in self._groups:
            if not group['interpolators']:
                for name in group['names']:
                    results[name] = np.full(target_lon.shape, np.nan, dtype=self.output_dtype)
                continue
            # --- target points (centred to match source) ---
            target_pts = np.column_stack([target_lon_0 - group['center_lon'], target_lat_0])
            for name, interp in group['interpolators'].items():
                result = np.full(target_lon.shape, np.nan, dtype=self.output_dtype)
                result[valid_index] = interp(target_pts)
                results[name] = result
        return results


# archived
def interp_expert_to_unsmoothed(
        expert_lon, expert_lat, expert_var, unsmoothed_lon, unsmoothed_lat):
    """
    https://github.com/SWOT-community/SWOT-OpenToolkit/blob/main/src/swot_ssh_utils.py, L31-91

    Archived: the preprocessing pipeline uses ExpertInterpolator instead (one
    triangulation shared by the left / right groups of a track, with the source points
    optionally clipped to the ROI bbox); this function is kept as the reference
    implementation for numerical comparisons and is no longer called by nc_to_npz.

    Interpolates expert_var to unsmoothed grid

    expert_lon, expert_lat, expert_var should be 2D numpy mask arrays read in
    from the Expert product

    unsmoothed_lon, unsmoothed_lat should be 2D numpy mask arrays read in
    from the Unsmoothed product

    Here is an example (xarray decodes _FillValue to NaN, and to_masked_array() turns it
    back into a masked array):

    expert_dataset = xr.open_dataset(expert_file, engine='h5netcdf')
    unsmoothed_dataset = xr.open_dataset(unsmoothed_file, engine='h5netcdf', group='left')

    expert_lon = expert_dataset['longitude'][:].to_masked_array()
    expert_lat = expert_dataset['latitude'][:].to_masked_array()
    expert_var = expert_dataset['swh_model'][:].to_masked_array()
    unsmoothed_lon = unsmoothed_dataset['longitude'][:].to_masked_array()
    unsmoothed_lat = unsmoothed_dataset['latitude'][:].to_masked_array()

    unsmoothed_var = interp_expert_to_unsmoothed(
            expert_lon, expert_lat, expert_var, unsmoothed_lon, unsmoothed_lat)

    Author (s): Alex Fore
    """
    if not (np.ma.isMaskedArray(expert_var) and
            np.ma.isMaskedArray(expert_lon) and
            np.ma.isMaskedArray(expert_lat)):
        raise Exception((
            "Please pass in expert_lon, expert_lat, and expert_var as numpy "
            "mask arrays."))

    if not (len(expert_var.shape) == 2 and
            len(expert_lon.shape) == 2 and
            len(expert_lat.shape) == 2):
        raise Exception((
            "Please pass in expert_lon, expert_lat, and expert_var as full "
            "2D arrays as they are in the Expert file."))

    mask = ~np.ma.getmaskarray(expert_var)
    var_in = expert_var[mask].data
    lon_in = expert_lon[mask].data
    lat_in = expert_lat[mask].data

    # Check if there are any valid expert points to interpolate from
    if len(var_in) == 0:
        import warnings
        warnings.warn("No valid expert data points found. Returning NaN array.")
        return np.ones(unsmoothed_lon.shape) * np.nan

    # Check if there are enough points for cubic interpolation (requires at least 4)
    if len(var_in) < 4:
        import warnings
        warnings.warn(f"Only {len(var_in)} valid expert data points found. "
                     "Cubic interpolation requires at least 4 points. Falling back to linear method.")

    unsmoothed_mask = np.logical_and(
        ~np.ma.getmaskarray(unsmoothed_lon),
        ~np.ma.getmaskarray(unsmoothed_lat))

    # Check if there are any valid unsmoothed points to interpolate to
    if np.sum(unsmoothed_mask) == 0:
        import warnings
        warnings.warn("No valid unsmoothed data points found. Returning NaN array.")
        return np.ones(unsmoothed_lon.shape) * np.nan

    # Center longitude on median longitude
    center_lon = np.median(lon_in)
    lon_in -= center_lon
    unsmoothed_lon_in = unsmoothed_lon[unsmoothed_mask] - center_lon

    unsmoothed_var = np.ones(unsmoothed_lon.shape) * np.nan

    # Choose interpolation method based on number of points
    if len(var_in) < 4:
        # Fall back to linear method if not enough points for cubic
        interpolation_method = 'linear'
    else:
        interpolation_method = 'cubic'

    unsmoothed_var[unsmoothed_mask] = griddata(
        (lon_in, lat_in), var_in,
        (unsmoothed_lon_in, unsmoothed_lat[unsmoothed_mask]),
        method=interpolation_method, fill_value=np.nan)

    return unsmoothed_var


if __name__ == '__main__':
    # dependencies only needed when running the example directly
    import xarray as xr
    from matplotlib import pyplot as plt
    from pathlib import Path

    from swot_miz_eddy.paths import load_paths

    PATHS_CONFIG, PATHS_SOURCE = load_paths()
    print(f'Paths config: {PATHS_SOURCE}')
    unsmoothed_nc_dir = Path(PATHS_CONFIG['unsmoothed_nc_dir'])
    expert_nc_dir = Path(PATHS_CONFIG['expert_nc_dir'])
    results_dir = Path(PATHS_CONFIG['results_dir'])
    unsmoothed_data_path = (unsmoothed_nc_dir /
                            'SWOT_L2_LR_SSH_Unsmoothed_001_320_20230801T150616_20230801T155651_PGD0_02.nc')
    expert_data_path = (expert_nc_dir /
                        'SWOT_L2_LR_SSH_Expert_001_320_20230801T150619_20230801T155651_PGD0_02.nc')
    for input_path in (unsmoothed_data_path, expert_data_path):
        if not input_path.is_file():
            raise FileNotFoundError(f'example input file not found: {input_path}')

    # xarray read: _FillValue is decoded to NaN and .to_masked_array() converts it to a
    # masked array, which is what ExpertInterpolator expects.
    with xr.open_dataset(expert_data_path, engine='h5netcdf') as expert_dataset, \
            xr.open_dataset(unsmoothed_data_path, engine='h5netcdf', group='left') as unsmoothed_dataset:
        # 0 = no ice, 1 = probable ice, 2 = ice, and 3 = no data
        dynamic_ice_flag = expert_dataset['dynamic_ice_flag'][:].to_masked_array()
        geoid = expert_dataset['geoid'][:].to_masked_array()
        wind_speed_karin = expert_dataset['wind_speed_karin_2'][:].to_masked_array()
        # valid: < 2e31
        wind_speed_karin_qual = expert_dataset['wind_speed_karin_2_qual'][:].to_masked_array()
        wind_speed_u = expert_dataset['wind_speed_model_u'][:].to_masked_array()
        wind_speed_v = expert_dataset['wind_speed_model_v'][:].to_masked_array()

        expert_lon = expert_dataset['longitude'][:].to_masked_array()
        expert_lat = expert_dataset['latitude'][:].to_masked_array()
        expert_var = geoid
        unsmoothed_lon = unsmoothed_dataset['longitude'][:].to_masked_array()
        unsmoothed_lat = unsmoothed_dataset['latitude'][:].to_masked_array()

    # Use ExpertInterpolator (the implementation the preprocessing pipeline actually uses):
    # the caller supplies the target mask and everything outside valid_index is NaN;
    # the same interpolator can be reused directly for another group of this track
    # (left / right).
    unsmoothed_valid_index = np.logical_and(~np.ma.getmaskarray(unsmoothed_lon),
                                            ~np.ma.getmaskarray(unsmoothed_lat))
    expert_interpolator = ExpertInterpolator(expert_lon, expert_lat, {'geoid': expert_var})
    unsmoothed_var = expert_interpolator.interpolate(unsmoothed_lon, unsmoothed_lat,
                                                     unsmoothed_valid_index)['geoid']

    print(f'{np.nanmin(unsmoothed_var) = }')
    print(f'{np.nanmax(unsmoothed_var) = }')
    unsmoothed_lon = unsmoothed_lon[1000:2000, :]
    unsmoothed_lat = unsmoothed_lat[1000:2000, :]
    unsmoothed_var = unsmoothed_var[1000:2000, :]
    print(f'{unsmoothed_var = }')

    fig, axes = plt.subplots(1, 2, figsize=(9, 6))

    im0 = axes[0].scatter(unsmoothed_lon, unsmoothed_lat, s=35.0, c=unsmoothed_var, cmap='RdBu_r')
    axes[0].set_title('unsmoothed')
    plt.colorbar(im0, ax=axes[0], orientation='vertical', label='unsmoothed')

    im1 = axes[1].scatter(expert_lon, expert_lat, s=0.5, c=expert_var, cmap='RdBu_r')
    axes[1].set_title('expert')
    plt.colorbar(im1, ax=axes[1], orientation='vertical', label='expert')

    plt.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    output_png_path = results_dir / 'unsmoothed_vs_expert.png'
    print(f'{output_png_path = }')
    plt.savefig(output_png_path, dpi=600, bbox_inches='tight')
    plt.show()
    plt.close()
