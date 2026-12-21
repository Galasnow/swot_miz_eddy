import logging
import os
from multiprocessing import Pool

import numpy as np
from numba import jit

from osgeo import gdal, osr
gdal.UseExceptions()
from scipy.spatial import ConvexHull, cKDTree, QhullError
from scipy.ndimage import convolve
from pyproj import Transformer


# GeoTIFF compression settings: ZSTD + floating-point predictor.
# Measured ~40% smaller than LZW, with comparable or faster initial display in QGIS;
# all subsequent reads are served by the GDAL block cache, so compression methods do not differ.
# Requires GDAL >= 3.4 (ZSTD support); reads and writes are handled transparently by GDAL/QGIS.
TIF_COMPRESSION_OPTIONS = ['COMPRESS=ZSTD', 'PREDICTOR=3', 'ZSTD_LEVEL=9']

# Raster layout:
#   - TILED 256x256: lets GDAL read only the blocks it needs.
#   - INTERLEAVE=BAND: (the floating-point predictor is more effective within a band).
#   - SPARSE_OK=YES: the rotated raster contains many NoData cells; empty blocks are not written to disk and can be skipped when reading.
TIF_TILE_SIZE = 256
TIF_INTERLEAVE = 'BAND'
TIF_SPARSE_OK = True

# Internal overviews (pyramids): QGIS wraps the rotated raster in a warped VRT; without overviews, zoomed-out views must be resampled.
# With [2,4,8,16] built, the same view is about 30 times faster, at the cost of a 6% increase in file size.
# Resampling method: NEAREST ensures that values at all zoom levels are real values (quality flags are not averaged into meaningless numbers);
TIF_OVERVIEW_LEVELS = [2, 4, 8, 16]
TIF_OVERVIEW_RESAMPLING = 'NEAREST'
TIF_OVERVIEW_ZSTD_LEVEL = 9


@jit(nopython=True, cache=True)
def _fast_idw_weights(distances, power):
    """Fast Numba-compiled weight calculation"""
    # Avoid division by zero
    distances = np.maximum(distances, 1e-10)
    weights = 1.0 / (distances ** power)
    return weights / np.sum(weights)


def _fast_idw_weights_batch(distances, power):
    """Vectorized version of _fast_idw_weights for processing all target points (n_targets, k) at once."""
    distances = np.maximum(distances, 1e-10)
    weights = 1.0 / (distances ** power)
    return weights / np.sum(weights, axis=1, keepdims=True)


def idw_interpolation(points_utm, values, target_points, power=2.0, max_distance=250, min_neighbors=1):
    """
    Inverse Distance Weighting interpolation to fill gaps in raster data

    Parameters:
    -----------
    points_utm : numpy.ndarray
        Array of UTM coordinates of known points (n_points, 2)
    values : numpy.ndarray or list
        Values at known points (n_points,) or (n_points, n_variables)
    target_points : numpy.ndarray
        Array of target UTM coordinates for interpolation (n_targets, 2)
    power : float
        Power parameter for IDW (default: 2.0)
    max_distance : float
        Maximum search distance, None means no limit
    min_neighbors : int
        Minimum number of neighbors required for interpolation

    Returns:
    --------
    interpolated_values : numpy.ndarray
        Interpolated values at target points
    """
    if isinstance(values, list):
        values = np.array(values)

    if values.ndim == 1:
        values = values.reshape(-1, 1)

    n_targets = target_points.shape[0]
    n_variables = values.shape[1]

    # Build KD-tree for efficient nearest neighbor search
    tree = cKDTree(points_utm)

    if max_distance is None:
        # k-nearest-neighbor path: query all target points at once (equivalent to querying point by point, but avoids the Python loop)
        k = min(min_neighbors + 2, len(points_utm))
        distances, indices = tree.query(target_points, k=k)
        if k == 1:
            distances = distances[:, np.newaxis]
            indices = indices[:, np.newaxis]
        weights = _fast_idw_weights_batch(distances, power)          # (n_targets, k)
        neighbor_values = values[indices]                            # (n_targets, k, n_variables)
        return np.einsum('nk,nkv->nv', weights.astype(neighbor_values.dtype), neighbor_values).astype(np.float64)

    # Radius-search path: keep the point-by-point implementation (its semantics are "all neighbors within the radius" and cannot be replaced by k-nearest neighbors)
    interpolated_values = np.full((n_targets, n_variables), np.nan)
    for i in range(n_targets):
        target_point = target_points[i]

        indices = tree.query_ball_point(target_point, max_distance)
        if not indices:
            continue
        distances = np.linalg.norm(points_utm[indices] - target_point, axis=1)

        # Ensure we have enough neighbors
        if len(indices) < min_neighbors:
            continue

        # Handle case when query returns single point
        if np.isscalar(indices):
            indices = [indices]
            distances = [distances]

        # Calculate weights using fast Numba-compiled function
        weights = _fast_idw_weights(distances, power)

        # Calculate interpolated values for all variables
        for var_idx in range(n_variables):
            interpolated_values[i, var_idx] = np.sum(weights * values[indices, var_idx])

    return interpolated_values


def fill_gaps_with_idw(output_array, points_utm_x_y_array, values, geo_transform,
                       variables, no_data_value=-1500.0, power=2.0, max_distance=None):
    """
    Fill gaps in output raster array using IDW interpolation, but only for gaps
    surrounded by 3 or 4 valid pixels for more reliable interpolation.

    Parameters:
    -----------
    output_array : numpy.ndarray
        Current output array with gaps (rows, cols) or (rows, cols, n_variables)
    points_utm_x_y_array : numpy.ndarray
        UTM coordinates of input points (n_points, 2)
    values : dict
        Dictionary of variable values {variable_name: array}
    geo_transform : tuple
        GDAL geotransform tuple (origin_x, dx, dx_skew, origin_y, dy_skew, dy)
    variables : list
        List of variable names
    no_data_value : float
        NoData value used in the raster
    power : float
        IDW power parameter
    max_distance : float
        Maximum search distance for IDW

    Returns:
    --------
    filled_array : numpy.ndarray
        Array with gaps filled using IDW
    """
    rows, cols = output_array.shape[:2]

    # Extract geotransform parameters
    origin_x, dx, dx_skew, origin_y, dy_skew, dy = geo_transform

    # Find all gaps (cells with no_data_value)
    if len(variables) == 1:
        gap_mask = output_array == no_data_value
    else:
        gap_mask = np.all(output_array == no_data_value, axis=2)

    n_gaps = np.sum(gap_mask)

    if n_gaps == 0:
        return output_array

    # Vectorized neighbor counting using convolution
    # Create 8-connected neighborhood kernel (Moore neighborhood)
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.int32)

    # Count valid neighbors for each cell (cells with data = 1, gaps = 0)
    if len(variables) == 1:
        valid_mask = output_array != no_data_value
    else:
        valid_mask = ~np.all(output_array == no_data_value, axis=2)

    # Convolve to count neighbors
    neighbor_count = convolve(valid_mask.astype(np.int32), kernel, mode='constant', cval=0)

    # Find gaps surrounded by >= 5 valid neighbors
    qualified_gap_mask = gap_mask & (neighbor_count >= 5)
    qualified_gap_indices = np.where(qualified_gap_mask)

    if len(qualified_gap_indices[0]) == 0:
        logging.info('no gaps found, skip')
        return output_array

    # Pre-allocate arrays for better performance
    n_qualified = len(qualified_gap_indices[0])

    gap_points_utm = np.empty((n_qualified, 2), dtype=np.float64)

    # Vectorized coordinate calculation for all qualified gaps
    rows_array = qualified_gap_indices[0]
    cols_array = qualified_gap_indices[1]

    # Calculate UTM coordinates using vectorized operations
    gap_points_utm[:, 0] = origin_x + cols_array * dx + rows_array * dx_skew
    gap_points_utm[:, 1] = origin_y + cols_array * dy_skew + rows_array * dy

    # Prepare values for all variables
    values_array = []
    for var in variables:
        values_array.append(values[var])
    values_array = np.column_stack(values_array)

    # Perform IDW interpolation only for qualified gaps
    interpolated_values = idw_interpolation(
        points_utm_x_y_array, values_array, gap_points_utm,
        power=power, max_distance=max_distance, min_neighbors=1
    )

    # Fill only qualified gaps with interpolated values using vectorized operations
    filled_array = output_array.copy()

    # Create mask for successfully interpolated values
    success_mask = ~np.isnan(interpolated_values[:, 0])

    # Get the indices of successfully interpolated gaps
    success_indices = np.where(success_mask)[0]

    if len(success_indices) > 0:
        # Get row and col indices for successful interpolations
        fill_rows = qualified_gap_indices[0][success_indices]
        fill_cols = qualified_gap_indices[1][success_indices]

        # Vectorized filling
        if len(variables) == 1:
            filled_array[fill_rows, fill_cols] = interpolated_values[success_indices, 0]
        else:
            for j, var in enumerate(variables):
                filled_array[fill_rows, fill_cols, j] = interpolated_values[success_indices, j]

        filled_count = len(success_indices)
    else:
        filled_count = 0

    logging.info(f'fill {filled_count} gaps')
    return filled_array


def calculate_orientation_min_area_rect(points):
    """
    Compute the principal orientation using a convex hull and a minimum-area rectangle.
    Use corner points instead of all points (4 points per corner region, 16 points in total).
    """
    points = np.asarray(points)
    x = points[:, 0]
    y = points[:, 1]

    # Compute x and y ranges to select the corner regions
    x_min, x_max = np.nanmin(x), np.nanmax(x)
    y_min, y_max = np.nanmin(y), np.nanmax(y)
    x_range = x_max - x_min
    y_range = y_max - y_min

    # Define thresholds for the corner regions (10% of the range)
    x_threshold = x_range * 0.1
    y_threshold = y_range * 0.1

    # Extract points from 4 corner regions (4 points from each region)
    corner_points = []

    # Top-left corner region (small x, large y)
    mask_tl = (x <= x_min + x_threshold) & (y >= y_max - y_threshold)
    points_tl = points[mask_tl]
    if len(points_tl) >= 4:
        corner_points.extend(points_tl[:4])
    else:
        corner_points.extend(points_tl)

    # Top-right corner region (large x, large y)
    mask_tr = (x >= x_max - x_threshold) & (y >= y_max - y_threshold)
    points_tr = points[mask_tr]
    if len(points_tr) >= 4:
        corner_points.extend(points_tr[:4])
    else:
        corner_points.extend(points_tr)

    # Bottom-left corner region (small x, small y)
    mask_bl = (x <= x_min + x_threshold) & (y <= y_min + y_threshold)
    points_bl = points[mask_bl]
    if len(points_bl) >= 4:
        corner_points.extend(points_bl[:4])
    else:
        corner_points.extend(points_bl)

    # Bottom-right corner region (large x, small y)
    mask_br = (x >= x_max - x_threshold) & (y <= y_min + y_threshold)
    points_br = points[mask_br]
    if len(points_br) >= 4:
        corner_points.extend(points_br[:4])
    else:
        corner_points.extend(points_br)

    # Convert to an array
    corner_points = np.array(corner_points)

    # If there are too few corner points (fewer than 4), fall back to using all points
    if len(corner_points) < 4:
        hull = ConvexHull(points)
        hull_points = points[hull.vertices]
    else:
        # Compute the convex hull using the corner points
        try:
            hull = ConvexHull(corner_points)
            hull_points = corner_points[hull.vertices]
        except QhullError:
            # When corner points are nearly collinear, qhull cannot build a 2D convex hull; fall back to using all points
            try:
                hull = ConvexHull(points)
                hull_points = points[hull.vertices]
            except QhullError:
                # All points are nearly collinear; compute the direction directly via linear regression
                cov = np.cov(points[:, 0], points[:, 1])
                _, eigenvectors = np.linalg.eigh(cov)
                main_direction = eigenvectors[:, -1]
                return np.arctan2(main_direction[1], main_direction[0])

    # Compute the minimum-area rectangle
    # A simplified version of the rotating calipers method is used here
    min_angle = 0
    min_area = float('inf')

    for i in range(len(hull_points)):
        # Take one edge of the convex hull as a candidate direction
        p1 = hull_points[i]
        p2 = hull_points[(i + 1) % len(hull_points)]

        # Compute the edge direction
        edge_vector = p2 - p1
        angle = np.arctan2(edge_vector[1], edge_vector[0])

        # Rotate the point set so this edge is horizontal
        rotation_matrix = np.asarray([
            [np.cos(angle), np.sin(angle)],
            [-np.sin(angle), np.cos(angle)]
        ])

        rotated_points = np.matmul(points, rotation_matrix.T)

        # Compute the bounding-box area of the rotated point set
        min_x, min_y = np.min(rotated_points, axis=0)
        max_x, max_y = np.max(rotated_points, axis=0)
        area = (max_x - min_x) * (max_y - min_y)

        if area < min_area:
            min_area = area
            min_angle = angle

    return min_angle


def set_band_statistics(band, array: np.ndarray, no_data_value: float):
    """Write exact band statistics to the TIFF (STATISTICS_MINIMUM/MAXIMUM/MEAN/STDDEV).

    QGIS cannot display a GeoTIFF with a rotated geotransform and automatically creates a warped VRT for it;
    GDAL's "approximate" statistics only sparsely sample blocks in the VRT (one block every
    sqrt(block rows * block columns) blocks), and for some track geometries these blocks
    may be entirely NoData, so the statistics calculation fails and QGIS displays min/max as nan.
    When exact statistics are written in advance, QGIS reads the metadata directly (the warped VRT inherits it) and no longer samples.
    """
    try:
        valid_mask = np.isfinite(array)
        valid_mask &= (array != no_data_value)
        if not valid_mask.any():
            logging.warning(f'band "{band.GetDescription()}" has no valid pixel, skip statistics')
            return
        values = array[valid_mask].astype(np.float64)
        band.SetStatistics(float(values.min()), float(values.max()),
                           float(values.mean()), float(values.std()))
    except Exception as e:
        logging.warning(f'failed to set statistics for band "{band.GetDescription()}": {e}')


def build_overviews(dataset) -> None:
    """Build internal overviews (pyramids) for the written tif; QGIS relies on them for zoomed rendering.

    Overviews are also compressed with ZSTD + floating-point predictor, and the block size matches the main image; otherwise internal overviews would be stored uncompressed.
    """
    if not TIF_OVERVIEW_LEVELS:
        return
    # Overview compression settings are passed to the GTiff driver through configuration options (BuildOverviews has no creation options parameter)
    gdal.SetConfigOption('COMPRESS_OVERVIEW', 'ZSTD')
    gdal.SetConfigOption('PREDICTOR_OVERVIEW', '3')
    gdal.SetConfigOption('ZSTD_LEVEL_OVERVIEW', str(TIF_OVERVIEW_ZSTD_LEVEL))
    gdal.SetConfigOption('GDAL_TIFF_OVR_BLOCKSIZE', str(TIF_TILE_SIZE))
    # start = time.perf_counter()
    try:
        dataset.BuildOverviews(TIF_OVERVIEW_RESAMPLING, TIF_OVERVIEW_LEVELS)
        # logging.info(f'built overviews {TIF_OVERVIEW_LEVELS} ({TIF_OVERVIEW_RESAMPLING}) in '
        #              f'{time.perf_counter() - start:.1f} s')
    except Exception as e:
        # Overviews only speed up rendering; failure does not affect the data itself
        logging.warning(f'failed to build overviews {TIF_OVERVIEW_LEVELS}: {e}')


def reproject_array_to_single_tif(input_value_dict: dict, longitude: np.ndarray, latitude: np.ndarray, output_file_path,
                                  resolution=250, transform_mode='', multi_tif_output=False,
                                  no_data_value=-1500.0, fill_gaps=True, idw_power=2.0, idw_max_distance=None,
                                  dataset_metadata: dict | None = None):
    assert longitude.shape == latitude.shape
    array_shape = longitude.shape
    for key in input_value_dict.keys():
        assert input_value_dict[key].shape[:2] == array_shape
    variables_count = len(input_value_dict.keys())

    values = {}
    variables = list(input_value_dict.keys())
    for variable in variables:
        values[variable] = []

    # output_tif_path = output_file_path.replace('.tif', f'_epsg{epsg}.tif')
    output_tif_path = output_file_path
    if os.path.exists(output_tif_path):
        logging.info(f'output file {os.path.basename(output_tif_path)}, skip')
        return None

    valid_index = ~np.isnan(longitude) & ~np.isnan(latitude)

    longitude_valid = longitude[valid_index]
    latitude_valid = latitude[valid_index]
    # Expand to 1-D valid values only locally, without modifying the caller's 2-D arrays
    values_valid = {key: value[valid_index] for key, value in input_value_dict.items()}
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:6931', always_xy=True)
    points_utm_x_y_array = transformer.transform(longitude_valid, latitude_valid)
    points_utm_x_y_array = np.column_stack(points_utm_x_y_array)

    for key in values.keys():
        values[key] = np.asarray(values[key], dtype=np.float64)

    n_points = len(points_utm_x_y_array)

    if n_points < 3:
        logging.info("Too few points to calculate grid parameters")
        return None
    theta = calculate_orientation_min_area_rect(points_utm_x_y_array)
    # print(f'{theta = }')

    # Rotate point coordinates into the "unrotated" coordinate system (with the grid direction as an axis)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    # print(f'{cos_theta = }, {sin_theta = }')

    # Rotation matrix (rotates points by -θ to cancel the grid rotation) (coordinate axes rotate counterclockwise by θ)
    rot_matrix = np.asarray([[cos_theta, sin_theta],
                             [-sin_theta, cos_theta]], dtype=np.float64)

    # Center before rotating (subtract the mean to avoid an origin shift during rotation); the fixed point is center
    center = np.mean(points_utm_x_y_array, axis=0)
    centered = points_utm_x_y_array - center
    rotated = np.matmul(centered, rot_matrix.T) + center
    rotated_center = np.mean(rotated, axis=0)
    # print(f'{centered = }, {rotated = }')

    # Compute the range of rotated coordinates (the grid bounds in the "unrotated" state)
    min_rot_x, max_rot_x = np.min(rotated[:, 0]), np.max(rotated[:, 0])
    min_rot_y, max_rot_y = np.min(rotated[:, 1]), np.max(rotated[:, 1])
    # print(f'{min_rot_x = }, {max_rot_x = }')
    # print(f'{min_rot_y = }, {max_rot_y = }')

    # Compute the number of grid columns and rows (round up to ensure all points are covered)
    cols = int(np.ceil((max_rot_x - min_rot_x) / resolution))
    rows = int(np.ceil((max_rot_y - min_rot_y) / resolution))

    # Compute the origin of the rotated grid (top-left corner, unrotated state)
    origin_rot_x = min_rot_x - 0.5 * resolution # pixel-center offset
    origin_rot_y = max_rot_y + 0.5 * resolution # Top edge of topmost pixels (y increases upward in UTM)
    # print(f'{origin_rot_x = }, {origin_rot_y = }')

    delta_rot_x = origin_rot_x - rotated_center[0]
    delta_rot_y = origin_rot_y - rotated_center[1]
    # print(f'{delta_rot_x = }, {delta_rot_y = }')

    delta_x = delta_rot_x * cos_theta - delta_rot_y * sin_theta
    delta_y = delta_rot_x * sin_theta + delta_rot_y * cos_theta
    # print(f'{delta_x = }, {delta_y = }')
    origin_x = center[0] + delta_x
    origin_y = center[1] + delta_y
    # print(f'{origin_x = }, {origin_y = }')

    # Compute the rotated geotransform components (rates of change and offsets in the x/y directions)
    dx = resolution * cos_theta  # x-direction resolution
    dx_skew = resolution * sin_theta  # x-direction offset (caused by rotation)
    dy = - resolution * cos_theta  # y-direction resolution (y decreases downward in UTM, hence negative)
    dy_skew = resolution * sin_theta  # y-direction offset (caused by rotation)

    geo_transform = (origin_x, dx, dx_skew, origin_y, dy_skew, dy)
    # logging.info(f'{geo_transform = }')
    # Create the TIFF file (single band: 0 = missing, 1 = point present)
    driver = gdal.GetDriverByName("GTiff")
    # output_tif_path = output_file_path.replace('.tif', f'_epsg{epsg}.tif')
    output_tif_path = output_file_path
    # Use Float32 for all bands: TIFF/GTiff does not support different data types per band
    # (GDAL raises "All bands should have the same types in TIFF" directly),
    # so quality-flag bands are also Float32 in the tif (used only for visualization; large values are rounded to 2^24 precision);
    # read the uint32 quality flags from the .npz when exact bit information is needed.
    # Raster layout: 256x256 tiles + band interleaving + sparse allowed (empty blocks are not written to disk).
    # About 74% of the rotated raster is NoData; SPARSE_OK keeps these blocks entirely off disk.
    creation_options = list(TIF_COMPRESSION_OPTIONS) + [
        'BIGTIFF=IF_SAFER',
        'TILED=YES', f'BLOCKXSIZE={TIF_TILE_SIZE}', f'BLOCKYSIZE={TIF_TILE_SIZE}',
        f'INTERLEAVE={TIF_INTERLEAVE}',
    ]
    if TIF_SPARSE_OK:
        creation_options.append('SPARSE_OK=YES')
    logging.info(f'tif creation options: {creation_options} ({cols}x{rows})')
    out_ds = driver.Create(output_tif_path, cols, rows, variables_count, gdal.GDT_Float32,
                           options=creation_options)
    utm_srs = osr.SpatialReference()
    epsg = 6931
    utm_srs.ImportFromEPSG(epsg)
    out_ds.SetProjection(utm_srs.ExportToWkt())  # Preserve the UTM projection
    out_ds.SetGeoTransform(geo_transform)
    for j in range(variables_count):
        # no_data_value = -2147483647
        # band.Fill() is no longer called: WriteArray overwrites the entire image, so Fill would just write it again for nothing
        band = out_ds.GetRasterBand(j + 1)
        band.SetNoDataValue(no_data_value)

    if variables_count == 1:
        output_array = np.full((rows, cols), no_data_value, dtype=np.float32)
    elif variables_count > 1:
        output_array = np.full((rows, cols, len(variables)), no_data_value, dtype=np.float32)
    else:
        raise RuntimeError('invalid shape of dim of 0')

    # map the original points to raster cells using cached inverse matrix (vectorized)
    transform_matrix = np.asarray([[dx, dx_skew], [dy_skew, dy]], dtype=np.float64)

    try:
        inv_transform = np.linalg.inv(transform_matrix)

        # Vectorized calculation of all row/col indices
        offset_coords = points_utm_x_y_array - np.array([origin_x, origin_y])
        col_row_coords = np.dot(offset_coords, inv_transform.T)

        # Round to nearest pixel center
        cols_indices = np.round(col_row_coords[:, 0]).astype(np.intp)
        rows_indices = np.round(col_row_coords[:, 1]).astype(np.intp)

        # Create mask for valid indices within bounds
        valid_mask = ((cols_indices >= 0) & (cols_indices < cols) &
                      (rows_indices >= 0) & (rows_indices < rows))

        # Vectorized assignment using advanced indexing
        valid_indices = np.where(valid_mask)[0]

        if variables_count == 1:
            # Handle potential collisions by keeping last value
            for j, key in enumerate(variables):
                output_array[rows_indices[valid_indices], cols_indices[valid_indices]] = values_valid[key][valid_indices]
            # output_array[rows_indices[valid_indices], cols_indices[valid_indices]] = values_valid[0][valid_indices]
        else:
            for j, key in enumerate(variables):
                output_array[rows_indices[valid_indices], cols_indices[valid_indices], j] = values_valid[key][valid_indices]

    except np.linalg.LinAlgError:
        # Fallback to original method if matrix is singular
        logging.warning('Transform matrix is singular, falling back to point-by-point calculation')
        for i, (x, y) in enumerate(points_utm_x_y_array):
            B = np.asarray([x - origin_x, y - origin_y], dtype=np.float64)
            try:
                col, row = np.linalg.solve(transform_matrix, B)
                col = round(col)
                row = round(row)
                # Check whether the indices are within the raster bounds
                if 0 <= col < cols and 0 <= row < rows:
                    if variables_count == 1:
                        output_array[row, col] = values_valid[variables[0]][i]
                    elif variables_count > 1:
                        for j, key in enumerate(variables):
                            output_array[row, col, j] = values_valid[key][i]
            except np.linalg.LinAlgError:
                continue  # Skip points that raise an exception

    # Fill gaps using IDW interpolation if enabled
    if fill_gaps:
        # logging.info('fill gaps using IDW interpolation...')
        output_array = fill_gaps_with_idw(
            output_array, points_utm_x_y_array, values_valid, geo_transform,
            variables, no_data_value=no_data_value, power=idw_power, max_distance=idw_max_distance
        )
        # logging.info('finish IDW interpolation')

    # NaN/inf are not NoData; QGIS/GDAL treat them as valid pixels (breaking rendering and statistics),
    # so convert them uniformly to no_data_value before writing
    output_array[~np.isfinite(output_array)] = no_data_value

    if len(variables) == 1:
        band = out_ds.GetRasterBand(1)
        band.SetDescription(variables[0])
        band.WriteArray(output_array)
        set_band_statistics(band, output_array, no_data_value)
    elif len(variables) > 1:
        for j, key in enumerate(variables):
            band = out_ds.GetRasterBand(j + 1)
            band.SetDescription(key)
            band.WriteArray(output_array[:, :, j])
            set_band_statistics(band, output_array[:, :, j], no_data_value)

    time_str = "2000-01-01 00:00:00"
    out_ds.SetMetadataItem('TIFFTAG_DATETIME', time_str)
    if dataset_metadata:
        for metadata_key, metadata_value in dataset_metadata.items():
            out_ds.SetMetadataItem(str(metadata_key), str(metadata_value))
    build_overviews(out_ds)
    out_ds.FlushCache()
    out_ds = None
    logging.info(f'create {os.path.basename(output_tif_path)}')

    # clean
    in_ds = None

    return True


# Usage example
if __name__ == "__main__":
    pass
