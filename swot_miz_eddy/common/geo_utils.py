from typing import List
import logging

import numpy as np
from osgeo import ogr
from shapely import Point, STRtree, contains_xy, from_wkb
from shapely.prepared import prep
ogr.UseExceptions()

# Import shapely for faster geometric operations
try:
    # shapely >= 2.0.0
    from shapely import Point, STRtree, from_wkb
    from shapely.prepared import prep
    from shapely.prepared import prep

    # Try to import vectorized contains_xy (Shapely 2.0+).
    # contains_xy(geom, x, y) is faster than contains() because it avoids
    # Point object creation and uses GEOS's internal spatial index.
    try:
        from shapely import contains_xy
        SHAPELY_VECTORIZED_AVAILABLE = True
    except ImportError:
        SHAPELY_VECTORIZED_AVAILABLE = False

    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    SHAPELY_VECTORIZED_AVAILABLE = False
    logging.warning("Shapely not available. Using slower GDAL implementation.")

# Mask (ROI) extent and polygon caches: within one process the same mask is used twice
# per file (left / right), so caching avoids reopening the GeoPackage and re-parsing
# its geometries.
_vector_extent_cache: dict = {}
_geopackage_polygon_cache: dict = {}


def build_polygon(shapefile_path) -> List:
    driver = ogr.GetDriverByName('ESRI Shapefile')
    with driver.Open(shapefile_path) as file:
        # read metadata
        layer = file.GetLayer()
        feat = layer.GetFeature(0)
        geom = feat.GetGeometryRef()
        logging.info(f'{geom = }')
        logging.info(f'Geometry type: {geom.GetGeometryName()}')

        # handle different geometry type
        polygon_list = []

        if geom.GetGeometryName() == 'POLYGON':
            ring = geom.GetGeometryRef(0)  # outer ring
            polygon_list = [[ring.GetX(i), ring.GetY(i)] for i in range(ring.GetPointCount())]

        elif geom.GetGeometryName() == 'MULTIPOLYGON':
            # for MULTIPOLYGON, get the first polygon
            multipolygon = geom
            if multipolygon.GetGeometryCount() > 0:
                polygon = multipolygon.GetGeometryRef(0)
                ring = polygon.GetGeometryRef(0)  # outer ring
                polygon_list = [[ring.GetX(i), ring.GetY(i)] for i in range(ring.GetPointCount())]

        if not polygon_list:
            raise ValueError(f"Unable to extract coordinate points from the geometry. Geometry type: {geom.GetGeometryName()}")
    return polygon_list


def get_extent(vector_file_path):
    """Read the extent of a vector file, cached by path so each group / file does not
    reopen it.

    The returned value is the cached tuple; callers must only read it, never modify it.
    """
    cache_key = str(vector_file_path)
    extent = _vector_extent_cache.get(cache_key)
    if extent is None:
        dataset = ogr.Open(vector_file_path, 0)
        layer = dataset.GetLayer(0)
        extent = layer.GetExtent()
        _vector_extent_cache[cache_key] = extent
    return extent


def _load_geopackage_polygons(gpkg_path: str) -> list:
    """Read the polygons of a GeoPackage (WKB -> Shapely), cached by path.

    Within one process the same mask is used twice per file (left / right), so caching
    avoids reopening the GeoPackage and re-parsing the geometries.
    """
    cache_key = str(gpkg_path)
    polygons = _geopackage_polygon_cache.get(cache_key)
    if polygons is not None:
        return polygons

    dataset = ogr.Open(gpkg_path, 0)
    if dataset is None:
        raise Exception(f"Cannot open GeoPackage file: {gpkg_path}")

    layer = dataset.GetLayer(0)

    # Check spatial reference
    srs = layer.GetSpatialRef()
    if srs is None or not (srs.IsGeographic() and srs.GetAuthorityCode(None) == '4326'):
        raise Exception("Layer must be in EPSG:4326 (WGS84) coordinate system")

    # Convert all polygons to Shapely using WKB (binary) for speed.
    # WKB is ~200x faster than ExportToJson/GeoJSON for large geometries.
    polygons = []
    layer.ResetReading()

    for feature in layer:
        geom = feature.GetGeometryRef()
        if geom is None:
            continue

        if geom.GetGeometryType() in [ogr.wkbPolygon, ogr.wkbMultiPolygon]:
            polygons.append(from_wkb(bytes(geom.ExportToWkb())))

    dataset = None
    if not polygons:
        raise Exception("No valid polygon geometries found in layer")

    _geopackage_polygon_cache[cache_key] = polygons
    return polygons


def check_points_array_in_polygon(points_array: np.ndarray, gpkg_path: str,
                                  known_valid_index: np.ndarray | None = None,
                                 ) -> np.ndarray:
    """
    Check if points in a (y, x, 2) array are within GeoPackage polygons.

    Parameters:
        points_array: numpy array with shape (y, x, 2) where the last axis contains
                     (longitude, latitude) for each point
        gpkg_path: Path to GeoPackage file
        known_valid_index: Optional boolean array with shape (y, x) indicating known valid points.
                          If provided, only these points will be checked.

    Returns:
        numpy array of booleans with shape (y, x), True where points are within polygons
    """
    if not SHAPELY_AVAILABLE:
        # Fallback for when shapely is not available
        return _check_points_array_gdal(points_array, gpkg_path, known_valid_index)

    # Validate input shape
    if points_array.ndim != 3 or points_array.shape[2] != 2:
        raise ValueError(f"Input array must have shape (y, x, 2), got {points_array.shape}")

    # Validate known_valid_index if provided
    if known_valid_index is not None:
        if known_valid_index.shape != points_array.shape[:2]:
            raise ValueError(f"known_valid_index must have shape {points_array.shape[:2]}, "
                             f"got {known_valid_index.shape}")
        if known_valid_index.dtype != np.bool_:
            raise ValueError(f"known_valid_index must have dtype np.bool_, got {known_valid_index.dtype}")

    # Open and prepare the geopackage (cached by path; left / right share the polygons)
    polygons = _load_geopackage_polygons(gpkg_path)

    if known_valid_index is not None:
        assert points_array.shape[:2] == known_valid_index.shape
    # Initialize result array
    y_size, x_size = points_array.shape[:2]
    results = np.zeros((y_size, x_size), dtype=np.bool_)

    # Determine which points to process
    if known_valid_index is not None:
        # Only process known valid points
        valid_indices = np.argwhere(known_valid_index)
        # logging.info(f"Processing {len(valid_indices)} known valid points out of {y_size * x_size} total")
    else:
        # Process all points, filter out NaN during iteration
        points_to_check = ~(np.isnan(points_array[:,:,0]) | np.isnan(points_array[:,:,1]))
        results[~points_to_check] = False
        valid_indices = np.argwhere(points_to_check)

    # Use vectorized contains_xy if available (Shapely 2.0+).
    # contains_xy avoids Point object creation overhead and uses GEOS's
    # internal spatial index, making it faster than manual prep() for
    # complex geometries.
    if SHAPELY_VECTORIZED_AVAILABLE:
        # Extract all valid coordinates as flat arrays
        lons = points_array[valid_indices[:, 0], valid_indices[:, 1], 0]
        lats = points_array[valid_indices[:, 0], valid_indices[:, 1], 1]

        # contains_xy checks if polygon contains points given as x,y arrays.
        # It handles both Polygon and MultiPolygon natively.
        is_inside = np.zeros(len(valid_indices), dtype=np.bool_)
        for poly in polygons:
            is_inside |= contains_xy(poly, lons, lats)

        results[valid_indices[:, 0], valid_indices[:, 1]] = is_inside

    else:
        # Fallback: Use prepared geometries for older Shapely versions
        prepared_polygons = [prep(poly) for poly in polygons]

        # Compute overall bounding box for quick rejection
        all_bounds = [poly.bounds for poly in polygons]
        overall_bounds = (
            min(b[0] for b in all_bounds),
            min(b[1] for b in all_bounds),
            max(b[2] for b in all_bounds),
            max(b[3] for b in all_bounds),
        )

        # Spatial index (only useful with multiple polygons)
        if len(polygons) > 1:
            tree = STRtree(polygons)
        else:
            tree = None

        last_successful_polygon_idx = -1

        for y, x in valid_indices:
            lon, lat = points_array[y, x]

            # Skip invalid coordinates
            if known_valid_index is None and (np.isnan(lon) or np.isnan(lat)):
                results[y, x] = False
                continue

            # Quick bounding box rejection
            if not (overall_bounds[0] <= lon <= overall_bounds[2] and
                    overall_bounds[1] <= lat <= overall_bounds[3]):
                results[y, x] = False
                continue

            is_inside = False

            # Check cached polygon first for spatial locality
            if last_successful_polygon_idx >= 0:
                if prepared_polygons[last_successful_polygon_idx].contains(Point(lon, lat)):
                    is_inside = True

            if not is_inside:
                if tree is not None:
                    possible_polygons = tree.query(Point(lon, lat))
                else:
                    possible_polygons = range(len(polygons))

                for idx in possible_polygons:
                    if idx == last_successful_polygon_idx:
                        continue
                    if prepared_polygons[idx].contains(Point(lon, lat)):
                        is_inside = True
                        last_successful_polygon_idx = idx
                        break

            results[y, x] = is_inside

    return results


def _check_points_array_gdal(points_array: np.ndarray, gpkg_path: str,
                             known_valid_index: np.ndarray | None = None) -> np.ndarray:
    """
    GDAL-based fallback for checking points array in GeoPackage polygons.

    Parameters:
        points_array: numpy array with shape (y, x, 2)
        gpkg_path: Path to GeoPackage file
        known_valid_index: Optional boolean array with shape (y, x) indicating known valid points.

    Returns:
        numpy array of booleans with shape (y, x)
    """
    # Validate input shape
    if points_array.ndim != 3 or points_array.shape[2] != 2:
        raise ValueError(f"Input array must have shape (y, x, 2), got {points_array.shape}")

    # Validate known_valid_index if provided
    if known_valid_index is not None:
        if known_valid_index.shape != points_array.shape[:2]:
            raise ValueError(f"known_valid_index must have shape {points_array.shape[:2]}, "
                             f"got {known_valid_index.shape}")
        if known_valid_index.dtype != np.bool_:
            raise ValueError(f"known_valid_index must have dtype np.bool_, got {known_valid_index.dtype}")

    # Open GeoPackage
    dataset = ogr.Open(gpkg_path, 0)
    if dataset is None:
        raise Exception(f"Cannot open GeoPackage file: {gpkg_path}")

    layer = dataset.GetLayer(0)

    # Check spatial reference
    srs = layer.GetSpatialRef()
    if srs is None or not (srs.IsGeographic() and srs.GetAuthorityCode(None) == '4326'):
        raise Exception("Layer must be in EPSG:4326 (WGS84) coordinate system")

    # Merge all polygons
    union_geom = None
    layer.ResetReading()

    for feature in layer:
        geom = feature.GetGeometryRef()
        if geom is None:
            continue

        if geom.GetGeometryType() in [ogr.wkbPolygon, ogr.wkbMultiPolygon]:
            if union_geom is None:
                union_geom = geom.Clone()
            else:
                union_geom = union_geom.Union(geom)

    if union_geom is None:
        raise Exception("No valid polygon geometries found in layer")

    # Initialize result array
    y_size, x_size = points_array.shape[:2]
    results = np.zeros((y_size, x_size), dtype=bool)

    # Determine which points to process
    if known_valid_index is not None:
        # Only process known valid points
        valid_indices = np.argwhere(known_valid_index)
        logging.info(f"Processing {len(valid_indices)} known valid points out of {y_size * x_size} total")
    else:
        # Process all points, filter out NaN during iteration
        valid_indices = [(y, x) for y in range(y_size) for x in range(x_size)]

    # Check each point
    from tqdm import tqdm
    for y, x in tqdm(valid_indices, desc="Processing points"):
        y, x = int(y), int(x)
        lon, lat = points_array[y, x]

        # Skip invalid coordinates (only when known_valid_index not provided)
        if known_valid_index is None and (np.isnan(lon) or np.isnan(lat)):
            results[y, x] = False
            continue

        point_geom = ogr.Geometry(ogr.wkbPoint)
        point_geom.SetPoint_2D(0, lon, lat)

        is_inside = point_geom.Within(union_geom) or union_geom.Contains(point_geom)
        results[y, x] = is_inside

    dataset = None
    return results


if __name__ == "__main__":
    import logging
    from pathlib import Path

    from swot_miz_eddy.paths import load_paths

    # Load paths from the path configuration, as in scripts/01_download_swot_L2.py.
    PATHS_CONFIG, PATHS_SOURCE = load_paths()
    print(f"Paths config: {PATHS_SOURCE}")
    roi_shp_path = Path(PATHS_CONFIG["download_mask_path"])
    if not roi_shp_path.is_file():
        raise FileNotFoundError(f"download_mask_path not found: {roi_shp_path}")
    roi_polygon = build_polygon(str(roi_shp_path))
    print(f'{roi_polygon = }')
