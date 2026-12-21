from typing import List
from osgeo import ogr
ogr.UseExceptions()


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
