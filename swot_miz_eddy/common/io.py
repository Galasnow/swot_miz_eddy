from typing import Tuple

import numpy as np


def load_npz_data_as_tuple(npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                                   np.ndarray, np.ndarray, np.ndarray, str]:
    with np.load(npz_path) as data:
        sigma0 = data['sigma0']
        wind_speed_u = data['wind_speed_u']
        wind_speed_v = data['wind_speed_v']
        longitude = data['longitude']
        latitude = data['latitude']
        incidence_angle_in_degree = data['incidence_angle_in_degree']
        polarization = str(data['polarization'])

    return (sigma0, wind_speed_u, wind_speed_v, longitude, latitude, 
            incidence_angle_in_degree, polarization)


def load_npz_data(path: str) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


if __name__ == "__main__":
    from pathlib import Path

    from swot_miz_eddy.paths import load_paths

    PATHS_CONFIG, PATHS_SOURCE = load_paths()
    print(f"Paths config: {PATHS_SOURCE}")
    npz_dir = Path(PATHS_CONFIG["output_npz_dir"])
    npz_paths = sorted(npz_dir.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"no .npz files found in output_npz_dir: {npz_dir}")
    npz_path = npz_paths[0]
    npz_data = load_npz_data(str(npz_path))
    print(f"{npz_path = }")
    print(f'{npz_data = }')
