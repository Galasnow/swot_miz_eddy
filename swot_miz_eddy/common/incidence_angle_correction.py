import logging
import warnings

import numpy as np

# this statistics based on data from the study area for the period August 2023–July 2024
theta_min = 0.4
theta_max = 4.6
center_angle = (theta_min + theta_max) / 2.0


def calculate_incidence_angle(cross_track_distance: np.ndarray, sc_altitude: np.ndarray, latitude, long_half_shaft = 6378137, e_squre = 0.00669437999014):
    """
    # https://forum.earthdata.nasa.gov/viewtopic.php?t=7906

    # https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-docs/web-misc/swot_mission_docs/D-109532_SWOT_UserHandbook_RevA_20250311_sig-final.pdf, 
    # section 8.2.1.2

    :param cross_track_distance: Distance of sample from nadir ("cross_track_distance" in Unsmoothed / Expert file)
    :param sc_altitude: instrument altitude ("sc_altitude" in Expert file)
    :param planet_radius: WGS84 short half shaft = 6356752.314245m, long half shaft = 6378137m
    :param e_squre: square of WGS84 eccentricity = 0.00669437999013

    :return:
    """
    assert cross_track_distance.shape == sc_altitude.shape
    assert sc_altitude.shape == latitude.shape
    latitude_radius = np.radians(latitude)
    latitude_radius_sin_square = np.sin(latitude_radius) ** 2
    # R = a × sqrt(1 - e²·(2 - e²)·sin²(φ)) / sqrt(1 - e²·sin²(φ))
    geocentric_radius = long_half_shaft * np.sqrt(1 - e_squre * (2 - e_squre) * latitude_radius_sin_square) / np.sqrt(1 - e_squre * latitude_radius_sin_square)
    # or simply: geocentric_radius = 6356752.314245 / geocentric_radius = 6378137
    alpha = np.abs(cross_track_distance) / geocentric_radius
    instrument_target_range = np.sqrt(
        np.square(geocentric_radius) + np.square(geocentric_radius + sc_altitude) - 2 * geocentric_radius * (
                    geocentric_radius + sc_altitude) * np.cos(alpha))
    incidence_angle_in_radius = np.arcsin((geocentric_radius + sc_altitude) * np.sin(alpha) / instrument_target_range)
    incidence_angle_in_degree = incidence_angle_in_radius / np.pi * 180
    return incidence_angle_in_degree


def compute_gmf(theta, u10, polarization: str):
    # Ren L, et al. NRCS Recalibration and Wind Speed Retrieval for SWOT KaRIn Radar Data. Remote Sensing. 2024; 16(16):3103.
    # https://doi.org/10.3390/rs16163103

    # Table 1, SST = 1℃
    if polarization == 'VV':
        a0 = 14.6133
        a1 = -0.1665
        a2 = -0.0420
        b0 = -0.4482
        b1 = 0.0161
        b2 = 0.0014
        c0 = 0.0035
        c1 = -0.0005
        c2 = 0.0000
    elif polarization == 'HH':
        a0 = 14.6611
        a1 = -0.0226
        a2 = -0.0712
        b0 = -0.4690
        b1 = -0.0068
        b2 = 0.0045
        c0 = 0.0045
        c1 = 0.0003
        c2 = -0.0001
    else:
        raise RuntimeError(f'unrecognized polarization type: {polarization}')
    a = a0 + a1 * theta + a2 * theta * theta
    b = b0 + b1 * theta + b2 * theta * theta
    c = c0 + c1 * theta + c2 * theta * theta
    # migration from Product version C to D, see:
    # https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-docs/web-misc/swot_mission_docs/releases/SWOT_VersionD_KaRIn_Products_Release_Note_20251219.pdf
    # Table 3, Line 2
    # !! but in the Ren L's paper, the GMF should be calculated after calibration (Figure 6), so no further calibration is need
    # calibration_constant = np.pow(10, 2.5 / 10)
    # return (a + b * u10 + c * u10 * u10) / calibration_constant
    return a + b * u10 + c * u10 * u10


def mod_w(w, polarization):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'invalid value encountered in add')
        if polarization == 'VV':
            # w0 = 0.972541326227065
            w_mod = np.where(w >= 0.972541326227065, 1, -1.05726504 * w * w + 2.05646788 * w)
        elif polarization == 'HH':
            # w0 = 0.9665368372144233
            w_mod = np.where(w >= 0.9665368372144233, 1, -1.07044209 * w * w + 2.06924343 * w)
        else:
            raise RuntimeError(f'unrecognized polarization type: {polarization}')
    return w_mod


def calibrate_sigma0_brightness(sigma0: np.ndarray, wind_speed_u, wind_speed_v, 
                                polarization, cross_track_mask, incidence_angle_in_degree, 
                                output_intermediate_result=False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Calibrate brightness for a chunk of sigma0 data.

    Calibration formula:
        calibrated_pixel = (pixel / mean_of_col) * reference_value

    where reference_value is the average of means of center columns.

    Parameters:
    -----------
    sigma0_chunk : np.ndarray
        2D array of sigma0 values for a chunk (along_track, cross_track)

    Returns:
    --------
    calibrated_chunk : np.ndarray
        Calibrated sigma0 chunk
    """
    n_rows, n_cols = sigma0.shape
    data_shape = sigma0.shape

    if incidence_angle_in_degree is None:
        if cross_track_mask is None:
            logging.warning(f'no cross_track_mask provided, assume to use the start index [0, {n_cols}]')
            cross_track_mask = np.zeros(240, dtype=np.bool_)
            cross_track_mask[0: n_cols] = True
        assert n_cols == np.sum(cross_track_mask)
        logging.warning(f'no incidence_angle_in_degree provided, assume to use cross_track_mask and uniformly varying incidence angle')
        incidence_angle = np.linspace(theta_min, theta_max, 240)
        incidence_angle = incidence_angle[cross_track_mask]
        incidence_angle_array = np.broadcast_to(incidence_angle, data_shape)
    else:
        incidence_angle_array = incidence_angle_in_degree
    sigma0[sigma0 < 0] = 0

    center_angle_array = np.full_like(sigma0, center_angle)

    wind_speed = np.sqrt(wind_speed_u ** 2 + wind_speed_v ** 2)
    simulated_mask = compute_gmf(center_angle_array, wind_speed, polarization)
    actual_mask = compute_gmf(incidence_angle_array, wind_speed, polarization)

    normalize_factor = simulated_mask / actual_mask
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'divide by zero encountered in divide')
        calibrated_intermediate = sigma0 * normalize_factor

        w = actual_mask / sigma0
    w_mod = mod_w(w, polarization)
    calibrated = calibrated_intermediate * w_mod
    if not output_intermediate_result:
        return calibrated
    else:
        return calibrated, calibrated_intermediate
