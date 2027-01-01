# Copyright (C) 2026 Andy Aschwanden
#
# This file is part of pism-terra.
#
# PISM-TERRA is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation; either version 3 of the License, or (at your option) any later
# version.
#
# PISM-TERRA is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License
# along with PISM; if not, write to the Free Software


"""
Tests of the regridding of daily CARRA2 to the cells of a glacier's grid.
"""

import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.enums import Resampling

from pism_terra.glacier import ebm_firn_forcing, ebm_firn_regrid
from pism_terra.glacier.ebm_firn import ureg

CARRA2 = CRS.from_proj4("+proj=stere +lat_0=90 +lat_ts=90 +lon_0=-30 +R=6371229 +units=m +no_defs")
ALASKA = CRS.from_epsg(5936)
DAYS = pd.date_range("2004-06-01", periods=3, freq="D")


def cutout() -> xr.Dataset:
    """
    Make a small daily cut-out around Gulkana Glacier.

    Returns
    -------
    xarray.Dataset
        Fields that are planes in CARRA2's projection, so that bilinear
        interpolation returns them exactly, on eight by eight cells.
    """
    x0, y0 = Transformer.from_crs("EPSG:4326", CARRA2, always_xy=True).transform(-145.4, 63.28)
    x = x0 + 2500.0 * np.arange(-4, 4)
    y = y0 + 2500.0 * np.arange(-4, 4)
    plane = (x[None, :] - x0) / 2500.0 + 2.0 * (y[:, None] - y0) / 2500.0
    day = np.arange(len(DAYS), dtype="float64")[:, None, None]

    def field(values: np.ndarray, units: str) -> tuple:
        """
        Describe a variable of the cut-out.

        Parameters
        ----------
        values : numpy.ndarray
            Values along time, y and x.
        units : str
            Units, as the cut-out writes them.

        Returns
        -------
        tuple
            Dimensions, values and attributes.
        """
        return (("time", "y", "x"), (values + 0.0 * day).astype("float32"), {"units": units})

    ds = xr.Dataset(
        {
            "air_temp": field(270.0 + 0.5 * plane + day, "K"),
            "relative_humidity": field(80.0 + plane, "%"),
            "surface_pressure": field(82000.0 + 100.0 * plane, "Pa"),
            "wind_speed": field(5.0 + 0.1 * plane, "m s**-1"),
            "precipitation": field(10.0 + 0.2 * plane, "kg m-2 day-1"),
            "shortwave_down": field(200.0 + plane, "W m-2"),
            "longwave_down": field(280.0 + plane, "W m-2"),
            "orography": (("y", "x"), (1500.0 + 40.0 * plane).astype("float32"), {"units": "m"}),
        },
        coords={"time": DAYS, "y": y, "x": x},
    )
    return ds.rio.write_crs(CARRA2)


def grid() -> xr.Dataset:
    """
    Make a 100 m grid inside the cut-out with ice on part of it.

    Returns
    -------
    xarray.Dataset
        ``surface`` and ``thickness`` along ``y`` and ``x``, y falling as in a raster.
    """
    x0, y0 = Transformer.from_crs("EPSG:4326", ALASKA, always_xy=True).transform(-145.4, 63.28)
    x = x0 + 100.0 * np.arange(-20, 20)
    y = y0 + 100.0 * np.arange(15, -15, -1)
    surface = 1400.0 + 0.1 * (x[None, :] - x0) + 0.0 * y[:, None]
    thickness = np.where((np.abs(x[None, :] - x0) < 1000.0) & (np.abs(y[:, None] - y0) < 800.0), 120.0, 0.0)
    ds = xr.Dataset(
        {
            "surface": (("y", "x"), surface.astype("float32"), {"units": "m"}),
            "thickness": (("y", "x"), thickness.astype("float32"), {"units": "m"}),
        },
        coords={"y": y, "x": x},
    )
    return ds.rio.write_crs(ALASKA)


def test_ice_cells_and_back_to_the_grid():
    """
    List the ice of a grid and put values along the cells back on it.
    """
    target = grid()
    cells = ebm_firn_regrid.ice_cells(target)
    ice = target["thickness"].values > 0.0
    assert cells.sizes["cell"] == int(ice.sum()) == 19 * 15
    np.testing.assert_array_equal(cells["surface"].values, target["surface"].values[ice])
    np.testing.assert_array_equal(cells["x"].values, np.broadcast_to(target["x"].values, ice.shape)[ice])

    back = ebm_firn_regrid.to_grid(cells["surface"], cells)
    assert back.dims == ("y", "x") and back.rio.crs == ALASKA
    np.testing.assert_array_equal(np.isfinite(back.values), ice)
    np.testing.assert_array_equal(back.values[ice], target["surface"].values[ice])
    stacked = ebm_firn_regrid.to_grid(cells["surface"].expand_dims(time=DAYS), cells)
    assert stacked.dims == ("time", "y", "x") and stacked.sizes["time"] == 3

    with pytest.raises(ValueError, match="no cell has thickness over 500"):
        ebm_firn_regrid.ice_cells(target, minimum_thickness=500.0)


def test_regrid_is_bilinear_in_the_projection_of_carra2():
    """
    Interpolate planes exactly and agree with GDAL's bilinear warp.
    """
    source, target = cutout(), grid()
    cells = ebm_firn_regrid.ice_cells(target)
    at = ebm_firn_regrid.regrid(source, cells["x"], cells["y"], ALASKA)
    assert at["air_temp"].dims == ("time", "cell") and at["air_temp"].dtype == np.float32
    assert str(at["precipitation"].pint.units) == "kilogram / day / meter ** 2"

    east, north = Transformer.from_crs(ALASKA, CARRA2, always_xy=True).transform(cells["x"].values, cells["y"].values)
    x0, y0 = float(source["x"][4]), float(source["y"][4])
    plane = (east - x0) / 2500.0 + 2.0 * (north - y0) / 2500.0
    bare = at.pint.dequantify()
    np.testing.assert_allclose(bare["orography"], 1500.0 + 40.0 * plane, atol=1e-2)
    np.testing.assert_allclose(bare["air_temp"].isel(time=2), 272.0 + 0.5 * plane, atol=1e-3)

    warped = source["orography"].rio.reproject_match(target["surface"], resampling=Resampling.bilinear)
    np.testing.assert_allclose(bare["orography"], warped.values[cells["row"].values, cells["column"].values], atol=0.05)

    # A grid in place of a list: the points' dimensions are kept.
    xx, yy = xr.broadcast(target["x"], target["y"])
    on_grid = ebm_firn_regrid.regrid(source, xx.transpose("y", "x"), yy.transpose("y", "x"), ALASKA)
    assert on_grid["air_temp"].dims == ("time", "y", "x")

    far = cells["x"] + 50000.0
    with pytest.raises(ValueError, match="285 of 285 points are outside the cut-out"):
        ebm_firn_regrid.regrid(source, far, cells["y"], ALASKA)


def test_regrid_to_cells_moves_the_weather_to_the_surface_of_the_grid(tmp_path):
    """
    Read a cut-out from its file and correct for the elevation difference.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    source, target = cutout(), grid()
    path = tmp_path / "carra2_daily.nc"
    source.to_netcdf(path)
    cells = ebm_firn_regrid.ice_cells(target)
    raw = ebm_firn_regrid.regrid(source, cells["x"], cells["y"], ALASKA).pint.dequantify()
    moved = ebm_firn_regrid.regrid_to_cells(
        path,
        cells,
        lapse_rate=ureg.Quantity(5.0, "delta_degC / km"),
        longwave_gradient=ureg.Quantity(-30.0, "W m^-2 km^-1"),
        precipitation_gradient=ureg.Quantity(0.5, "km^-1"),
    ).pint.dequantify()
    assert set(ebm_firn_forcing.DAILY_UNITS) <= set(moved.data_vars)
    rise = (moved["surface"] - raw["orography"]).values
    # The grid is below CARRA2's surface on one side and above it on the other.
    assert rise.min() < -100.0 and rise.max() > 10.0
    np.testing.assert_allclose(
        moved["air_temp"] - raw["air_temp"], np.broadcast_to(-0.005 * rise, (3, rise.size)), atol=2e-3
    )
    np.testing.assert_allclose(
        moved["surface_pressure"] / raw["surface_pressure"],
        np.broadcast_to(np.exp(-rise / 8000.0), (3, rise.size)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        moved["longwave_down"] - raw["longwave_down"], np.broadcast_to(-0.03 * rise, (3, rise.size)), atol=2e-3
    )
    np.testing.assert_allclose(
        moved["precipitation"] / raw["precipitation"], np.broadcast_to(1.0 + 5e-4 * rise, (3, rise.size)), rtol=1e-5
    )
    for name in ("relative_humidity", "wind_speed", "shortwave_down"):
        np.testing.assert_array_equal(moved[name], raw[name])

    # Without gradients the radiation and the precipitation are CARRA2's.
    plain = ebm_firn_regrid.regrid_to_cells(source, cells).pint.dequantify()
    np.testing.assert_array_equal(plain["longwave_down"], raw["longwave_down"])
    np.testing.assert_array_equal(plain["precipitation"], raw["precipitation"])
    np.testing.assert_allclose(
        plain["air_temp"] - raw["air_temp"], np.broadcast_to(-0.0065 * rise, (3, rise.size)), atol=2e-3
    )
