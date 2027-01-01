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
Daily CARRA2 on the cells of a glacier's grid, for EBM-Firn.

A cut-out of :mod:`pism_terra.glacier.ebm_firn_carra2` is on CARRA2's own
2.5 km grid; the model runs on the ice of a 100 m grid in another
projection. This module takes the weather from the one to the other:

- :func:`ice_cells` lists the cells of a grid that carry ice, along a
  ``cell`` dimension, which is how
  :mod:`pism_terra.glacier.ebm_firn_cells` holds the columns;
- :func:`regrid` interpolates the fields of a cut-out to any points, and
  CARRA2's own surface elevation with them. It is
  :meth:`xarray.Dataset.interp` at the points' positions in CARRA2's
  projection, so bilinear between the four cells around each point, and it
  only does the work for the points asked for: a sixth of the Gulkana grid
  is ice;
- :func:`regrid_to_cells` does both and moves the fields from CARRA2's
  surface to the grid's with
  :func:`pism_terra.glacier.ebm_firn_forcing.move_to_elevation`;
- :func:`to_grid` puts values along ``cell`` back on the grid, to look at or to save.

The shortwave radiation is CARRA2's, for its own smooth terrain: no slope,
aspect or shading of the fine grid enters.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pint
import rioxarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
from pyproj import CRS, Transformer

from pism_terra.glacier import ebm_firn_forcing
from pism_terra.glacier.ebm_firn import ureg


def ice_cells(
    grid: xr.Dataset, surface: str = "surface", thickness: str = "thickness", minimum_thickness: float = 0.0
) -> xr.Dataset:
    """
    List the cells of a grid that carry ice.

    Parameters
    ----------
    grid : xarray.Dataset
        A grid along ``y`` and ``x`` with a coordinate reference system, such as a boot file.
    surface, thickness : str, optional
        Names of the surface elevation and the ice thickness.
    minimum_thickness : float, optional
        A cell carries ice where it is thicker than this, in the units of the thickness.

    Returns
    -------
    xarray.Dataset
        ``surface`` and ``thickness`` along ``cell``, in the order of the
        grid's rows, with the coordinates ``x`` and ``y`` and the indexes
        ``row`` and ``column`` into the grid. The grid's axes are ``grid_y``
        and ``grid_x`` and its reference system is the attribute ``crs_wkt``.

    Raises
    ------
    ValueError
        If no cell carries ice.
    """
    ice = grid[thickness].transpose("y", "x").values > minimum_thickness
    rows, columns = np.nonzero(ice)
    if rows.size == 0:
        raise ValueError(f"no cell has {thickness} over {minimum_thickness}")
    cells = xr.Dataset(
        {
            "surface": ("cell", grid[surface].transpose("y", "x").values[rows, columns], grid[surface].attrs),
            "thickness": ("cell", grid[thickness].transpose("y", "x").values[rows, columns], grid[thickness].attrs),
            "row": ("cell", rows),
            "column": ("cell", columns),
        },
        coords={
            "x": ("cell", grid["x"].values[columns]),
            "y": ("cell", grid["y"].values[rows]),
            "grid_x": grid["x"].values,
            "grid_y": grid["y"].values,
        },
        attrs={"crs_wkt": grid.rio.crs.to_wkt()},
    )
    for name in ("surface", "thickness"):
        cells[name].attrs.pop("grid_mapping", None)
    return cells


def to_grid(values: xr.DataArray, cells: xr.Dataset) -> xr.DataArray:
    """
    Put values along ``cell`` back on the grid.

    Parameters
    ----------
    values : xarray.DataArray
        Values with a ``cell`` dimension, in the order of ``cells``.
    cells : xarray.Dataset
        The cells, from :func:`ice_cells`.

    Returns
    -------
    xarray.DataArray
        The values along ``y`` and ``x`` in place of ``cell``, NaN where there is no ice.
    """
    bare = values.pint.dequantify() if values.pint.units is not None else values
    bare = bare.transpose(..., "cell")
    shape = bare.shape[:-1] + (cells.sizes["grid_y"], cells.sizes["grid_x"])
    filled = np.full(shape, np.nan, dtype=np.result_type(bare.dtype, np.float32))
    filled[..., cells["row"].values, cells["column"].values] = bare.values
    coords = {name: bare.coords[name] for name in bare.dims[:-1] if name in bare.coords}
    coords.update(y=cells["grid_y"].values, x=cells["grid_x"].values)
    gridded = xr.DataArray(filled, dims=bare.dims[:-1] + ("y", "x"), coords=coords, attrs=bare.attrs, name=bare.name)
    return gridded.rio.write_crs(cells.attrs["crs_wkt"])


def regrid(cutout: xr.Dataset, x: xr.DataArray, y: xr.DataArray, crs: CRS | str) -> xr.Dataset:
    """
    Interpolate the fields of a daily CARRA2 cut-out to points.

    Parameters
    ----------
    cutout : xarray.Dataset
        A cut-out of :mod:`pism_terra.glacier.ebm_firn_carra2`, opened with
        ``decode_coords="all"``; with dask chunks the work is put off.
    x, y : xarray.DataArray
        Positions of the points, which share their dimensions: along
        ``cell`` for a list, along ``y`` and ``x`` for a grid.
    crs : pyproj.CRS or str
        Reference system of the positions.

    Returns
    -------
    xarray.Dataset
        The fields of :data:`pism_terra.glacier.ebm_firn_forcing.DAILY_UNITS`,
        quantified, along ``time`` and the points' dimensions, and CARRA2's
        surface elevation at the points as ``orography``.

    Raises
    ------
    ValueError
        If a point is outside the centres of the cut-out's outer cells.
    """
    here = Transformer.from_crs(CRS.from_user_input(crs), cutout.rio.crs, always_xy=True)
    east, north = here.transform(np.asarray(x.values, dtype="float64"), np.asarray(y.values, dtype="float64"))
    inside = (
        (east >= float(cutout["x"].min()))
        & (east <= float(cutout["x"].max()))
        & (north >= float(cutout["y"].min()))
        & (north <= float(cutout["y"].max()))
    )
    if not inside.all():
        raise ValueError(f"{int((~inside).sum())} of {inside.size} points are outside the cut-out")
    names = list(ebm_firn_forcing.DAILY_UNITS) + ["orography"]
    source = cutout[names].drop_vars(["latitude", "longitude", "spatial_ref"], errors="ignore").sortby(["x", "y"])
    at = source.interp(x=xr.DataArray(east, dims=x.dims), y=xr.DataArray(north, dims=x.dims), method="linear")
    at = at.drop_vars(["x", "y"]).assign_coords({name: x.coords[name] for name in x.coords})
    for name in names:
        at[name].attrs = {"units": cutout[name].attrs["units"]}
        at[name].encoding.pop("grid_mapping", None)
    at = at.pint.quantify()
    for name, units in ebm_firn_forcing.DAILY_UNITS.items():
        at[name] = at[name].pint.to(units)
    return at


def regrid_to_cells(
    cutout: xr.Dataset | Path | str,
    cells: xr.Dataset,
    lapse_rate: pint.Quantity = ureg.Quantity(6.5, "delta_degC / km"),
    longwave_gradient: pint.Quantity = ureg.Quantity(0.0, "W m^-2 km^-1"),
    precipitation_gradient: pint.Quantity = ureg.Quantity(0.0, "km^-1"),
) -> xr.Dataset:
    """
    Take daily CARRA2 to the ice of a grid, at the grid's own surface.

    Parameters
    ----------
    cutout : xarray.Dataset or Path or str
        A cut-out of :mod:`pism_terra.glacier.ebm_firn_carra2`, or its file.
    cells : xarray.Dataset
        The cells, from :func:`ice_cells`.
    lapse_rate : pint.Quantity, optional
        Decrease of air temperature with elevation.
    longwave_gradient : pint.Quantity, optional
        Change of the longwave radiation with elevation; negative where it falls.
    precipitation_gradient : pint.Quantity, optional
        Relative change of the precipitation with elevation.

    Returns
    -------
    xarray.Dataset
        The fields of :data:`pism_terra.glacier.ebm_firn_forcing.DAILY_UNITS`,
        quantified, along ``time`` and ``cell``, moved from CARRA2's surface
        (``orography``) to the grid's (``surface``).
    """
    if not isinstance(cutout, xr.Dataset):
        with xr.open_dataset(cutout, decode_coords="all") as opened:
            cutout = opened.load()
    at = regrid(cutout, cells["x"], cells["y"], cells.attrs["crs_wkt"])
    surface = cells["surface"].pint.quantify(cells["surface"].attrs.get("units", "m"))
    moved = ebm_firn_forcing.move_to_elevation(
        at, at["orography"], surface, lapse_rate, longwave_gradient, precipitation_gradient
    )
    moved["surface"] = surface
    return moved
