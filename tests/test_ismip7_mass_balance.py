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
Tests for :mod:`pism_terra.ismip7.greenland.mass_balance`.

A miniature submission tree on disk -- two GCMs, a historical and one
pathway each, one of the files empty as a run in flight leaves it -- and two
square basins whose integrals are known, covering:

- listing the tree and skipping the empty file;
- opening it as one ensemble on ``(gcm_id, ssp_id)``;
- the one-pass basin integration against sums done by hand, its units,
  the outline area and the whole-domain total;
- the mass balance and its cumulative series through the driver, and the
  files it writes.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cftime
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from pism_terra.ismip7.greenland import mass_balance as mb
from pism_terra.processing import onto_standard_calendar

#: Grid: 10 x 8 cells of 1 km, EPSG:3413.
NX, NY, DX = 10, 8, 1000.0
X = -100_000.0 + DX * np.arange(NX)
Y = -1_000_000.0 - DX * np.arange(NY)

#: Two basins: the left 4 columns and the right 6 columns, in cells.
BASINS = {"GIS_W": (0, 4), "GIS_E": (4, 10)}

#: Flux per cell, kg m-2 s-1, keyed by (gcm, pathway, variable).
LEVELS = {
    ("CESM2-WACCM", "historical", "acabf"): 1.0,
    ("CESM2-WACCM", "historical", "ligroundf"): -0.5,
    ("MRI-ESM2-0", "historical", "acabf"): 2.0,
    ("MRI-ESM2-0", "historical", "ligroundf"): -1.0,
    ("CESM2-WACCM", "ssp585", "acabf"): 3.0,
    ("CESM2-WACCM", "ssp585", "ligroundf"): -2.0,
    ("OCX", "OCX", "acabf"): 4.0,
    ("OCX", "OCX", "ligroundf"): -3.0,
}
COUNTERS = {
    ("CESM2-WACCM", "historical"): "C001",
    ("MRI-ESM2-0", "historical"): "C002",
    ("CESM2-WACCM", "ssp585"): "C007",
    ("OCX", "OCX"): "C011",
}
#: The OCX reanalysis run overlaps both the historical and the projection
#: years, which is what makes combining by coordinates impossible.
YEARS = {"historical": (2013, 2014), "ssp585": (2015, 2016), "OCX": (2014, 2015)}


def write_tree(root: Path) -> Path:
    """
    Write the miniature submission tree.

    Parameters
    ----------
    root : pathlib.Path
        The run's ``output`` directory to create.

    Returns
    -------
    pathlib.Path
        ``root``.
    """
    for (gcm, ssp, var), level in LEVELS.items():
        counter = COUNTERS[(gcm, ssp)]
        first, last = YEARS[ssp]
        time = pd.to_datetime([f"{year}-07-01" for year in range(first, last + 1)])
        data = np.full((time.size, NY, NX), level, dtype="float32")
        ds = xr.Dataset(
            {var: (("time", "y", "x"), data, {"units": "kg m-2 s-1"})},
            coords={"time": time, "y": Y, "x": X},
        )
        ds["mapping"] = ((), np.int8(0), {"grid_mapping_name": "polar_stereographic", "proj_params": "EPSG:3413"})
        ds[var].attrs["grid_mapping"] = "mapping"
        directory = root.joinpath(*mb.DEFAULT_TREE, counter)
        directory.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(directory / f"{var}_GrIS_UAF_PISM_m001_{gcm}_f001_{ssp}_{counter}_{first}-{last}.nc")
    # A run in flight: the file exists but has no records yet.
    empty = xr.Dataset({"acabf": (("time", "y", "x"), np.zeros((0, NY, NX), "float32"))}, coords={"y": Y, "x": X})
    empty.to_netcdf(
        root.joinpath(*mb.DEFAULT_TREE, "C007") / "acabf_GrIS_UAF_PISM_m001_MRI-ESM2-0_f001_ssp585_C008_2015-2299.nc"
    )
    return root


def outline() -> gpd.GeoDataFrame:
    """
    The two square basins as an outline in the grid's CRS.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per basin with a ``glacier_id`` column.
    """
    half = DX / 2
    boxes = [box(X[c0] - half, Y[-1] - half, X[c1 - 1] + half, Y[0] + half) for c0, c1 in BASINS.values()]
    return gpd.GeoDataFrame({"glacier_id": list(BASINS)}, geometry=boxes, crs="EPSG:3413")


@pytest.fixture(name="tree")
def fixture_tree(tmp_path: Path) -> Path:
    """
    The miniature submission tree.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.

    Returns
    -------
    pathlib.Path
        The run's ``output`` directory.
    """
    return write_tree(tmp_path / "output")


def test_wildcard_root_collects_several_job_directories(tmp_path: Path):
    """
    A cloud project keeps one directory per job; a wildcard root gathers them all and finds the observations.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    write_tree(tmp_path / "job-a" / "output")
    # Move the second GCM into its own job directory, as the cloud lays it out.
    c002 = tmp_path / "job-a" / "output" / Path(*mb.DEFAULT_TREE) / "C002"
    target = tmp_path / "job-b" / "output" / Path(*mb.DEFAULT_TREE) / "C002"
    target.parent.mkdir(parents=True)
    c002.rename(target)
    (tmp_path / "job-b" / "output" / "observations").mkdir()
    outline().to_file(tmp_path / "job-b" / "output" / "observations" / mb.DEFAULT_OUTLINE)

    root = str(tmp_path / "*" / "output")
    found = mb.find_files(root, ["acabf"])
    # <job>/output/GrIS/UAF/PISM/CORE/<counter>/<file>: the job is six levels up.
    assert {Path(f).parents[6].name for f in found} == {"job-a", "job-b"}
    assert mb.resolve_outline(root, None) == str(tmp_path / "job-b" / "output" / "observations" / mb.DEFAULT_OUTLINE)
    assert mb.first_match(root, "observations/nothing.nc") is None
    ds = mb.open_submission(found)
    assert sorted(ds["gcm_id"].values) == ["CESM2-WACCM", "MRI-ESM2-0", "OCX"]
    with pytest.raises(FileNotFoundError, match="no lithk files"):
        mb.find_files(root, ["lithk"])


def test_a_run_past_2262_keeps_one_datetime_axis(tree: Path):
    """
    A run past 2262, where nanosecond dates end, still stacks with the rest as datetime64.

    Decoded to nanoseconds such a file comes back as cftime while the others
    stay datetime64, and the combined time axis then mixes types that
    cannot be compared, which broke the regional series.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    years = [2290, 2291]
    # pandas cannot hold these dates at nanoseconds, so the times are written
    # as numbers, as PISM writes them.
    days = [(datetime(year, 7, 1) - datetime(1850, 1, 1)).days for year in years]
    for var, level in (("acabf", 5.0), ("ligroundf", -4.0)):
        ds = xr.Dataset(
            {var: (("time", "y", "x"), np.full((2, NY, NX), level, "float32"), {"units": "kg m-2 s-1"})},
            coords={"y": Y, "x": X},
        )
        ds["time"] = ("time", np.array(days, dtype="float64"), {"units": "days since 1850-01-01"})
        ds["mapping"] = ((), np.int8(0), {"grid_mapping_name": "polar_stereographic", "proj_params": "EPSG:3413"})
        ds[var].attrs["grid_mapping"] = "mapping"
        directory = tree.joinpath(*mb.DEFAULT_TREE, "C006")
        directory.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(directory / f"{var}_GrIS_UAF_PISM_m001_MRI-ESM2-0_f001_ssp126_C006_2290-2291.nc")

    ensemble = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    assert np.issubdtype(ensemble["time"].dtype, np.datetime64)
    years_found = ensemble["time"].dt.year.values
    assert years_found.min() == 2013 and years_found.max() == 2291

    regions = mb.compute_regions(ensemble, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    late = regions["mass_balance"].sel(gcm_id="MRI-ESM2-0", ssp_id="ssp126", region="GIS_W").dropna("time")
    # The historical run of the GCM is spliced in front of the projection.
    assert list(late["time"].dt.year.values) == [2013, 2014] + years


def write_yearly(
    tree: Path, counter: str, ssp: str, calendar: str, years: tuple[int, int], *, bounds: bool = True
) -> None:
    """
    Write a CESM2-WACCM run as PISM does: yearly fluxes stamped mid-year, in numbers.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    counter : str
        Directory the run goes to.
    ssp : str
        Pathway.
    calendar : str
        CF calendar of the time axis.
    years : tuple of int
        First year and the year after the last.
    bounds : bool, optional
        Write ``time_bounds``.
    """
    units = "seconds since 1850-01-01"
    edges = cftime.date2num([cftime.datetime(y, 1, 1, calendar=calendar) for y in range(*years)], units, calendar)
    last = cftime.date2num(cftime.datetime(years[1], 1, 1, calendar=calendar), units, calendar)
    edges = np.append(edges, last).astype("float64")
    directory = tree.joinpath(*mb.DEFAULT_TREE, counter)
    directory.mkdir(parents=True, exist_ok=True)
    for var, level in (("acabf", 3.0), ("ligroundf", -2.0)):
        data = np.full((edges.size - 1, NY, NX), level, "float32")
        ds = xr.Dataset({var: (("time", "y", "x"), data, {"units": "kg m-2 s-1"})}, coords={"y": Y, "x": X})
        attrs = {"units": units, "calendar": calendar}
        if bounds:
            attrs["bounds"] = "time_bounds"
            ds["time_bounds"] = (("time", "nv"), np.stack([edges[:-1], edges[1:]], axis=1))
        ds["time"] = ("time", 0.5 * (edges[:-1] + edges[1:]), attrs)
        ds["mapping"] = ((), np.int8(0), {"grid_mapping_name": "polar_stereographic", "proj_params": "EPSG:3413"})
        ds[var].attrs["grid_mapping"] = "mapping"
        ds.to_netcdf(directory / f"{var}_GrIS_UAF_PISM_m001_CESM2-WACCM_f001_{ssp}_{counter}_{years[0]}-{years[1]}.nc")


def test_runs_on_either_calendar_share_one_time_axis(tmp_path: Path):
    """
    A 365_day run gives the same series as a standard one, next to it or on its own.

    Mid-year differs by twelve hours between the calendars in a leap year.
    Left that way the records of the two runs interleave, and a yearly rate
    is accumulated over the twelve hours to the other run's record.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    tree = tmp_path / "output"
    write_yearly(tree, "C005", "ssp126", "standard", (2015, 2301))
    write_yearly(tree, "C007", "ssp585", "365_day", (2015, 2301))
    fluxes = ["acabf", "ligroundf"]

    ensemble = mb.open_submission(mb.find_files(str(tree), fluxes))
    assert np.issubdtype(ensemble["time"].dtype, np.datetime64)
    np.testing.assert_array_equal(ensemble["time"].dt.year, np.arange(2015, 2301))
    regions = mb.compute_regions(ensemble, outline(), variables=fluxes, reference_year="2015")
    series = regions["cumulative_mass_balance"].sel(gcm_id="CESM2-WACCM", region="GIS_W")
    assert series.notnull().all() and float(series.sel(ssp_id="ssp126")[-1]) != 0.0
    np.testing.assert_array_equal(series.sel(ssp_id="ssp585"), series.sel(ssp_id="ssp126"))

    alone = mb.open_submission([f for f in mb.find_files(str(tree), fluxes) if "C007" in f])
    regions = mb.compute_regions(alone, outline(), variables=fluxes, reference_year="2015")
    np.testing.assert_array_equal(regions["cumulative_mass_balance"].sel(region="GIS_W").squeeze(), series[0])


def test_onto_standard_calendar_without_bounds_and_with_impossible_dates(tmp_path: Path):
    """
    Without bounds a stamp keeps its calendar date; a date with no counterpart is an error.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    write_yearly(tmp_path, "C007", "ssp585", "365_day", (2016, 2017), bounds=False)
    ds = mb.open_submission(mb.find_files(str(tmp_path), ["acabf"]))
    assert ds["time"].values[0] == np.datetime64("2016-07-02T12:00:00")

    february = xr.Dataset(coords={"time": [cftime.Datetime360Day(2015, 2, 30)]})
    with pytest.raises(ValueError, match="360_day date does not exist"):
        onto_standard_calendar(february)
    standard = xr.Dataset(coords={"time": pd.to_datetime(["2015-01-01"])})
    assert onto_standard_calendar(standard) is standard


def test_find_files_lists_the_tree(tree: Path):
    """
    Every file of the requested variables is found, in name order, as a plain path.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    found = mb.find_files(str(tree), ["acabf", "ligroundf"])
    assert len(found) == 9
    assert all(not f.startswith("file://") for f in found)
    with pytest.raises(FileNotFoundError):
        mb.find_files(str(tree), ["lithk"])


def test_open_submission_skips_empty_files_and_stacks_gcm_and_pathway(tree: Path):
    """
    The empty file is dropped and the rest become one lazy ensemble on (gcm_id, ssp_id).

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    assert set(ds.data_vars) >= {"acabf", "ligroundf"}
    assert sorted(ds["gcm_id"].values) == ["CESM2-WACCM", "MRI-ESM2-0", "OCX"]
    assert sorted(ds["ssp_id"].values) == ["OCX", "historical", "ssp585"]
    assert ds.sizes["time"] == 4
    assert list(ds["time"].dt.year.values) == [2013, 2014, 2015, 2016], "one sorted time axis"
    assert ds["acabf"].chunks is not None, "still lazy"
    # A pathway a GCM never ran is missing, not zero; so is an instant a run does not cover.
    assert np.isnan(ds["acabf"].sel(gcm_id="MRI-ESM2-0", ssp_id="ssp585").values).all()
    ocx = ds["acabf"].sel(gcm_id="OCX", ssp_id="OCX").isel(y=0, x=0).values
    np.testing.assert_array_equal(np.isnan(ocx), [True, False, False, True])
    with pytest.raises(FileNotFoundError):
        mb.open_submission(
            [
                str(
                    tree.joinpath(*mb.DEFAULT_TREE, "C007")
                    / "acabf_GrIS_UAF_PISM_m001_MRI-ESM2-0_f001_ssp585_C008_2015-2299.nc"
                )
            ]
        )


def test_regional_sums_match_sums_done_by_hand(tree: Path):
    """
    Each basin's integral is level x cells x cell area, with the area and the total appended.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    sums = mb.regional_sums(ds, outline()).compute()
    assert list(sums["region"].values) == ["GIS_W", "GIS_E", mb.TOTAL_REGION]
    assert sums["acabf"].attrs["units"] == "kg / s"
    for (gcm, ssp, var), level in LEVELS.items():
        for name, (c0, c1) in BASINS.items():
            expected = level * (c1 - c0) * NY * DX * DX
            np.testing.assert_allclose(sums[var].sel(gcm_id=gcm, ssp_id=ssp, region=name).dropna("time"), expected)
        total = sums[var].sel(gcm_id=gcm, ssp_id=ssp, region=mb.TOTAL_REGION).dropna("time")
        np.testing.assert_allclose(total, level * NX * NY * DX * DX)
    np.testing.assert_allclose(sums["area"].sel(region="GIS_W"), 4 * NY * DX * DX)
    assert "mapping" not in sums.variables


def test_compute_regions_builds_the_mass_balance(tree: Path):
    """
    The fluxes come out in Gt/yr, the mass balance is their sum, the cumulative series is zero at the reference year.

    Each GCM's historical run is prepended to its pathways, so the
    historical pathway itself is gone and ssp585 runs from 2013 on.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    regions = mb.compute_regions(ds, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    assert regions["acabf"].attrs["units"] == mb.FLUX_UNITS
    assert list(regions["ssp_id"].values) == ["OCX", "ssp585"]
    cesm = regions.sel(gcm_id="CESM2-WACCM", ssp_id="ssp585", region="GIS_W")
    # 2013 is the historical run: 1 kg m-2 s-1 over 4 x 8 km^2 = 32e6 kg/s
    # = 32e6 * 3.15576e7 s/yr / 1e12 kg/Gt; 2015 is the projection at 3 kg m-2 s-1.
    gt_per_year = 32e6 * 3.15576e7 / 1e12
    np.testing.assert_allclose(cesm["acabf"].sel(time="2013"), gt_per_year, rtol=1e-3)
    np.testing.assert_allclose(cesm["acabf"].sel(time="2015"), 3 * gt_per_year, rtol=1e-3)
    assert cesm["cumulative_mass_balance"].notnull().all()
    np.testing.assert_allclose(regions["mass_balance"], regions["acabf"] + regions["ligroundf"])
    np.testing.assert_allclose(cesm["cumulative_mass_balance"].sel(time="2013"), 0.0, atol=1e-9)
    # MRI-ESM2-0 has only its historical run, which ends in 2014; the years
    # beyond it stay missing rather than repeating the last value.
    mri = regions["cumulative_mass_balance"].sel(gcm_id="MRI-ESM2-0", ssp_id="ssp585")
    assert mri.sel(time=slice("2015", None)).isnull().all()
    assert mri.sel(time=slice(None, "2014")).notnull().all()
    # Without splicing the pathways stay as run.
    as_run = mb.compute_regions(ds, outline(), variables=["acabf", "ligroundf"], reference_year="2013", splice=False)
    assert "historical" in as_run["ssp_id"].values
    assert as_run["acabf"].sel(gcm_id="CESM2-WACCM", ssp_id="ssp585", time="2013").isnull().all()


def test_compute_regions_integrates_the_requested_fluxes_only(tree: Path):
    """
    A gridded field that was not asked for is neither integrated nor returned.

    A PISM spatial file holds dozens of fields next to the three fluxes; each
    one integrated is another pass over the data.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    ds["bmelt"] = ds["acabf"].assign_attrs(units="m year-1")
    asked = mb.compute_regions(ds, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    assert "bmelt" not in asked
    plain = mb.compute_regions(
        ds.drop_vars("bmelt"), outline(), variables=["acabf", "ligroundf"], reference_year="2013"
    )
    xr.testing.assert_identical(asked, plain)
    with pytest.raises(ValueError, match="none of .*libmassbfgr.* among the gridded fields"):
        mb.compute_regions(ds, outline(), variables=["libmassbfgr"], reference_year="2013")


def test_cell_weight_follows_the_units():
    """
    A flux per unit area is weighted by the cell area, a per-cell total is not.
    """
    assert mb.cell_weight("kg m-2 s-1", 4.0) == (4.0, "kg / s")
    assert mb.cell_weight("Gt year^-1", 4.0) == (1.0, "Gt year^-1")
    assert mb.cell_weight("kg s-1", 4.0) == (1.0, "kg s-1")
    # Neither: integrated over the area, as a thickness is to a volume.
    assert mb.cell_weight("m", 4.0) == (4.0, "m ** 3")
    assert mb.cell_weight(None, 4.0) == (4.0, None)
    # Without a target every field is taken per unit area.
    assert mb.cell_weight("Gt year^-1", 4.0, target=None)[0] == 4.0


@pytest.mark.parametrize("chunks", [{"time": 1, "y": -1, "x": -1}, {"time": 1, "y": 2, "x": -1}, None])
def test_the_input_units_do_not_matter(tree: Path, chunks: dict[str, int] | None):
    """
    The same flux gives the same series per unit area and as PISM writes it, per cell.

    PISM's ``tendency_of_ice_mass_due_to_*`` fields hold each cell's total in
    ``Gt year^-1``. Weighted by the cell area like a flux per unit area they
    came out 3 million times too large at 1800 m, in units nothing converts.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    chunks : dict or None
        How the grid is chunked: whole, split, or in memory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]), chunks=chunks)
    if chunks is None:
        ds = ds.compute()
    per_area = mb.compute_regions(ds, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    # kg m-2 s-1 x cell area = kg s-1 per cell, written in PISM's units.
    gt_per_year = DX * DX * 3.15576e7 / 1e12
    per_cell = ds.copy()
    for var in ("acabf", "ligroundf"):
        per_cell[var] = (ds[var] * gt_per_year).assign_attrs(ds[var].attrs, units="Gt year^-1")
    regions = mb.compute_regions(per_cell, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    assert regions["acabf"].attrs["units"] == mb.FLUX_UNITS
    for var in ("acabf", "ligroundf", "mass_balance", "cumulative_mass_balance"):
        np.testing.assert_allclose(regions[var], per_area[var], rtol=1e-5)


def test_a_term_that_is_no_mass_flux_is_refused(tree: Path):
    """
    A melt rate in m/yr cannot be added to the mass balance, and is not added silently.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    ds["bmelt"] = ds["ligroundf"].assign_attrs(units="m year^-1")
    with pytest.raises(ValueError, match=r"cannot bring \{'bmelt': 'm \*\* 3 / .*'\} to Gt year-1"):
        mb.compute_regions(ds, outline(), variables=["acabf", "bmelt"], reference_year="2013")
    ds["bmelt"].attrs.pop("units")
    with pytest.raises(ValueError, match=r"cannot bring \{'bmelt': None\}"):
        mb.compute_regions(ds, outline(), variables=["acabf", "bmelt"], reference_year="2013")


def staged_mankoff(path: Path) -> Path:
    """
    Write a Mankoff product like the staged one: yearly to 1986, daily after.

    The mass balance is the day of the month in Gt/yr, so a monthly mean is
    (days + 1) / 2, and the cumulative series counts the records.

    Parameters
    ----------
    path : pathlib.Path
        File to write.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    time = pd.date_range("1980", "1985", freq="YS").append(pd.date_range("1986-01-01", "1988-12-31", freq="D"))
    regions = ["NE", "GIS"]
    stamps = time.values
    days = (stamps.astype("datetime64[D]") - stamps.astype("datetime64[M]")).astype("float32") + 1
    rate = np.repeat(days[:, None], len(regions), axis=1)
    total = np.repeat(np.arange(len(time), dtype="float64")[:, None], len(regions), axis=1)
    xr.Dataset(
        {
            "mass_balance": (("time", "region"), rate, {"units": "gigametric_ton / year"}),
            "cumulative_mass_balance": (("time", "region"), total, {"units": "gigametric_ton"}),
            "cumulative_mass_balance_uncertainty": (("time", "region"), total / 10, {"units": "gigametric_ton"}),
        },
        coords={"time": time, "region": regions},
    ).to_netcdf(path, engine="h5netcdf")
    return path


def test_load_mankoff_on_yearly_and_monthly_bins(tmp_path: Path):
    """
    The record comes on yearly bins by default and on monthly ones on request, between the years asked for.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    url = str(staged_mankoff(tmp_path / "mankoff.nc"))
    variables = mb.MANKOFF_CUMULATIVE + mb.MANKOFF_FLUXES
    yearly = mb.load_mankoff(url, reference_year="1987", start_year="1984", end_year="1987", variables=variables)
    assert list(yearly["region"].values) == ["GIS_NE", "GIS_GIS"]
    assert list(yearly["time"].dt.year.values) == [1984, 1985, 1986, 1987]
    assert yearly["mass_balance"].attrs["units"] == mb.FLUX_UNITS
    assert yearly["cumulative_mass_balance"].attrs["units"] == "Gt"
    np.testing.assert_allclose(yearly["cumulative_mass_balance"].sel(time="1987"), 0.0, atol=1e-9)
    # Accumulated from the binned rate, like the model's: the days of the month
    # of 1986 add up to 5738, over the 365.25 days of the year in "Gt/yr".
    np.testing.assert_allclose(yearly["cumulative_mass_balance"].sel(time="1986"), -5738 / 365.25, rtol=1e-6)

    monthly = mb.load_mankoff(
        url, reference_year="1987", start_year="1984", end_year="1987", variables=variables, frequency="monthly"
    )
    # One record a year until 1986, twelve after: empty months are left out.
    stamps = monthly["time"].to_index()
    assert list(stamps[:3]) == [pd.Timestamp("1984-01-01"), pd.Timestamp("1985-01-01"), pd.Timestamp("1986-01-01")]
    assert len(stamps) == 2 + 24 and stamps[-1] == pd.Timestamp("1987-12-01")
    np.testing.assert_allclose(
        monthly["mass_balance"].sel(time=slice("1987-01", "1987-03"), region="GIS_GIS"), [16.0, 14.5, 16.0]
    )
    # Zero at the first bin of the reference year, here January 1987.
    np.testing.assert_allclose(monthly["cumulative_mass_balance"].sel(time="1987-01"), 0.0, atol=1e-9)
    # January's 16 Gt/yr held for its 31 days.
    np.testing.assert_allclose(
        monthly["cumulative_mass_balance"].sel(time="1987-02", region="GIS_NE"), 16.0 * 31 / 365.25, rtol=1e-6
    )
    assert monthly["cumulative_mass_balance_uncertainty"].notnull().all()

    with pytest.raises(ValueError, match="frequency is 'daily'; it has to be one of"):
        mb.load_mankoff(url, frequency="daily")


def test_run_writes_the_series_and_the_figure(tree: Path, tmp_path: Path):
    """
    The driver works on a local tree without observations and can plot again from its own output.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    outline_file = tmp_path / "basins.gpkg"
    outline().to_file(outline_file)
    out = tmp_path / "figures"
    regions = mb.run(str(tree), out, variables=["acabf", "ligroundf"], outline=str(outline_file), reference_year="2013")
    assert (out / "regional_mass_balance.nc").is_file()
    assert (out / "regional_mass_balance.csv").is_file()
    assert (out / "regional_mass_balance.png").is_file()
    assert (out / "greenland_mass_balance.png").is_file()
    again = mb.run(str(tree), out, regions_file=out / "regional_mass_balance.nc")
    xr.testing.assert_allclose(again, regions)


def test_resolve_outline_falls_back_to_the_packaged_file(tree: Path):
    """
    A bare name missing from the run's observations resolves to the package's copy.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    resolved = mb.resolve_outline(str(tree), None)
    assert resolved.endswith(mb.DEFAULT_OUTLINE) and Path(resolved).is_file()
    (tree / "observations").mkdir()
    outline().to_file(tree / "observations" / mb.DEFAULT_OUTLINE)
    assert mb.resolve_outline(str(tree), None) == str(tree / "observations" / mb.DEFAULT_OUTLINE)


def test_the_control_run_continues_the_historical_run(tree: Path):
    """
    A ctrl run (C009/C010) is spliced onto its GCM's historical run like an SSP.

    It starts in 2015, so left on its own it has no record in a reference year
    before that and its cumulative mass balance is missing throughout.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    time = pd.to_datetime(["2015-07-01", "2016-07-01"])
    for var, level in (("acabf", 6.0), ("ligroundf", -5.0)):
        ds = xr.Dataset(
            {var: (("time", "y", "x"), np.full((2, NY, NX), level, "float32"), {"units": "kg m-2 s-1"})},
            coords={"time": time, "y": Y, "x": X},
        )
        ds["mapping"] = ((), np.int8(0), {"grid_mapping_name": "polar_stereographic", "proj_params": "EPSG:3413"})
        ds[var].attrs["grid_mapping"] = "mapping"
        directory = tree.joinpath(*mb.DEFAULT_TREE, "C010")
        directory.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(directory / f"{var}_GrIS_UAF_PISM_m001_MRI-ESM2-0_f001_ctrl_C010_2015-2016.nc")

    ensemble = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    spliced = mb.splice_historical(ensemble)
    ctrl = spliced["acabf"].sel(gcm_id="MRI-ESM2-0", ssp_id="ctrl").isel(y=0, x=0).dropna("time").compute()
    # MRI's historical run (2.0) in front of its control run (6.0).
    np.testing.assert_allclose(ctrl.values, [2.0, 2.0, 6.0, 6.0])

    regions = mb.compute_regions(ensemble, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    cumulative = regions["cumulative_mass_balance"].sel(gcm_id="MRI-ESM2-0", ssp_id="ctrl", region="GIS_W")
    assert cumulative.notnull().sum() == 4
    assert float(cumulative.sel(time="2013").squeeze()) == 0.0


def test_splice_historical_fills_the_pathways(tree: Path):
    """
    Each pathway gets its GCM's historical values where it has none.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf"]))
    spliced = mb.splice_historical(ds)
    assert list(spliced["ssp_id"].values) == ["OCX", "ssp585"]
    cesm = spliced["acabf"].sel(gcm_id="CESM2-WACCM", ssp_id="ssp585").isel(y=0, x=0).compute()
    np.testing.assert_allclose(cesm.values, [1.0, 1.0, 3.0, 3.0])
    # OCX does not continue the historical run: only the OCX run fills it.
    ocx = spliced["acabf"].isel(y=0, x=0).sel(ssp_id="OCX").compute()
    assert ocx.sel(gcm_id=["CESM2-WACCM", "MRI-ESM2-0"]).isnull().all()
    assert ocx.sel(gcm_id="OCX").notnull().any()
    # Nothing to splice: no historical pathway, or nothing but the historical one.
    only_hist = ds.sel(ssp_id=["historical"])
    assert mb.splice_historical(only_hist) is only_hist
    no_hist = ds.drop_sel(ssp_id="historical")
    assert mb.splice_historical(no_hist) is no_hist
    no_projection = ds.sel(ssp_id=["OCX", "historical"])
    assert mb.splice_historical(no_projection) is no_projection


def test_to_sea_level_turns_mass_loss_into_sea_level_rise():
    """
    362.5 Gt lost is one millimetre (0.1 cm) of sea level; a gain lowers it.
    """
    cumulative = xr.DataArray([-362.5, 0.0, 725.0], dims="time", attrs={"units": "Gt"}, name="cumulative_mass_balance")
    sle = mb.to_sea_level(cumulative)
    np.testing.assert_allclose(sle, [0.1, 0.0, -0.2], atol=1e-12)
    assert sle.attrs["units"] == "cm"


def test_plot_region_draws_one_basin_with_a_sea_level_axis(tree: Path, tmp_path: Path, monkeypatch):
    """
    One basin in one panel, zeroed at the reference year, with the cm SLE axis on the right.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture capturing the figure before it is closed.
    """
    ds = mb.open_submission(mb.find_files(str(tree), ["acabf", "ligroundf"]))
    regions = mb.compute_regions(ds, outline(), variables=["acabf", "ligroundf"], reference_year="2013")
    figures: list = []
    monkeypatch.setattr(mb.plt, "close", figures.append)
    out = tmp_path / "greenland.png"
    mb.plot_region(regions, None, out, region="GIS_W", xlim=("2012", "2017"), sle_reference="2015")
    assert out.is_file()
    assert len(figures) == 1
    fig = figures[0]
    ax = fig.axes[0]
    assert "since 2015" in ax.get_ylabel()
    labels = [a.get_ylabel() for a in ax.child_axes]
    assert any("cm SLE" in label for label in labels)
    # Every drawn line passes through zero in 2015.
    for line in ax.get_lines():
        x, y = line.get_data()
        if len(x) > 1:
            at_2015 = [v for t, v in zip(x, y) if np.datetime64(t, "Y") == np.datetime64("2015", "Y")]
            np.testing.assert_allclose(at_2015[:1], 0.0, atol=1e-9)
    # A basin picked with a scalar selection works as well.
    monkeypatch.undo()
    mb.plot_region(regions.sel(region="GIS_W"), None, tmp_path / "scalar.png", region="GIS_W")
    assert (tmp_path / "scalar.png").is_file()


def _legend_ensemble() -> tuple[xr.Dataset, xr.Dataset]:
    """
    Build a one-basin ensemble with two GCMs and OCX, and a matching observed series.

    Returns
    -------
    xarray.Dataset
        ``cumulative_mass_balance`` on ``(gcm_id, ssp_id, region, time)``: both
        GCMs ran ssp585, only CESM2-WACCM ran ssp126, and OCX is its own GCM.
    xarray.Dataset
        Observed cumulative mass balance and uncertainty for the basin.
    """
    time = pd.date_range("2010-01-01", periods=12, freq="YS")
    values = np.full((3, 3, 1, time.size), np.nan)
    ramp = -np.arange(time.size, dtype=float)
    values[0, 1, 0] = ramp  # CESM2-WACCM ssp126
    values[0, 2, 0] = 2 * ramp  # CESM2-WACCM ssp585
    values[1, 2, 0] = 3 * ramp  # MRI-ESM2-0 ssp585
    values[2, 0, 0] = 0.5 * ramp  # OCX OCX
    regions = xr.Dataset(
        {"cumulative_mass_balance": (("gcm_id", "ssp_id", "region", "time"), values, {"units": "Gt"})},
        coords={
            "gcm_id": ["CESM2-WACCM", "MRI-ESM2-0", "OCX"],
            "ssp_id": ["OCX", "ssp126", "ssp585"],
            "region": ["GIS_GIS"],
            "time": time,
        },
    )
    observed = xr.Dataset(
        {
            "cumulative_mass_balance": (("region", "time"), ramp[None, :]),
            "cumulative_mass_balance_uncertainty": (("region", "time"), np.ones((1, time.size))),
        },
        coords={"region": ["GIS_GIS"], "time": time},
    )
    return regions, observed


def _legends(ax) -> list[list[tuple[str, str, str]]]:
    """
    Read every legend on an axes as (label, handle kind, line style) entries.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with legends.

    Returns
    -------
    list of list of tuple
        One list per legend, first added first.
    """
    from matplotlib.legend import Legend  # pylint: disable=import-outside-toplevel

    found = []
    for legend in [c for c in ax.get_children() if isinstance(c, Legend)]:
        entries = []
        for text, handle in zip(legend.get_texts(), legend.legend_handles):
            style = handle.get_linestyle() if hasattr(handle, "get_linestyle") else ""
            entries.append((text.get_text(), type(handle).__name__, str(style)))
        found.append(entries)
    return found


@pytest.mark.parametrize("single", [True, False])
def test_legends_split_pathways_from_gcms(tmp_path: Path, monkeypatch, single: bool):
    """
    One legend lists the observed band and the pathways, the other the GCMs by line style.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture capturing the figure before it is closed.
    single : bool
        Test :func:`plot_region` when True, :func:`plot_regions` otherwise.
    """
    regions, observed = _legend_ensemble()
    figures: list = []
    monkeypatch.setattr(mb.plt, "close", figures.append)
    if single:
        mb.plot_region(regions, observed, tmp_path / "one.png", xlim=("2010", "2022"), sle_reference="2015")
    else:
        mb.plot_regions(regions, observed, tmp_path / "all.png", xlim=("2010", "2022"))
    legends = _legends(figures[0].axes[0])
    assert len(legends) == 2
    first, second = legends[0], legends[1]
    assert [label for label, _, _ in first] == [mb.OBS_LABEL, "OCX", "ssp126", "ssp585"]
    assert first[0][1] != "Line2D"  # the band, not the observed mean
    assert [(label, style) for label, _, style in second] == [("CESM2-WACCM", "-"), ("MRI-ESM2-0", "--")]


def test_onto_labels_pads_lazily_and_matches_reindex():
    """
    Putting a lazy field on more labels gives what ``reindex`` gives, in chunks no larger than the data's.
    """
    time = pd.to_datetime(["2014-07-01", "2015-07-01"])
    data = np.arange(2 * NY * NX, dtype="float32").reshape(2, NY, NX)
    ds = xr.Dataset(
        {"acabf": (("time", "y", "x"), data, {"units": "kg m-2 s-1"}), "count": (("time",), [1, 2])},
        coords={"time": time, "y": Y, "x": X},
    ).chunk({"time": 1})
    labels = pd.to_datetime(["2013-07-01", "2015-07-01", "2014-07-01", "2016-07-01"])
    out = mb.onto_labels(ds, "time", labels)
    assert out["acabf"].chunks[0] == (1, 1, 1, 1)
    assert out["acabf"].attrs == {"units": "kg m-2 s-1"}
    # The padding is NaN blocks, not real data read and masked.
    assert not any("where" in str(key) for key in out["acabf"].data.dask.layers)
    xr.testing.assert_equal(out.compute(), ds.compute().reindex(time=labels))
    assert mb.onto_labels(ds, "time", ds.indexes["time"]) is ds


def test_regional_sums_agree_however_the_grid_is_chunked(tree: Path):
    """
    A chunk holding the whole grid is reduced in one task; the result matches the masked contraction.

    Parameters
    ----------
    tree : pathlib.Path
        The run's ``output`` directory.
    """
    paths = mb.find_files(str(tree), ["acabf", "ligroundf"])
    whole = mb.regional_sums(mb.open_submission(paths, chunks={"time": 1, "y": -1, "x": -1}), outline())
    split = mb.regional_sums(mb.open_submission(paths, chunks={"time": 1, "y": 2, "x": -1}), outline())
    assert any("basin_block" in str(key) for key in whole["acabf"].data.dask.layers)
    assert not any("basin_block" in str(key) for key in split["acabf"].data.dask.layers)
    whole, split = whole.compute(), split.compute()
    assert whole["acabf"].isnull().any() and whole["acabf"].notnull().any()
    xr.testing.assert_allclose(whole, split)
    # In memory, the same reduction runs without Dask.
    eager = mb.regional_sums(mb.open_submission(paths).compute(), outline())
    xr.testing.assert_allclose(eager, whole)


def test_basin_block_counts_missing_cells_as_zero_and_empty_basins_as_missing():
    """
    Missing cells add nothing; a basin with no valid cell, or no cell at all, is missing.
    """
    block = np.array([[[1.0, np.nan], [np.nan, np.nan]]], dtype="float32")
    cells = np.array([0, 1, 2, 3], dtype=np.int32)
    out = mb.basin_block(block, cells, np.array([0, 2, 4, 4]), cell_area=10.0)
    assert out.shape == (1, 3) and out.dtype == np.float64
    np.testing.assert_array_equal(out, [[10.0, np.nan, np.nan]])


def test_mass_balance_series_from_basin_sums_without_pathways():
    """
    Basin sums from elsewhere, without ``ssp_id``, go through the same accumulation.
    """
    time = pd.date_range("1915", periods=4, freq="YS")
    sums = xr.Dataset(
        {
            # 1e12 kg a day is 365.25 Gt in pint's (Julian) year.
            "smb": (("time", "region"), np.full((4, 1), 1e12), {"units": "kg day-1"}),
            "flow": (("time", "region"), np.full((4, 1), -2.0), {"units": "Gt year-1"}),
        },
        coords={"time": time, "region": ["GIS_GIS"]},
    )
    regions = mb.mass_balance_series(sums, variables=["smb", "flow"], reference_year="1916")
    np.testing.assert_allclose(regions["mass_balance"].values.ravel(), np.full(4, 365.25 - 2.0))
    assert regions["mass_balance"].attrs["components"] == "smb + flow"
    # Zero in 1916; each record is the mean over the following year.
    days = np.diff(time).astype("timedelta64[D]").astype(float)
    rate = regions["mass_balance"].values[0, 0]
    expected = np.concatenate([[0.0], np.cumsum(rate * days / 365.25)])
    np.testing.assert_allclose(regions["cumulative_mass_balance"].values.ravel(), expected - expected[1])


def test_ice_thickness_and_elevation_stay_out_of_the_mass_balance():
    """
    Leave the states, and the records only they have, out of the mass balance.

    With ``lithk`` and ``orog`` among the variables the sum added thickness
    and elevation to the fluxes. The states are stamped at the year
    boundaries and the fluxes mid-year, so every sum was missing, and the
    cumulative balance, zeroed at a year-boundary record, was missing too.
    """
    assert set(mb.DEFAULT_VARIABLES) == set(mb.MASS_BALANCE_FLUXES)
    assert not set(mb.STATE_VARIABLES) & set(mb.MASS_BALANCE_FLUXES)
    mid_year = pd.date_range("2014-07-01", periods=3, freq="12MS")
    boundaries = pd.date_range("2015-01-01", periods=3, freq="YS")
    rate = xr.DataArray(np.full((3, 1), 2.0), coords={"time": mid_year, "region": ["GIS_GIS"]}, dims=("time", "region"))
    state = xr.DataArray(
        np.full((3, 1), 100.0), coords={"time": boundaries, "region": ["GIS_GIS"]}, dims=("time", "region")
    )
    sums = xr.Dataset(
        {
            "acabf": rate.assign_attrs(units="Gt year-1"),
            "libmassbfgr": rate.assign_attrs(units="Gt year-1"),
            "ligroundf": (-rate).assign_attrs(units="Gt year-1"),
            "lithk": state.assign_attrs(units="m"),
            "orog": state.assign_attrs(units="m"),
        }
    )

    regions = mb.mass_balance_series(
        sums, variables=[*mb.MASS_BALANCE_FLUXES, *mb.STATE_VARIABLES], reference_year="2015"
    )

    assert "lithk" not in regions and "orog" not in regions
    assert regions["mass_balance"].attrs["components"] == "acabf + libmassbfgr + ligroundf"
    np.testing.assert_array_equal(regions["time"].values, mid_year.values)
    np.testing.assert_allclose(regions["mass_balance"].values.ravel(), np.full(3, 2.0))
    cumulative = regions["cumulative_mass_balance"].values.ravel()
    assert not np.isnan(cumulative).any()
    assert cumulative[1] == 0.0


@pytest.mark.parametrize("offset_days", [0, 14])
def test_on_frequency_weights_the_records_by_their_length(offset_days: int):
    """
    Monthly records go into a year by the days of each month, wherever in the month they are stamped.

    Parameters
    ----------
    offset_days : int
        Days from the start of the month to the stamp: 0 for records stamped
        at the start, 14 for mid-month ones.
    """
    months = pd.date_range("1987-01-01", periods=24, freq="MS")
    days = months.days_in_month.values.astype(float)
    number = months.month.values.astype(float)
    values = np.repeat(number[:, None], 2, axis=1)
    # One basin lacks February 1987: the record carries no weight there.
    values[1, 1] = np.nan
    ds = xr.Dataset(
        {
            "smb": (("time", "region"), values, {"units": "Gt year-1"}),
            "area": (("region",), [1.0, 2.0], {"units": "m^2"}),
        },
        coords={"time": months + pd.Timedelta(days=offset_days), "region": ["GIS_W", "GIS_E"]},
    )
    assert mb.on_frequency(ds, None) is ds

    yearly = mb.on_frequency(ds, "yearly")
    assert list(yearly["time"].to_index()) == [pd.Timestamp("1987-01-01"), pd.Timestamp("1988-01-01")]
    assert yearly["smb"].dims == ("time", "region")
    assert yearly["smb"].attrs["units"] == "Gt year-1"
    np.testing.assert_array_equal(yearly["area"], [1.0, 2.0])
    by_hand = [np.sum(number[y] * days[y]) / np.sum(days[y]) for y in (slice(0, 12), slice(12, 24))]
    np.testing.assert_allclose(yearly["smb"].sel(region="GIS_W"), by_hand)
    # 1988 is a leap year, so its February counts 29 days and the two years differ.
    assert days[13] == 29 and by_hand[0] != by_hand[1]
    kept = np.arange(12) != 1
    np.testing.assert_allclose(
        yearly["smb"].sel(region="GIS_E", time="1987"),
        np.sum((number[:12] * days[:12])[kept]) / np.sum(days[:12][kept]),
    )

    # A single series is binned like a variable of a dataset; bins no finer
    # than the records change nothing but the stamps.
    np.testing.assert_allclose(mb.on_frequency(ds["smb"], "yearly"), yearly["smb"])
    monthly = mb.on_frequency(ds, "monthly")
    assert list(monthly["time"].to_index()) == list(months)
    np.testing.assert_array_equal(monthly["smb"], values)

    with pytest.raises(ValueError, match="frequency is 'daily'; it has to be one of"):
        mb.on_frequency(ds, "daily")


def test_record_lengths_follow_the_spacing_of_the_stamps():
    """
    Daily records count a day, monthly ones their month and yearly ones their year.
    """
    daily = xr.DataArray(pd.date_range("1988-02-27", periods=4, freq="D"), dims="time")
    np.testing.assert_array_equal(mb.record_lengths(daily), [1.0, 1.0, 1.0, 1.0])
    yearly = xr.DataArray(pd.date_range("1987-07-01", periods=3, freq="12MS"), dims="time")
    np.testing.assert_array_equal(mb.record_lengths(yearly), [365.0, 366.0, 365.0])
    assert mb.record_lengths(daily[:1]).values.tolist() == [1.0]


def test_mass_balance_series_on_yearly_bins_matches_the_monthly_accumulation():
    """
    Monthly fluxes binned by year accumulate to what the monthly series holds at the turn of each year.

    That only holds when the months are weighted by their days: the yearly
    mean times the length of the year is then the sum over its months.
    """
    months = pd.date_range("1987-01-01", periods=36, freq="MS")
    days = months.days_in_month.values.astype(float)
    number = months.month.values.astype(float)
    sums = xr.Dataset(
        {
            "smb": (("time", "region"), 10.0 * number[:, None], {"units": "Gt year-1"}),
            "flow": (("time", "region"), -number[:, None], {"units": "Gt year-1"}),
        },
        coords={"time": months, "region": ["GIS_GIS"]},
    )
    kwargs: dict[str, Any] = {"variables": ["smb", "flow"], "reference_year": "1987"}
    as_written = mb.mass_balance_series(sums.copy(), **kwargs)
    yearly = mb.mass_balance_series(sums.copy(), frequency="yearly", **kwargs)

    assert as_written.sizes["time"] == 36
    turns = [pd.Timestamp(f"{year}-01-01") for year in (1987, 1988, 1989)]
    assert list(yearly["time"].to_index()) == turns
    rate = [9.0 * np.sum(number[y] * days[y]) / np.sum(days[y]) for y in (slice(0, 12), slice(12, 24), slice(24, 36))]
    np.testing.assert_allclose(yearly["mass_balance"].values.ravel(), rate)
    assert yearly["mass_balance"].attrs["units"] == mb.FLUX_UNITS
    for name in ("smb", "flow"):
        assert yearly[name].attrs["units"] == mb.FLUX_UNITS

    # 1987 has 365 days and 1988 has 366, against pint's year of 365.25.
    by_hand = np.cumsum([0.0, rate[0] * 365 / 365.25, rate[1] * 366 / 365.25])
    np.testing.assert_allclose(yearly["cumulative_mass_balance"].values.ravel(), by_hand, atol=1e-9)
    np.testing.assert_allclose(
        yearly["cumulative_mass_balance"].values.ravel(),
        as_written["cumulative_mass_balance"].sel(time=turns).values.ravel(),
        atol=1e-9,
    )

    with pytest.raises(ValueError, match="frequency is 'daily'; it has to be one of"):
        mb.mass_balance_series(sums.copy(), frequency="daily", **kwargs)
