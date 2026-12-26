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
Tests for pism-download and pism-icechunk-ingest.

The requests have to reproduce the digests of the CARRA2 files already
downloaded, or every one of them would be fetched again. The repositories have
to put each step on the day or month it covers, whatever order the years
arrive in.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pism_terra import reanalysis
from pism_terra.download import _request_key


@pytest.mark.parametrize(
    "frequency,digests",
    [
        ("daily", {"surface_temperature": "8924a312", "precipitation": "d778ac42"}),
        ("monthly", {"surface_temperature": "a5837e25", "precipitation": "64403012", "snowfall": "6e16a78a"}),
    ],
)
def test_carra2_requests_are_the_ones_already_downloaded(frequency, digests):
    """
    Match the CARRA2 files in s4f-data/carra2, digest and folder.

    Parameters
    ----------
    frequency : str
        ``"daily"`` or ``"monthly"``.
    digests : dict
        Request name to the digest of the files on disk.
    """
    found = {r.name: r for r in reanalysis.requests("carra2", frequency)}
    for name, digest in digests.items():
        assert _request_key(found[name].body) == digest
    assert found["precipitation"].folder(Path("d")).name == (
        "total_precipitation_surface_net_solar_radiation_surface_solar_radiation_downwards"
    )
    assert found["snowfall"].variables == [reanalysis.CARRA2_SNOWFALL]


def test_carra2_daily_has_the_fields_of_a_surface_energy_balance():
    """
    Request each energy-balance field alone, after the fields already downloaded, and only daily.
    """
    daily = reanalysis.requests("carra2", "daily")
    names = [r.name for r in daily]
    assert names[:4] == ["orography", "surface_temperature", "precipitation", "snowfall"]
    assert names[4:] == [*reanalysis.CARRA2_NEAR_SURFACE, *reanalysis.CARRA2_SURFACE_FLUXES]
    found = {r.name: r for r in daily}
    for name, variable in reanalysis.CARRA2_NEAR_SURFACE.items():
        assert found[name].variables == [variable]
        assert found[name].body == {**found["surface_temperature"].body, "variable": [variable]}
    for name, variable in reanalysis.CARRA2_SURFACE_FLUXES.items():
        assert found[name].variables == [variable]
        assert found[name].body == {**found["precipitation"].body, "variable": [variable]}
    assert found["wind_speed"].body["product_type"] == "analysis_based"
    assert found["longwave_down"].body["product_type"] == "forecast_based"
    assert found["longwave_down"].folder(Path("d")) == Path("d/thermal_surface_radiation_downwards")
    assert len({r.path(Path("d"), 2000) for r in daily}) == len(daily)
    assert [r.name for r in reanalysis.requests("carra2", "monthly")] == names[:4]


def test_orography_is_one_static_file_shared_by_both_frequencies():
    """
    Reuse CARRA2's orography file in carra2/static, and request ERA5-Land's without a date.
    """
    for frequency in reanalysis.FREQUENCIES:
        (orography,) = [r for r in reanalysis.requests("carra2", frequency) if r.static]
        assert _request_key(orography.body) == "bd562f60"
        assert orography.path(Path("carra2") / frequency, 1990) == Path(
            "carra2/static/orography/_cds_reanalysis-pan-carra_orography_bd562f60_2000.nc"
        )
    land = reanalysis.requests("era5-land", "daily")[0]
    assert land.static and land.dataset == reanalysis.ERA5_LAND_HOURLY
    assert not {"year", "month", "day", "time"} & set(land.body)
    assert reanalysis.requests("era5", "monthly")[0].body["time"] == ["00:00"]


def test_era5_land_takes_accumulations_from_the_hourly_data():
    """
    Take ERA5-Land precipitation from the 00 UTC hourly field; its daily statistics have none.
    """
    _, temperature, precipitation = reanalysis.requests("era5-land", "daily")
    assert temperature.dataset == reanalysis.ERA5_LAND_DAILY
    assert precipitation.dataset == reanalysis.ERA5_LAND_HOURLY
    assert precipitation.body["time"] == ["00:00"]
    assert precipitation.dating == "previous_day"
    era5 = {r.name: r for r in reanalysis.requests("era5", "daily")}
    assert era5["precipitation"].body["daily_statistic"] == "daily_sum"
    # One variable per daily-statistics request, under the CDS's 400 variable-day cap.
    assert all(len(r.variables) == 1 for r in era5.values())
    assert era5["snowfall"].variables == ["snowfall"]
    assert era5["surface_temperature"].body["daily_statistic"] == "daily_mean"


def test_plan_skips_years_on_disk_and_asks_for_the_next_first_of_january(tmp_path):
    """
    Skip years on disk, and ask a previous-day request for 1 January of the year after.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    _, temperature, precipitation = reanalysis.requests("era5-land", "daily")
    for request in (temperature, precipitation):
        path = request.path(tmp_path, 2000)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    jobs = {job.request.name: job for job in reanalysis.plan("era5-land", "daily", [2000, 2001], tmp_path)}
    assert jobs["surface_temperature"].cached == [2000] and jobs["surface_temperature"].years == [2001]
    assert jobs["precipitation"].years == [2001]
    assert jobs["precipitation_edge"].years == [2002]
    assert jobs["precipitation_edge"].request.body["day"] == ["01"]
    assert jobs["orography"].years == [reanalysis.STATIC_YEAR]

    precipitation.path(tmp_path, 2002).touch()
    names = [job.request.name for job in reanalysis.plan("era5-land", "daily", [2000, 2001], tmp_path)]
    assert "precipitation_edge" not in names


def test_step_dates():
    """
    Give the day or month a step covers, by each dating rule.
    """
    times = pd.DatetimeIndex(["2007-12-31T12:00", "2008-01-31T12:00", "2008-02-29T12:00"])
    ds = xr.Dataset(coords={"time": times})
    assert list(reanalysis.step_dates(ds, "month_after_shift").strftime("%Y-%m")) == ["2008-01", "2008-02", "2008-03"]
    assert list(reanalysis.step_dates(ds, "month").strftime("%Y-%m")) == ["2007-12", "2008-01", "2008-02"]
    hourly = xr.Dataset(coords={"valid_time": pd.DatetimeIndex(["2008-01-01T00:00", "2008-01-02T00:00"])})
    assert list(reanalysis.step_dates(hourly, "previous_day").strftime("%m-%d")) == ["12-31", "01-01"]
    # CARRA2 daily forecast fields: reference time the day before, valid at 06:00 of the day.
    carra = xr.Dataset(
        coords={
            "time": pd.DatetimeIndex(["2007-12-31T12:00", "2008-01-01T12:00"]),
            "valid_time": ("time", pd.DatetimeIndex(["2008-01-01T06:00", "2008-01-02T06:00"])),
        }
    )
    assert list(reanalysis.step_dates(carra, "day").strftime("%m-%d")) == ["01-01", "01-02"]


def test_chunk_blocks():
    """
    Split runs at chunk boundaries.
    """
    assert list(reanalysis.chunk_blocks(5, 25, 10)) == [(5, 10), (10, 20), (20, 25)]
    assert list(reanalysis.chunk_blocks(0, 10, 10)) == [(0, 10)]


LAT = np.array([50.0, 45.0, 42.0])
LON = np.array([-10.0, 0.0, 10.0, 20.0])


def value(dates: pd.DatetimeIndex, offset: float) -> np.ndarray:
    """
    Make a field whose value tells its date.

    Parameters
    ----------
    dates : pandas.DatetimeIndex
        Dates.
    offset : float
        Added, to tell fields apart.

    Returns
    -------
    numpy.ndarray
        (time, latitude, longitude), the day number since 1985 plus ``offset``.
    """
    days = (dates - pd.Timestamp("1985-01-01")).days.to_numpy().astype("float32") + offset
    return np.broadcast_to(days[:, None, None], (len(dates), LAT.size, LON.size)).copy()


def write_era5(request: reanalysis.Request, dest: Path, year: int, stamps: pd.DatetimeIndex, covered) -> None:
    """
    Write a file as the CDS delivers it, latitudes decreasing.

    Parameters
    ----------
    request : Request
        Its request.
    dest : pathlib.Path
        Data set directory.
    year : int
        Year of the file name.
    stamps : pandas.DatetimeIndex
        Its ``valid_time``.
    covered : pandas.DatetimeIndex
        The dates the steps cover, which the values encode.
    """
    if request.static:
        # Geopotential at one time: the latitude times g, so the orography is the latitude.
        z = np.broadcast_to(LAT[:, None], (LAT.size, LON.size))[None] * reanalysis.GRAVITY
        data = {"z": (("valid_time", "latitude", "longitude"), z.astype("float32"), {"units": "m**2 s**-2"})}
        stamps = pd.DatetimeIndex([f"{reanalysis.STATIC_YEAR}-01-01"])
    else:
        short = {"2m_temperature": ("t2m", 0.0), "total_precipitation": ("tp", 0.25), "snowfall": ("sf", 0.5)}
        data = {
            short[v][0]: (("valid_time", "latitude", "longitude"), value(covered, short[v][1]), {"units": "K"})
            for v in request.variables
        }
    ds = xr.Dataset(
        data, coords={"valid_time": stamps, "latitude": LAT, "longitude": LON, "number": 0, "expver": "0001"}
    )
    path = request.path(dest, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def open_group(repository: Path, frequency: str) -> xr.Dataset:
    """
    Read a group of a repository with xarray.

    Parameters
    ----------
    repository : pathlib.Path
        Repository directory.
    frequency : str
        Group.

    Returns
    -------
    xarray.Dataset
        The group, loaded.
    """
    repo = reanalysis.open_repository(repository)
    return xr.open_zarr(repo.readonly_session("main").store, group=frequency, consolidated=False).load()


def test_ingest_era5_daily_in_any_order(tmp_path, monkeypatch):
    """
    Put years into their slots on a calendar from 1985, a later year first.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Makes every write a band of one chunk row.
    """
    pytest.importorskip("icechunk")
    monkeypatch.setattr(reanalysis, "WRITE_BYTES", 1)
    src, repo = tmp_path / "era5" / "daily", tmp_path / "era5.icechunk"
    for year in (1999, 2001):
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        for request in reanalysis.requests("era5", "daily"):
            write_era5(request, src, year, days, days)

    kwargs: dict[str, Any] = {"time_chunk": 40, "space_chunk": 2}
    first = reanalysis.ingest("era5", "daily", [2001], src, repo, **kwargs)
    assert first["written"] == ["orography", "surface_temperature 2001", "precipitation 2001", "snowfall 2001"]
    reanalysis.ingest("era5", "daily", [1999], src, repo, **kwargs)
    again = reanalysis.ingest("era5", "daily", [1999, 2001], src, repo, **kwargs)
    assert len(again["skipped"]) == 7 and not again["written"]

    ds = open_group(repo, "daily")
    assert ds["time"].values[0] == np.datetime64("1985-01-01")
    assert ds["time"].values[-1] == np.datetime64("2001-12-31")
    assert list(ds["latitude"].values) == sorted(LAT)
    for name, offset in (("t2m", 0.0), ("tp", 0.25), ("sf", 0.5)):
        for year in (1999, 2001):
            got = ds[name].sel(time=str(year))
            expected = value(pd.DatetimeIndex(got["time"].values), offset)
            np.testing.assert_array_equal(got.values, expected)
        assert ds[name].sel(time="2000").isnull().all()
        assert ds[name].attrs["years"] == [1999, 2001]
    assert ds["t2m"].attrs["grid_mapping"] == "spatial_ref"
    assert "crs_wkt" in ds["spatial_ref"].attrs and "spatial_ref" in ds.coords
    assert ds["orog"].dims == ("latitude", "longitude") and ds["orog"].attrs["units"] == "m"
    np.testing.assert_allclose(ds["orog"].values[:, 0], ds["latitude"].values, rtol=1e-6)


def test_ingest_era5_land_dates_accumulations_by_the_day_before(tmp_path):
    """
    Date the 00 UTC total of 1 January to 31 December, the last day coming from the edge file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    pytest.importorskip("icechunk")
    src, repo = tmp_path / "era5-land" / "daily", tmp_path / "era5-land.icechunk"
    orography, temperature, precipitation = reanalysis.requests("era5-land", "daily")
    days = pd.date_range("2004-01-01", "2004-12-31", freq="D")
    write_era5(orography, src, 2004, days, days)
    write_era5(temperature, src, 2004, days, days)
    write_era5(precipitation, src, 2004, days, days - pd.Timedelta(days=1))
    with pytest.raises(FileNotFoundError, match="edge|2005"):
        reanalysis.ingest("era5-land", "daily", [2004], src, repo, space_chunk=2)
    edge = precipitation.edge
    assert edge is not None
    stamp = pd.DatetimeIndex(["2005-01-01"])
    write_era5(edge, src, 2005, stamp, stamp - pd.Timedelta(days=1))

    reanalysis.ingest("era5-land", "daily", [2004], src, repo, space_chunk=2)
    ds = open_group(repo, "daily")
    got = ds["tp"].sel(time="2004")
    assert got.sizes["time"] == 366
    np.testing.assert_array_equal(got.values, value(days, 0.25))
    # 31 December 2003, from the 2004 file's first step, is not part of 2004.
    assert ds["tp"].sel(time="2003-12-31").isnull().all()


def test_ingest_carra2_monthly_aligns_forecast_and_analysis(tmp_path, monkeypatch):
    """
    Put forecast means stamped on the last day of the month before in the month of the analyses.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Shrinks the CARRA2 grid.
    """
    pytest.importorskip("icechunk")
    size = 5
    monkeypatch.setattr(reanalysis, "CARRA2_SIZE", size)
    src, repo = tmp_path / "carra2" / "monthly", tmp_path / "carra2.icechunk"
    months = pd.date_range("2003-01-01", "2003-12-01", freq="MS")
    lat = np.linspace(60, 70, size * size).reshape(size, size)
    for request in reanalysis.requests("carra2", "monthly"):
        big = np.pad(lat, ((0, 1), (0, 1)), mode="edge")
        coords = {"latitude": (("y", "x"), big), "longitude": (("y", "x"), big + 200)}
        if request.static:
            # As the CDS delivers it: time as a scalar, no time dimension.
            orog = xr.Dataset(
                {"orog": (("y", "x"), big.astype("float32"), {"units": "m"})},
                coords={**coords, "time": pd.Timestamp("2000-01-01")},
            )
            path = request.path(src, 2003)
            path.parent.mkdir(parents=True, exist_ok=True)
            orog.to_netcdf(path)
            continue
        if request.body["product_type"] == "forecast_based":
            stamps = months - pd.Timedelta(hours=12)
        else:
            stamps = months
        short = {"2m_temperature": "t2m", "total_precipitation": "tp", reanalysis.CARRA2_SNOWFALL: "titspf"}
        data = {}
        for variable in request.variables:
            name = short.get(variable, variable[:4])
            field = np.broadcast_to(np.arange(1, 13)[:, None, None], (12, size + 1, size + 1)).astype("float32")
            data[name] = (("time", "y", "x"), field, {"units": "kg m**-2"})
        ds = xr.Dataset(data, coords={"time": stamps, **coords})
        path = request.path(src, 2003)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(path)

    result = reanalysis.ingest("carra2", "monthly", [2003], src, repo, space_chunk=2)
    assert len(result["written"]) == 4
    ds = open_group(repo, "monthly")
    assert set(ds.data_vars) == {"orog", "t2m", "tp", "titspf"}
    np.testing.assert_allclose(ds["orog"].values, lat)
    assert "spatial_ref" in ds.coords and "latitude" in ds.coords
    assert ds.sizes["y"] == size and ds["x"].values[0] == reanalysis.CARRA2_ORIGIN
    year = ds.sel(time="2003")
    for name in ("t2m", "tp", "titspf"):
        np.testing.assert_array_equal(year[name].values[:, 0, 0], np.arange(1, 13))
    np.testing.assert_allclose(ds["latitude"].values, lat)


def test_ingest_refuses_a_short_year(tmp_path):
    """
    Refuse a year missing steps unless partial years are allowed.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    """
    pytest.importorskip("icechunk")
    src, repo = tmp_path / "era5" / "monthly", tmp_path / "era5.icechunk"
    orography, request = reanalysis.requests("era5", "monthly")
    months = pd.date_range("2002-02-01", "2002-12-01", freq="MS")
    write_era5(orography, src, 2002, months, months)
    write_era5(request, src, 2002, months, months)
    with pytest.raises(ValueError, match="11 steps instead of 12"):
        reanalysis.ingest("era5", "monthly", [2002], src, repo)
    reanalysis.ingest("era5", "monthly", [2002], src, repo, allow_partial=True)
    ds = open_group(repo, "monthly")
    assert ds["t2m"].sel(time="2002-01").isnull().all()
    assert ds["t2m"].sel(time="2002-02").notnull().all()
