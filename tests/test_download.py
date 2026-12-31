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

# pylint: disable=protected-access

"""
Tests for the USGS benchmark-glacier download and the CDS request cache.

No network access.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pism_terra import download as dl


def test_download_uses_resolved_urls(tmp_path, monkeypatch):
    """
    Fetch archives by name from the item's file list and extract them next to it.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace the downloads.
    """
    fetched: list[str] = []

    def fake_urls(item_id=dl.SCIENCEBASE_ITEM):  # pylint: disable=unused-argument
        """
        Stand in for the ScienceBase lookup.

        Parameters
        ----------
        item_id : str
            Ignored.

        Returns
        -------
        dict of str to str
            File-name to URL mapping.
        """
        return {
            dl.USGS_DATA_ARCHIVE: "https://example.org/data.zip",
            dl.USGS_SITES_ARCHIVE: "https://example.org/sites.zip",
        }

    def fake_download(url, dest=None, force_overwrite=False, verbose=True):  # pylint: disable=unused-argument
        """
        Record the URL and write an empty zip.

        Parameters
        ----------
        url : str
            Source URL.
        dest : Path
            Destination.
        force_overwrite : bool
            Ignored.
        verbose : bool
            Ignored.

        Returns
        -------
        Path
            The destination.
        """
        fetched.append(url)
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("placeholder.txt", "")
        return Path(dest)

    monkeypatch.setattr(dl, "sciencebase_file_urls", fake_urls)
    monkeypatch.setattr(dl, "download_archive", fake_download)

    paths = dl.download_usgs_benchmark(tmp_path)
    assert fetched == ["https://example.org/data.zip", "https://example.org/sites.zip"]
    assert (paths["data"] / "placeholder.txt").exists()
    assert paths["sites"] == tmp_path / "Glacier_Mass_Balance_Sites"

    dl.download_usgs_benchmark(tmp_path)
    assert len(fetched) == 2


def test_usgs_weather_unpacks_only_the_hourly_level_2_files(tmp_path, monkeypatch):
    """
    Fetch a glacier's archive once, and unpack only what the model reads.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces the network calls.
    """
    fetched = []

    def fake_urls(item_id):
        """
        Return the files of the weather item.

        Parameters
        ----------
        item_id : str
            ScienceBase item.

        Returns
        -------
        dict of str to str
            File-name to URL mapping.
        """
        assert item_id == dl.SCIENCEBASE_WEATHER_ITEM
        return {"Wolverine.zip": "https://example.org/w.zip", dl.USGS_WEATHER_LOCATIONS: "https://example.org/l.csv"}

    def fake_download(url, dest=None, force_overwrite=False, verbose=True):  # pylint: disable=unused-argument
        """
        Record the URL and write an archive like the release's.

        Parameters
        ----------
        url : str
            Source URL.
        dest : Path
            Destination.
        force_overwrite : bool
            Ignored.
        verbose : bool
            Ignored.

        Returns
        -------
        Path
            The destination.
        """
        fetched.append(url)
        if url.endswith(".csv"):
            Path(dest).write_text("Location,Elevation\n", encoding="utf-8")
            return Path(dest)
        with zipfile.ZipFile(dest, "w") as zf:
            for name in (
                "990/LVL2/wolverine990_hourly_LVL2_2018.csv",
                "990/LVL2/wolverine990_15min_LVL2_2018.csv",
                "990/LVL2/wolverine990_daily_LVL2_2018.csv",
                "990/LVL0/wolverine990_15min_LVL0_2018.csv",
                "1420/LVL2/wolverine1420_hourly_LVL2_2018.csv",
                "../outside_hourly_LVL2_2018.csv",
            ):
                zf.writestr(name, "local_time\n")
        return Path(dest)

    monkeypatch.setattr(dl, "sciencebase_file_urls", fake_urls)
    monkeypatch.setattr(dl, "download_archive", fake_download)

    paths = dl.download_usgs_weather(tmp_path, ["Wolverine"])
    assert fetched == ["https://example.org/w.zip", "https://example.org/l.csv"]
    assert paths["wolverine"] == tmp_path / "weather" / "wolverine"
    unpacked = sorted(str(p.relative_to(paths["wolverine"])) for p in paths["wolverine"].rglob("*.csv"))
    assert unpacked == [
        "1420/LVL2/wolverine1420_hourly_LVL2_2018.csv",
        "990/LVL2/wolverine990_hourly_LVL2_2018.csv",
    ]
    assert not list(tmp_path.glob("**/outside*"))
    assert paths["locations"].exists()

    dl.download_usgs_weather(tmp_path, ["wolverine"])
    assert len(fetched) == 2
    with pytest.raises(KeyError, match="gulkana.zip"):
        dl.download_usgs_weather(tmp_path, ["gulkana"])


class _Broken:
    """
    A response that hands out part of a file and then loses the connection.

    Parameters
    ----------
    content : bytes
        The whole file.
    start : int
        First byte asked for.
    limit : int
        Bytes sent before the connection breaks.
    """

    def __init__(self, content, start, limit):
        """
        Cut the piece that is sent.

        Parameters
        ----------
        content : bytes
            The whole file.
        start : int
            First byte asked for.
        limit : int
            Bytes sent before the connection breaks.
        """
        self.sent = content[start : start + limit]
        self.broke = start + limit < len(content)
        self.status_code = 206
        self.headers = {"Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}"}

    def __enter__(self):
        """
        Enter the context.

        Returns
        -------
        _Broken
            The response.
        """
        return self

    def __exit__(self, *error):
        """
        Leave the context.

        Parameters
        ----------
        *error : object
            The exception, if any; it is passed on.

        Returns
        -------
        bool
            False.
        """
        return False

    def raise_for_status(self):
        """
        Accept the status.
        """

    def iter_content(self, chunk_size):  # pylint: disable=unused-argument
        """
        Yield what is sent, then break if the file is not whole.

        Parameters
        ----------
        chunk_size : int
            Ignored.

        Yields
        ------
        bytes
            A piece of the file.
        """
        yield self.sent
        if self.broke:
            raise dl.requests.exceptions.ChunkedEncodingError("connection closed")


def test_download_resumable_picks_up_where_the_connection_broke(tmp_path, monkeypatch):
    """
    Collect a file over several connections and keep no partial file.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces the network calls.
    """
    content = bytes(range(256)) * 4
    ranges = []

    def fake_get(url, headers=None, stream=False, timeout=None):  # pylint: disable=unused-argument
        """
        Serve at most 300 bytes from the byte asked for.

        Parameters
        ----------
        url : str
            Ignored.
        headers : dict
            Holds the range.
        stream : bool
            Ignored.
        timeout : float
            Ignored.

        Returns
        -------
        _Broken
            The response.
        """
        ranges.append(headers["Range"])
        return _Broken(content, int(headers["Range"][6:-1]), 300)

    monkeypatch.setattr(dl.requests, "get", fake_get)
    dest = dl.download_resumable("https://example.org/file.zip", tmp_path / "sub" / "file.zip")
    assert dest.read_bytes() == content
    assert ranges == ["bytes=0-", "bytes=300-", "bytes=600-", "bytes=900-"]
    assert not list(tmp_path.rglob("*.part"))

    dl.download_resumable("https://example.org/file.zip", dest)
    assert len(ranges) == 4
    with pytest.raises(RuntimeError, match="of 1024 bytes"):
        dl.download_resumable("https://example.org/file.zip", tmp_path / "other.zip", attempts=2)
    assert not (tmp_path / "other.zip").exists()


def test_tarfala_and_wgms_are_unpacked_once(tmp_path, monkeypatch):
    """
    Unpack the season files and only the tables asked for, and fetch nothing twice.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces the network calls.
    """
    fetched = []

    def fake_download(url, dest, force_overwrite=False, attempts=500):  # pylint: disable=unused-argument
        """
        Record the URL and write an archive like the one behind it.

        Parameters
        ----------
        url : str
            Source URL.
        dest : Path
            Destination.
        force_overwrite : bool
            Ignored.
        attempts : int
            Ignored.

        Returns
        -------
        Path
            The destination.
        """
        fetched.append(url)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        names = ["01_season_2013.csv", "02_season_2014.csv", "sub/hidden.csv", "notes.txt"]
        if "wgms" in url:
            names = ["datapackage.json", "data/glacier.csv", "data/mass_balance_point.csv", "data/change.csv"]
        with zipfile.ZipFile(dest, "w") as zf:
            for name in names:
                zf.writestr(name, "x\n")
        return Path(dest)

    monkeypatch.setattr(dl, "download_resumable", fake_download)

    weather = dl.download_tarfala_weather(tmp_path / "tarfala")
    assert weather == tmp_path / "tarfala" / "weather" / "storglaciaren"
    assert sorted(p.name for p in weather.rglob("*") if p.is_file()) == ["01_season_2013.csv", "02_season_2014.csv"]
    dl.download_tarfala_weather(tmp_path / "tarfala")
    assert fetched == [dl.TARFALA_WEATHER_URL]

    tables = dl.download_wgms(tmp_path / "wgms", version="2026-02-10", tables=("glacier", "mass_balance_point"))
    assert tables == tmp_path / "wgms" / "DOI-WGMS-FoG-2026-02-10" / "data"
    assert sorted(p.name for p in tables.iterdir()) == ["glacier.csv", "mass_balance_point.csv"]
    assert (tables.parent / "datapackage.json").exists()
    dl.download_wgms(tmp_path / "wgms", version="2026-02-10", tables=("glacier", "mass_balance_point"))
    assert fetched[1:] == ["https://wgms.ch/downloads/DOI-WGMS-FoG-2026-02-10.zip"]
    with pytest.raises(KeyError, match="state.csv"):
        dl.download_wgms(tmp_path / "wgms", version="2026-02-10", tables=("state",))


def test_empty_cache_is_not_reused(tmp_path):
    """
    Reject a cached NetCDF that holds no data variables.

    A CDS download in which every year failed leaves ``xr.merge([])`` behind:
    a valid, empty dataset. It opens cleanly and carries whatever request key
    it was stamped with, so without this check it would be reused forever.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    empty = tmp_path / "empty.nc"
    ds = xr.merge([])
    ds.attrs["cds_request_key"] = "abc"
    ds.to_netcdf(empty)
    # It passes every other gate, which is exactly why it needs its own.
    assert dl._cache_key_matches(empty, "abc")
    assert not dl._has_variables(empty)

    real = tmp_path / "real.nc"
    xr.Dataset(
        {"t2m": (("latitude", "longitude"), np.zeros((3, 4)))},
        coords={"latitude": np.arange(3.0), "longitude": np.arange(4.0)},
    ).to_netcdf(real)
    assert dl._has_variables(real)

    assert not dl._has_variables(tmp_path / "absent.nc")


def test_download_request_refuses_an_empty_result(tmp_path, monkeypatch):
    """
    Raise, and cache nothing, when every year of a CDS request fails.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to replace the CDS download.
    """

    def no_downloads(*args, **kwargs):  # pylint: disable=unused-argument
        """
        Stand in for a CDS download whose every year failed.

        Parameters
        ----------
        *args : tuple
            Ignored.
        **kwargs : dict
            Ignored.

        Returns
        -------
        list
            No files, as ``_cds_download_years`` returns when it has logged
            and omitted every year.
        """
        return []

    monkeypatch.setattr(dl, "_cds_download_years", no_downloads)
    monkeypatch.setattr(dl, "_DatastoresClient", lambda *a, **k: object())

    out = tmp_path / "era5.nc"
    with pytest.raises(RuntimeError, match="no data downloaded"):
        dl.download_request(area=(62.0, -145.0, 61.0, -141.0), year=[2000, 2001], file_path=out)
    # Nothing cached, so the next run retries instead of reusing a husk.
    assert not out.exists()


def _part(tmp_path: Path, name: str, var: str, lat_noise: float) -> Path:
    """
    Write one CDS-style per-variable part with a 2-D latitude field.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory to write into.
    name : str
        File name.
    var : str
        Data variable name.
    lat_noise : float
        Offset added to the latitude field (float32 rounding stand-in).

    Returns
    -------
    pathlib.Path
        The written file.
    """
    y, x = np.arange(3.0), np.arange(4.0)
    lat = np.float32(60.0 + y[:, None] * 0.01 + x[None, :] * 0.001 + lat_noise)
    ds = xr.Dataset(
        {var: (("time", "y", "x"), np.random.default_rng(1).random((2, 3, 4)))},
        coords={"time": pd.date_range("1986-01-01", periods=2), "y": y, "x": x, "latitude": (("y", "x"), lat)},
    )
    path = tmp_path / name
    ds.to_netcdf(path)
    return path


def test_float_noise_in_shared_coordinates_does_not_block_the_merge(tmp_path):
    """
    Merge parts whose latitude differs only by float noise, but still fail on a real conflict.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    a = _part(tmp_path, "data_0.nc", "ssrd", 0.0)
    b = _part(tmp_path, "data_1.nc", "ssr", 1e-6)
    out = dl._merge_year_parts([a, b], tmp_path / "year.nc")  # pylint: disable=protected-access
    with xr.open_dataset(out) as merged:
        assert {"ssrd", "ssr"} <= set(merged.data_vars)
        assert merged.latitude.dtype.kind == "f"
    c = _part(tmp_path, "data_2.nc", "t2m", 0.5)  # half a degree is not noise
    with pytest.raises(xr.MergeError):
        dl._merge_year_parts([a, c], tmp_path / "bad.nc")  # pylint: disable=protected-access


def test_a_delivered_zip_is_finished_without_a_new_request(tmp_path):
    """
    Extract and merge a cached ``_cds_<year>.zip`` instead of resubmitting the year.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    dataset, request, year = "reanalysis-test", {"variable": ["ssrd", "ssr"]}, "1986"
    nc_path = dl._cds_year_cache_path(dataset, request, year, tmp_path)  # pylint: disable=protected-access
    parts = [_part(tmp_path, "data_0.nc", "ssrd", 0.0), _part(tmp_path, "data_1.nc", "ssr", 1e-6)]
    archive = dl._cds_year_zip_path(nc_path)  # pylint: disable=protected-access
    with zipfile.ZipFile(archive, "w") as zf:
        for p in parts:
            zf.write(p, p.name)

    class NoSubmit:
        """A client that must not be asked for anything."""

        def submit(self, *args, **kwargs):
            """
            Fail the test if called.

            Parameters
            ----------
            *args : tuple
                Ignored.
            **kwargs : dict
                Ignored.
            """
            raise AssertionError("the year should have been finished from the cached zip")

    files = dl._cds_download_years(
        NoSubmit(), dataset, request, [year], tmp_path, verbose=False
    )  # pylint: disable=protected-access
    assert files == [nc_path]
    with xr.open_dataset(nc_path) as merged:
        assert {"ssrd", "ssr"} <= set(merged.data_vars)
    # Once the year's file exists, the archive and its unpacked parts are gone.
    assert not archive.exists() and not archive.with_suffix("").exists()


class _FlakyCDS:
    """
    Stand in for the CDS client: deliver each year as a small file, except the ones set to fail.

    Parameters
    ----------
    failing : set of str
        Years whose job fails, as MARS fails one now and then.
    """

    def __init__(self, failing: set[str]):
        """
        Set up the stand-in.

        Parameters
        ----------
        failing : set of str
            Years whose job fails.
        """
        self.failing = failing
        self.asked: list[str] = []

    def submit(self, dataset, request):  # pylint: disable=unused-argument
        """
        Accept a request for one year and return its job.

        Parameters
        ----------
        dataset : str
            CDS dataset name.
        request : dict
            The request, with a one-element ``year``.

        Returns
        -------
        object
            A job whose results are a NetCDF file, or an error.
        """
        (year,) = request["year"]
        self.asked.append(year)
        failing = year in self.failing

        class _Results:
            """The delivered file of one job."""

            content_type = "application/x-netcdf"

            def download(self, target):
                """
                Write the year's twelve monthly fields.

                Parameters
                ----------
                target : str
                    Path to write.
                """
                time = np.array([f"{year}-{month:02d}-01" for month in range(1, 13)], dtype="datetime64[ns]")
                xr.Dataset(
                    {"t2m": (("valid_time", "latitude", "longitude"), np.full((12, 2, 2), float(year)))},
                    coords={"valid_time": time, "latitude": [60.0, 60.1], "longitude": [-150.0, -149.9]},
                ).to_netcdf(target)

        class _Job:
            """One submitted request."""

            request_id = f"job-{year}"
            status = "failed" if failing else "successful"

            def get_results(self):
                """
                Return the results, or raise as a failed MARS job does.

                Returns
                -------
                _Results
                    The delivered file.
                """
                if failing:
                    raise RuntimeError("400 Client Error: Bad Request\nThe job failed with: MarsRuntimeError")
                return _Results()

        return _Job()


def test_a_failed_year_is_an_error_and_only_that_year_is_asked_for_again(tmp_path, monkeypatch):
    """
    Refuse a partial download, keep the years that arrived, and retry only the one that failed.

    A year that failed used to be left out of the merged result, which was
    then cached under the key of the whole request: the gap was silent, and
    no later run asked CDS for the missing year again.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the CDS client.
    """
    cds = _FlakyCDS(failing={"1987"})
    monkeypatch.setattr(dl, "_DatastoresClient", lambda **kwargs: cds)
    merged = tmp_path / "era5_tmp_1.nc"
    request = {
        "dataset": "reanalysis-era5-land-monthly-means",
        "area": [60.0, -150.0, 60.1, -149.9],
        "year": [1986, 1987, 1988],
        "variable": ["2m_temperature"],
        "file_path": merged,
    }

    with pytest.raises(RuntimeError, match="1 of 3 years failed to download: 1987") as error:
        dl.download_request(**request)
    # The first line of the reason is quoted; a MARS error runs to pages.
    assert "400 Client Error: Bad Request" in str(error.value)
    assert "MarsRuntimeError" not in str(error.value)
    # Nothing incomplete was cached as the answer to the whole request.
    assert not merged.exists()

    cds.failing = set()
    cds.asked.clear()
    ds = dl.download_request(**request)

    assert cds.asked == ["1987"]
    assert sorted({int(year) for year in ds["valid_time.year"].values}) == [1986, 1987, 1988]
    assert float(ds["t2m"].sel(valid_time="1987-06-01").mean()) == 1987.0


def test_an_archive_left_by_another_request_is_not_used(tmp_path):
    """
    Ask CDS for a year even when a different request's archive for that year lies in the directory.

    The archives were named for the year alone. Preparing the ERA5 forcing
    makes four requests in one directory, and the daily means of every year
    were "finished" from the archives the monthly means had left there:
    monthly ``t2m`` and ``tp`` where daily ``t2m`` was asked for.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    year = "1986"
    monthly = ("reanalysis-era5-single-levels-monthly-means", {"variable": ["2m_temperature", "total_precipitation"]})
    daily = ("derived-era5-single-levels-daily-statistics", {"variable": ["2m_temperature"]})
    parts = [_part(tmp_path, "data_0.nc", "t2m", 0.0), _part(tmp_path, "data_1.nc", "tp", 1e-6)]
    # What the monthly request leaves when its merge has not finished, and what
    # older versions left behind after every delivery.
    theirs = dl._cds_year_zip_path(
        dl._cds_year_cache_path(*monthly, year, tmp_path)
    )  # pylint: disable=protected-access
    for leftover in (theirs, tmp_path / f"_cds_{year}.zip"):
        with zipfile.ZipFile(leftover, "w") as zf:
            for p in parts:
                zf.write(p, p.name)
    mine = dl._cds_year_cache_path(*daily, year, tmp_path)  # pylint: disable=protected-access
    assert dl._cds_year_zip_path(mine) != theirs  # pylint: disable=protected-access

    class Asked(Exception):
        """Raised when the client is asked for the year, which is what should happen."""

    class Client:
        """A client that records being asked."""

        def submit(self, dataset, request):
            """
            Stop the test at the request.

            Parameters
            ----------
            dataset : str
                Requested dataset.
            request : dict
                The request.
            """
            raise Asked(dataset, request["year"])

    with pytest.raises(Asked) as asked:
        dl._cds_download_years(Client(), *daily, [year], tmp_path, verbose=False)  # pylint: disable=protected-access
    assert asked.value.args == (daily[0], [year])
    assert not mine.exists()


def test_gulkana_2024_is_unpacked_once(tmp_path, monkeypatch):
    """
    Unpack the field data of 2024 and do not fetch them twice.

    Parameters
    ----------
    tmp_path : Path
        Pytest's temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces the network calls.
    """
    fetched = []

    def fake_download(url, dest, force_overwrite=False, attempts=500):  # pylint: disable=unused-argument
        """
        Record the URL and write an archive like the one behind it.

        Parameters
        ----------
        url : str
            Source URL.
        dest : Path
            Destination.
        force_overwrite : bool
            Ignored.
        attempts : int
            Ignored.

        Returns
        -------
        Path
            The destination.
        """
        fetched.append(url)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as zf:
            for name in ("gulkana_2024_data/1_meteo/a.csv", "gulkana_2024_data/README.pdf", "__MACOSX/junk"):
                zf.writestr(name, "x\n")
        return Path(dest)

    monkeypatch.setattr(dl, "download_resumable", fake_download)
    folder = dl.download_gulkana_2024(tmp_path / "gulkana")
    assert folder == tmp_path / "gulkana" / "data" / "gulkana_2024_data"
    assert (folder / "1_meteo" / "a.csv").exists() and not (tmp_path / "gulkana" / "data" / "__MACOSX").exists()
    dl.download_gulkana_2024(tmp_path / "gulkana")
    assert fetched == [dl.GULKANA_2024_URL]
