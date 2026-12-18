"""
Tests for the raw KITP forcing helpers in ``pism_terra.kitp.forcing``.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pism_terra.kitp.forcing import (
    _check_seasonal_cycle,
    _monthly_climatology,
    _orog_file,
    _orography,
    _precipitation_scale,
    _raw_forcing_files,
)

# Month starts (days since 2000-04-01, proleptic Gregorian) of the PAMIP
# record order: December 2000, then January to November 2001.
_DEC_FIRST_STARTS = [244, 275, 306, 334, 365, 395, 61, 91, 122, 153, 183, 214]
_DEC_FIRST_ENDS = [275, 306, 334, 365, 395, 426, 91, 122, 153, 183, 214, 244]


def _write_pr(path: Path, units: str | None) -> Path:
    """
    Write a one-value precipitation file with the given units.

    Parameters
    ----------
    path : Path
        Output file.
    units : str or None
        Units attribute of ``pr``; ``None`` leaves it out.

    Returns
    -------
    Path
        The written file.
    """
    attrs = {} if units is None else {"units": units}
    xr.Dataset({"pr": (("time",), np.array([1.0e-5]), attrs)}).to_netcdf(path)
    return path


@pytest.mark.parametrize(
    "units, expected",
    [
        ("kg m-2 s-1", 1.0),
        ("kg/m2/s", 1.0),
        ("m/s", 1000.0),
        ("mm/day", 1.0 / 86400.0),
    ],
)
def test_precipitation_scale(tmp_path: Path, units: str, expected: float) -> None:
    """
    Mass fluxes pass through, depth rates are scaled by the density of water.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    units : str
        Units attribute written to ``pr``.
    expected : float
        Expected multiplier to kg m-2 s-1.
    """
    path = _write_pr(tmp_path / "pr.nc", units)
    assert _precipitation_scale(path) == pytest.approx(expected)


@pytest.mark.parametrize("units", [None, "K"])
def test_precipitation_scale_rejects(tmp_path: Path, units: str | None) -> None:
    """
    Missing or non-precipitation units are refused.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    units : str or None
        Units attribute written to ``pr``.
    """
    path = _write_pr(tmp_path / "pr.nc", units)
    with pytest.raises(ValueError):
        _precipitation_scale(path)


def test_raw_forcing_files_daily_pr_for_pa_ext(tmp_path: Path) -> None:
    """
    The ``pa-*-ext`` experiments read ``pr_day`` files, the rest ``pr_Amon``.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    files = _raw_forcing_files(tmp_path, "CESM1-WACCM-SC", "pa-pdSIC-ext", "pa-futArcSIC-ext")
    assert files["ff_pr"].name == "pr_day_CESM1-WACCM-SC_pa-futArcSIC-ext.nc"
    assert files["pd_pr"].name == "pr_day_CESM1-WACCM-SC_pa-pdSIC-ext.nc"
    assert files["ff_tas"].name == "tas_Amon_CESM1-WACCM-SC_pa-futArcSIC-ext.nc"

    files = _raw_forcing_files(tmp_path, "CESM2", "pdSST-pdSIC", "futSST-pdSIC")
    assert files["ff_pr"] == tmp_path / "CESM2" / "futSST-pdSIC" / "pr_Amon_CESM2_futSST-pdSIC.nc"


def _write_monthly(  # pylint: disable=too-many-positional-arguments
    path: Path, var: str, units: str, starts: list[int], ends: list[int], months: list[int]
) -> Path:
    """
    Write a 12-record field whose value in each record is its calendar month.

    The ``time`` coordinate is a string labelled January-December regardless of
    the record order, as in the PAMIP files.

    Parameters
    ----------
    path : Path
        Output file.
    var : str
        Variable name.
    units : str
        Units of ``var``.
    starts, ends : list of int
        Time bounds (days since 2000-04-01) of each record.
    months : list of int
        Calendar month of each record, written as the field value.

    Returns
    -------
    Path
        The written file.
    """
    values = np.broadcast_to(np.array(months, dtype="float64")[:, None, None], (12, 2, 3)).copy()
    ds = xr.Dataset(
        {
            var: (("time", "lat", "lon"), values, {"units": units}),
            "time_bnds": (
                ("time", "bnds"),
                np.column_stack([starts, ends]).astype("float64"),
                {"units": "days since 2000-04-01", "calendar": "proleptic_gregorian"},
            ),
        },
        coords={
            "time": ("time", np.array([f"2000-{m:02d}-15" for m in range(1, 13)], dtype=object)),
            "lat": ("lat", [60.0, 70.0]),
            "lon": ("lon", [300.0, 310.0, 320.0]),
        },
    )
    ds.to_netcdf(path)
    return path


def test_monthly_climatology_reorders_december_first(tmp_path: Path) -> None:
    """
    A December-first file is returned January to December, whatever its time labels say.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    months = [12] + list(range(1, 12))
    path = _write_monthly(tmp_path / "tas.nc", "tas", "K", _DEC_FIRST_STARTS, _DEC_FIRST_ENDS, months)
    da = _monthly_climatology(path, "tas", "K")
    assert da["month"].values.tolist() == list(range(1, 13))
    assert da.isel(lat=0, lon=0).values.tolist() == list(range(1, 13))


def test_monthly_climatology_converts_units(tmp_path: Path) -> None:
    """
    Temperature in degC is returned in K.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    months = [12] + list(range(1, 12))
    path = _write_monthly(tmp_path / "tas.nc", "tas", "degC", _DEC_FIRST_STARTS, _DEC_FIRST_ENDS, months)
    da = _monthly_climatology(path, "tas", "K")
    assert float(da.isel(month=0, lat=0, lon=0)) == pytest.approx(1.0 + 273.15)


def test_monthly_climatology_rejects_repeated_month(tmp_path: Path) -> None:
    """
    A file that does not hold every calendar month once is refused.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    starts = list(_DEC_FIRST_STARTS)
    ends = list(_DEC_FIRST_ENDS)
    starts[0], ends[0] = starts[1], ends[1]  # two Januaries, no December
    path = _write_monthly(tmp_path / "tas.nc", "tas", "K", starts, ends, [1] * 12)
    with pytest.raises(ValueError, match="one record per calendar month"):
        _monthly_climatology(path, "tas", "K")


def test_orography_checks_grid(tmp_path: Path) -> None:
    """
    Orography on the forcing grid is returned in m; on another grid it is refused.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    months = [12] + list(range(1, 12))
    tas = _monthly_climatology(
        _write_monthly(tmp_path / "tas.nc", "tas", "K", _DEC_FIRST_STARTS, _DEC_FIRST_ENDS, months), "tas", "K"
    )
    gcm_dir = tmp_path / "GCM"
    gcm_dir.mkdir()
    orog = xr.Dataset(
        {"orog": (("lat", "lon"), np.full((2, 3), 1.5), {"units": "km"})},
        coords={"lat": [60.0, 70.0], "lon": [300.0, 310.0, 320.0]},
    )
    orog.to_netcdf(gcm_dir / "orog_fx_GCM_piControl_r1i1p1f1_gn.nc")
    path = _orog_file(tmp_path, "GCM")
    assert path is not None
    assert np.allclose(_orography(path, tas).values, 1500.0)

    orog.assign_coords(lat=[61.0, 71.0]).to_netcdf(gcm_dir / "other.nc")
    with pytest.raises(ValueError, match="does not match"):
        _orography(gcm_dir / "other.nc", tas)
    assert _orog_file(tmp_path, "MISSING") is None


def test_monthly_climatology_month_offset(tmp_path: Path) -> None:
    """
    A month offset of -1 moves each record one month earlier (CESM2 bounds).

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory.
    """
    # Bounds say December first, but every record actually holds the month before.
    actual = [11, 12] + list(range(1, 11))
    path = _write_monthly(tmp_path / "tas.nc", "tas", "K", _DEC_FIRST_STARTS, _DEC_FIRST_ENDS, actual)
    da = _monthly_climatology(path, "tas", "K", month_offset=-1)
    assert da.isel(lat=0, lon=0).values.tolist() == list(range(1, 13))


def _seasonal_temperature(shift: int) -> xr.DataArray:
    """
    Return a northern mid-latitude temperature cycle peaking in July, shifted by ``shift`` months.

    Parameters
    ----------
    shift : int
        Months the cycle is shifted by.

    Returns
    -------
    xarray.DataArray
        Temperature on ``(month, lat, lon)``.
    """
    months = np.arange(1, 13)
    cycle = 280.0 - 10.0 * np.cos(2 * np.pi * (months - 1 - shift) / 12)  # coldest in January, warmest in July
    values = np.broadcast_to(cycle[:, None, None], (12, 2, 3)).copy()
    return xr.DataArray(
        values, dims=("month", "lat", "lon"), coords={"month": months, "lat": [45.0, 60.0], "lon": [0.0, 1.0, 2.0]}
    )


def test_check_seasonal_cycle() -> None:
    """
    A July-peaking cycle passes; one shifted by a month is refused.
    """
    _check_seasonal_cycle(_seasonal_temperature(0))
    with pytest.raises(ValueError, match="warmest in month 8"):
        _check_seasonal_cycle(_seasonal_temperature(1))
