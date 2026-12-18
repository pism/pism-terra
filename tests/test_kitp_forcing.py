"""
Tests for the raw KITP forcing helpers in ``pism_terra.kitp.forcing``.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pism_terra.kitp.forcing import _precipitation_scale, _raw_forcing_files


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
