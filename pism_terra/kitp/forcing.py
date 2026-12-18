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
# Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA

# pylint: disable=too-many-positional-arguments,unused-import,broad-exception-caught

"""
Prepare KITP Greenland data sets.
"""

import logging
import os
import re
import shutil
import tempfile
import time
from argparse import ArgumentParser
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed as cf_as_completed
from pathlib import Path
from typing import Any

import cf_xarray
import cftime
import geopandas as gpd
import numpy as np
import pandas as pd
import pint_xarray
import rioxarray  # pylint: disable=unused-import
import toml
import xarray as xr
import xarray_regrid.methods.conservative  # pylint: disable=unused-import
from cdo import Cdo
from cf_xarray.units import units as ureg
from dask.distributed import Client, as_completed
from pyfiglet import Figlet
from pyproj import Proj
from rasterio.enums import Resampling
from tqdm import tqdm

from pism_terra.aws import s3_to_local
from pism_terra.domain import create_domain
from pism_terra.download import carra_download_request, download_hirham, unzip_files
from pism_terra.glacier.climate import check_carra2_steps
from pism_terra.grids import load_grid
from pism_terra.raster import add_time_bounds, create_ds
from pism_terra.vector import dissolve
from pism_terra.workflow import check_xr_fully, check_xr_lazy

logger = logging.getLogger(__name__)

xr.set_options(keep_attrs=True)

hirham_grid = load_grid("hirham")
bedmachine_grid = load_grid("bedmachine")
carra2_grid = load_grid("carra2")
ismip6_grid = load_grid("ismip6")


def process_carra2(
    data_dir: str | Path,
    output_file: str | Path,
    year: list[str | int] = [
        "1986",
        "1987",
        "1988",
        "1991",
        "1992",
        "1993",
        "1996",
        "1997",
        "1998",
        "2001",
        "2002",
        "2003",
        "2006",
        "2007",
        "2008",
        "2011",
        "2012",
        "2013",
        "2016",
        "2017",
        "2018",
        "2021",
        "2022",
        "2023",
    ],
    max_workers: int = 8,
    force_overwrite: bool = False,
    **kwargs,
):
    """
    Download monthly CARRA2 reanalysis and write a NetCDF.

    Parameters
    ----------
    data_dir : Union[str, Path]
        Directory containing the input data.
    output_file : Union[str, Path]
        Path to the output NetCDF file.
    year : list[str | int]
        List of years to download.
    max_workers : int, default 8
        Maximum number of concurrent CDS download requests.
    force_overwrite : bool, default False
        If ``True``, recompute intermediate and output files even if they exist.
    **kwargs
        Additional keyword arguments forwarded to :func:`download_request`
        (e.g., alternate ``variable`` sequences, custom authentication/session
        options, or client settings). These are passed unchanged to the CDS
        retrieval helper.

    Notes
    -----
    - Output variables:
      - ``air_temp`` (K) from CARRA ``t2m``.
      - ``precipitation`` (kg m^-2 day^-1) from CARRA ``tp`` (converted).
    - ``time_bounds`` are added for CF-style climatological metadata.
    - If missing values are detected in the regional subset, the function
      patches them from the global reanalysis (same period).
    """

    print("")
    print("Generate historical climate")
    print("-" * 120)

    carra2_path = data_dir / Path("carra2")
    carra2_path.mkdir(exist_ok=True)
    carra2_grid_path = carra2_path / Path("carra2_grid.txt")
    carra2_grid_path.write_text(carra2_grid)
    target_grid_path = carra2_path / Path("ismip6_grid.txt")
    target_grid_path.write_text(ismip6_grid)

    precipitation_dataset = "reanalysis-pan-carra-means"
    precipitation_request = {
        "time_aggregation": "monthly",
        "level_type": "single_levels",
        "variable": ["total_precipitation"],
        "product_type": "forecast_based",
        "year": year,
        "month": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"],
        "data_format": "netcdf",
        "area": [90, -180, 40, 180],
    }

    precipitation_files = carra_download_request(
        precipitation_dataset,
        precipitation_request,
        file_path=carra2_path / Path("pr.nc"),
        max_workers=max_workers,
        **kwargs,  # pass the full CARRA request dict
    )

    temperature_dataset = "reanalysis-pan-carra-means"
    temperature_request = {
        "time_aggregation": "daily",
        "level_type": "single_levels",
        "variable": ["2m_temperature"],
        "product_type": "analysis_based",
        "year": year,
        "month": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"],
        "day": [
            "01",
            "02",
            "03",
            "04",
            "05",
            "06",
            "07",
            "08",
            "09",
            "10",
            "11",
            "12",
            "13",
            "14",
            "15",
            "16",
            "17",
            "18",
            "19",
            "20",
            "21",
            "22",
            "23",
            "24",
            "25",
            "26",
            "27",
            "28",
            "29",
            "30",
            "31",
        ],
        "data_format": "netcdf",
        "area": [90, -180, 40, 180],
    }

    temperature_files = carra_download_request(
        temperature_dataset,
        temperature_request,
        file_path=carra2_path / Path("tas.nc"),
        max_workers=max_workers,
        **kwargs,  # pass the full CARRA request dict
    )

    logger.info(
        "Downloaded %d precipitation files, %d temperature files", len(precipitation_files), len(temperature_files)
    )

    grid = str(carra2_grid_path.resolve())
    cdo = Cdo()
    cdo.debug = True

    # --- Step 1: per-year batches (setgrid, settaxis, monmean) ---

    pr_sorted = sorted(precipitation_files)
    tas_sorted = sorted(temperature_files)

    batches = []
    for yr, pr_f, tas_f in zip(year, pr_sorted, tas_sorted):
        batch_out = str((carra2_path / f"batch_{yr}.nc").resolve())
        batches.append((yr, str(pr_f), str(tas_f), batch_out))

    def _process_carra2_batch(args):
        """
        Process a single year-batch: fix grid/time, compute monmean, merge.

        Parameters
        ----------
        args : tuple
            A ``(yr, pr_f, tas_f, batch_out)`` tuple with the year string,
            precipitation file, temperature file, and output path.

        Returns
        -------
        str
            Path to the merged output file.
        """
        yr, pr_f, tas_f, batch_out = args
        tmp = carra2_path
        cdo_local = Cdo(tempdir=tmp)

        # Precipitation: monthly means (already monthly data, just fix grid + time)
        pr_fixed = os.path.join(tmp, f"pr_{yr}.nc")
        cdo_local.setgrid(
            grid,
            input=f"""-setattribute,precipitation@units="kg m^-2 day^-1" -chname,tp,precipitation """
            f"""-settbounds,1mon -setreftime,{yr}-01-01 -settunits,days -settaxis,{yr}-01-15,00:00:00,1mon {pr_f}""",
            output=pr_fixed,
            options="--reduce_dim -f nc4 -z zip_2",
        )

        # Temperature: aggregate daily -> monthly mean
        tas_mm = os.path.join(tmp, f"tas_mm_{yr}.nc")
        cdo_local.monmean(
            input=f"""-setgrid,{grid} -chname,t2m,air_temp """
            f"""-settbounds,1day -setreftime,{yr}-01-01 -settunits,days -settaxis,{yr}-01-01,00:00:00,1day {tas_f}""",
            output=tas_mm,
            options="--reduce_dim -f nc4 -z zip_2",
        )

        # Merge pr + tas_mm for this year
        cdo_local.merge(
            input=f"{pr_fixed} {tas_mm}",
            output=batch_out,
            options="-f nc4 -z zip_2",
        )
        # Clean up per-year intermediate files only (not the shared directory)
        for f in (pr_fixed, tas_mm):
            Path(f).unlink(missing_ok=True)
        return batch_out

    # Only process batches that don't already exist (unless force_overwrite)
    batches_to_run = [b for b in batches if (not check_xr_lazy(b[3])) or force_overwrite]
    if batches_to_run:
        logger.info("CDO: processing %d year batches (setgrid + monmean)...", len(batches_to_run))
        for yr, pr_f, tas_f, _ in batches_to_run:
            check_carra2_steps(pr_f, yr, "precipitation")
            check_carra2_steps(tas_f, yr, "2 m temperature", "daily")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_process_carra2_batch, b): b for b in batches_to_run}
            for future in tqdm(cf_as_completed(futures), total=len(futures), desc="Processing CARRA2 batches"):
                future.result()
    else:
        logger.info("CDO: all %d year batches already exist, skipping.", len(batches))

    batch_files = sorted(b[3] for b in batches)

    # --- Step 2: mergetime all year batches, then ymonmean ---
    merged_file = carra2_path / "merged_monthly.nc"
    if (not check_xr_lazy(merged_file)) or force_overwrite:
        logger.info("CDO: merging %d year batches...", len(batch_files))
        cdo.mergetime(
            input=" ".join(batch_files),
            output=str(merged_file.resolve()),
            options=f"-f nc4 -z zip_2 -P {max_workers}",
        )

    # --- Step 3: multi-year monthly mean + remap ---
    if (not check_xr_lazy(output_file)) or force_overwrite:
        logger.info("CDO: computing multi-year monthly mean and remapping to target grid...")
        ds = cdo.remapycon(
            str(target_grid_path.resolve()),
            input=f"-ymonmean {merged_file}",
            options=f"-f nc4 -z zip_2 -P {max_workers}",
            returnXDataset=True,
        )

        logger.info("CDO: done")

        ds = ds.drop_vars("time_bnds", errors="ignore")

        month_lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        bounds_start = np.cumsum([0] + month_lengths[:-1]).astype("float64")
        bounds_end = np.cumsum(month_lengths).astype("float64")
        time_mid = (bounds_start + bounds_end) / 2.0

        time_bounds = np.column_stack([bounds_start, bounds_end])

        ds = ds.assign_coords(time=("time", time_mid))
        ds["time"].attrs.update(
            {
                "standard_name": "time",
                "units": "days since 0001-01-01",
                "calendar": "365_day",
                "bounds": "time_bounds",
            }
        )
        ds["time_bounds"] = (("time", "nv"), time_bounds)

        for var in list(ds.data_vars) + list(ds.coords):
            ds[var].attrs.pop("missing_value", None)
            ds[var].attrs.pop("_FillValue", None)
            ds[var].encoding["missing_value"] = None
            ds[var].encoding["_FillValue"] = None

        ds.to_netcdf(output_file)


def process_hirham(
    output_file: str | Path,
    data_dir: str | Path,
    vars_dict: dict,
    overwrite: bool = False,
    max_workers: int = 4,
    start_year: int = 1980,
    end_year: int = 2021,
) -> None:
    """
    Prepare and process HIRHAM data and save the output to a NetCDF file.

    Parameters
    ----------
    output_file : Union[str, Path]
        Path to the output NetCDF file.
    data_dir : Union[str, Path]
        Directory containing the input data.
    vars_dict : Dict
        Dictionary of variables to process with their attributes.
    overwrite : bool, optional
        Whether to overwrite existing files, by default False.
    max_workers : int, optional
        Maximum number of parallel workers, by default 4.
    start_year : int, optional
        Starting year for processing, by default 1980.
    end_year : int, optional
        Ending year for processing, by default 2021.
    """
    print("Processing HIRHAM")

    hirham_dir = data_dir / Path("hirham")
    hirham_dir.mkdir(parents=True, exist_ok=True)
    hirham_nc_dir = hirham_dir / Path("nc")
    hirham_nc_dir.mkdir(parents=True, exist_ok=True)
    hirham_zip_dir = hirham_dir / Path("zip")
    hirham_zip_dir.mkdir(parents=True, exist_ok=True)

    responses = sorted(f for f in hirham_zip_dir.glob("*.zip") if start_year <= int(f.stem) <= end_year)

    responses = unzip_files(
        responses,
        output_dir=hirham_nc_dir,
        overwrite=overwrite,
        max_workers=max_workers,
    )
    hirham_grid_path = hirham_dir / Path("hirham_grid.txt")
    hirham_grid_path.write_text(hirham_grid)
    target_grid_path = hirham_dir / Path("ismip6_grid.txt")
    target_grid_path.write_text(ismip6_grid)

    # Initialize an empty list to store the parts of the string
    chname_parts = []

    # Iterate over the dictionary items
    for key, value in vars_dict.items():
        chname_parts.append(key)
        chname_parts.append(value["pism_name"])
    chname = ",".join(chname_parts)

    # Initialize an empty list to store the parts of the string
    setattribute_parts = []

    # Iterate over the dictionary items
    for key, value in vars_dict.items():
        setattribute_parts.append(f"""{key}@units='{value["units"]}'""")
    setattribute = ",".join(setattribute_parts)

    print("Merging daily files and calculate multi-year monthly means.")

    cdo = Cdo()
    cdo.debug = True

    # First merge daily files in batches to avoid "Argument list too long"
    merged_file = hirham_nc_dir / "merged_daily.nc"
    print("Merging daily files in batches...")
    batches = []
    for year in range(start_year, end_year + 1):
        responses = list((hirham_nc_dir / str(year)).glob("Daily*.nc"))
        batch = sorted([str(p.resolve()) for p in responses])
        batch_out = str((hirham_nc_dir / f"batch_{year}.nc").resolve())
        batches.append((year, batch, batch_out))

    missing_years = [year for year, batch, _ in batches if not batch]
    if missing_years:
        raise FileNotFoundError(
            f"No HIRHAM5 daily files (Daily*.nc) for {len(missing_years)} of {len(batches)} years "
            f"({missing_years[0]}-{missing_years[-1]}) under {hirham_nc_dir.resolve()}/<year>/, and no "
            f"<year>.zip archives in {hirham_zip_dir.resolve()} to extract them from. The DMI server is "
            "offline, so point --data-path at a directory whose hirham/ sub-directory holds the data."
        )

    def _merge_batch(args):
        """
        Merge and process a single year-batch of daily HIRHAM files.

        Parameters
        ----------
        args : tuple
            A ``(batch, batch_out)`` pair where *batch* is a list of input
            file paths and *batch_out* is the output file path.

        Returns
        -------
        str
            Path to the merged output file.
        """
        year, batch, batch_out = args
        tmpdir = tempfile.mkdtemp()
        cdo_local = Cdo(tempdir=tmpdir)
        merged = os.path.join(tmpdir, f"merged_{year}.nc")
        cdo_local.setrtomiss(
            "-1e40,-1e10",
            input=f"""-setmissval,-9e33 -selvar,surface_albedo,surface_runoff_flux,surface_melt_flux,climatic_mass_balance,precipitation,air_temp -setreftime,{start_year}-01-01 -settbounds,day -settaxis,"{year}-01-01" -setattribute,precipitation@standard_name="precipitation_flux" -setattribute,precipitation@units="kg m^-2 day^-1"  -aexpr,"precipitation=snowfall" -chname,{chname} -setattribute,{setattribute} -selvar,{",".join(vars_dict.keys())} -setgrid,{str(hirham_grid_path.resolve())} -mergetime """
            + " ".join(batch),
            output=merged,
            options="-f nc4 -z zip_2 -P 1",
        )
        cdo_local.monmean(
            input=merged,
            output=batch_out,
            options="-f nc4 -z zip_2 -P 1",
        )
        shutil.rmtree(tmpdir, ignore_errors=True)

        return batch_out

    batch_files = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_merge_batch, b): b for b in batches}
        for future in tqdm(cf_as_completed(futures), total=len(futures), desc="Merging batches"):
            batch_files.append(future.result())
    batch_files.sort()

    if len(batch_files) > 1:
        cdo.mergetime(
            input=" ".join(batch_files), output=str(merged_file.resolve()), options=f"-f nc4 -z zip_2 -P {max_workers}"
        )
        for bf in batch_files:
            Path(bf).unlink(missing_ok=True)
    else:
        Path(batch_files[0]).rename(merged_file)

    start = time.time()
    ds = cdo.setmisstodis(
        input=f"""-remapycon,{str(target_grid_path.resolve())} -ymonmean {merged_file}""",
        options=f"-f nc4 -z zip_2 -P {max_workers}",
        returnXDataset=True,
    )
    merged_file.unlink(missing_ok=True)

    ds = ds.drop_vars("time_bnds", errors="ignore")

    month_lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    bounds_start = np.cumsum([0] + month_lengths[:-1]).astype("float64")
    bounds_end = np.cumsum(month_lengths).astype("float64")
    time_mid = (bounds_start + bounds_end) / 2.0

    time_bounds = np.column_stack([bounds_start, bounds_end])

    ds = ds.assign_coords(time=("time", time_mid))
    ds["time"].attrs.update(
        {"standard_name": "time", "units": "days since 0001-01-01", "calendar": "365_day", "bounds": "time_bounds"}
    )
    ds["time_bounds"] = (("time", "nv"), time_bounds)

    for var in list(ds.data_vars) + list(ds.coords):
        ds[var].attrs.pop("missing_value", None)
        ds[var].attrs.pop("_FillValue", None)
        ds[var].encoding["missing_value"] = None
        ds[var].encoding["_FillValue"] = None

    ds.to_netcdf(output_file)

    end = time.time()
    time_elapsed = end - start
    print(f"Time elapsed {time_elapsed:.0f}s")


def prepare_carra2_climatology(
    output_path: Path | str,
    year: list[str | int],
    version: str,
    n_workers: int = 4,
    force_overwrite: bool = False,
) -> Path:
    """
    Process baseline monthly climatology.

    Parameters
    ----------
    output_path : Path or str
        Output directory.
    year : list[str] or list[int]
        List of years.
    version : str
        Version string appended to the output filename.
    n_workers : int, optional
        Number of dask workers, by default 4.
    force_overwrite : bool, default ``False``
        If ``True``, downstream helpers may regenerate intermediate/final artifacts
        even if cache files exist.

    Returns
    -------
    Path
        Path to the output climatology file.
    """
    start_time = time.perf_counter()

    output_path = Path(output_path)

    output_file = output_path / Path(f"CARRA2_YMM_{version}.nc")
    if (not check_xr_lazy(output_file)) or force_overwrite:
        process_carra2(
            data_dir=output_path,
            output_file=output_file,
            year=year,
            max_workers=n_workers,
        )

    elapsed = time.perf_counter() - start_time
    print(f"Total processing time: {elapsed:.2f} seconds")

    return output_file


def prepare_hirham5_climatology(
    output_file: Path | str,
    data_path: Path | str,
    start_year: int,
    end_year: int,
    n_workers: int = 4,
    force_overwrite: bool = False,
):
    """
    Process baseline monthly climatology.

    Parameters
    ----------
    output_file : Path or str
        Output file.
    data_path : Path or str
        Data path.
    start_year : int
        First year of the baseline period.
    end_year : int
        Last year of the baseline period.
    n_workers : int, optional
        Number of dask workers, by default 4.
    force_overwrite : bool, default ``False``
        If ``True``, downstream helpers may regenerate intermediate/final artifacts
        even if cache files exist.
    """
    start_time = time.perf_counter()

    hirham_vars_dict: dict[str, dict[str, str]] = {
        "albedom": {"pism_name": "surface_albedo", "units": ""},
        "tas": {"pism_name": "air_temp", "units": "kelvin"},
        "gld": {"pism_name": "climatic_mass_balance", "units": "kg m^-2 day^-1"},
        "rogl": {"pism_name": "surface_runoff_flux", "units": "kg m^-2 day^-1"},
        "snmel": {"pism_name": "surface_melt_flux", "units": "kg m^-2 day^-1"},
        "rainfall": {"pism_name": "rainfall", "units": "kg m^-2 day^-1"},
        "snfall": {"pism_name": "snowfall", "units": "kg m^-2 day^-1"},
    }

    if (not check_xr_lazy(output_file)) or force_overwrite:
        process_hirham(
            output_file,
            data_path,
            vars_dict=hirham_vars_dict,
            start_year=start_year,
            end_year=end_year,
            max_workers=n_workers,
        )

    elapsed = time.perf_counter() - start_time
    print(f"Total processing time: {elapsed:.2f} seconds")


WATER_DENSITY = 1000.0  # kg m-3, converts a precipitation depth rate to a mass flux


def _precipitation_scale(path: Path, var: str = "pr") -> float:
    """
    Return the factor that converts a precipitation file's ``var`` to kg m-2 s-1.

    Most raw KITP precipitation is a mass flux (``kg m-2 s-1``), but some files
    (e.g. CESM1-WACCM-SC ``pa-*-ext``) store a water-equivalent depth rate
    (``m/s``), which is scaled by the density of water.

    Parameters
    ----------
    path : Path
        NetCDF file holding ``var``.
    var : str, optional
        Precipitation variable name, by default ``"pr"``.

    Returns
    -------
    float
        Multiplier taking ``var`` to kg m-2 s-1.

    Raises
    ------
    ValueError
        If ``var`` has no units or units that are neither a mass flux nor a depth rate.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        units = ds[var].attrs.get("units")
    if not units:
        raise ValueError(f"{path}: '{var}' has no units attribute")
    q = ureg.Quantity(1.0, units)
    if q.check("[length] / [time]"):
        q = q * ureg.Quantity(WATER_DENSITY, "kg m^-3")
    if not q.check("[mass] / [length] ** 2 / [time]"):
        raise ValueError(f"{path}: cannot convert '{var}' units {units!r} to kg m-2 s-1")
    return float(q.to("kg m^-2 s^-1").magnitude)


def _raw_forcing_files(forcing_path: Path, gcm: str, pd_forcing: str, ff: str) -> dict[str, Path]:
    """
    Return the raw KITP forcing files one anomaly needs.

    Parameters
    ----------
    forcing_path : Path
        Local root of the raw forcing tree (``<gcm>/<experiment>/<var>_<freq>_<gcm>_<experiment>.nc``).
    gcm : str
        GCM name.
    pd_forcing : str
        Present-day (reference) experiment.
    ff : str
        Future experiment.

    Returns
    -------
    dict[str, Path]
        Paths keyed ``ff_tas``, ``ff_pr``, ``pd_tas``, ``pd_pr``.
    """

    def _file(var: str, experiment: str) -> Path:
        """
        Return the raw file of one variable and experiment.

        Parameters
        ----------
        var : str
            Variable name (``tas`` or ``pr``).
        experiment : str
            Experiment name.

        Returns
        -------
        Path
            Path to the raw NetCDF file.
        """
        freq = "day" if (var == "pr" and experiment in ("pa-futArcSIC-ext", "pa-pdSIC-ext")) else "Amon"
        return forcing_path / gcm / experiment / f"{var}_{freq}_{gcm}_{experiment}.nc"

    return {
        "ff_tas": _file("tas", ff),
        "ff_pr": _file("pr", ff),
        "pd_tas": _file("tas", pd_forcing),
        "pd_pr": _file("pr", pd_forcing),
    }


def _orog_file(forcing_path: Path, gcm: str) -> Path | None:
    """
    Return the CMIP6 ``orog`` (surface altitude) file of one GCM.

    Parameters
    ----------
    forcing_path : Path
        Local root of the raw forcing tree.
    gcm : str
        GCM name.

    Returns
    -------
    Path or None
        ``<forcing_path>/<gcm>/orog_fx_<gcm>_*.nc``, or ``None`` if there is none.

    Raises
    ------
    ValueError
        If more than one orography file is found for ``gcm``.
    """
    files = sorted((forcing_path / gcm).glob(f"orog_fx_{gcm}_*.nc"))
    if len(files) > 1:
        raise ValueError(f"More than one orography file for {gcm}: {[f.name for f in files]}")
    return files[0] if files else None


def _record_months(ds: xr.Dataset, source: str = "") -> np.ndarray:
    """
    Return the calendar month (1-12) of each time record, read from its bounds.

    The month is that of the midpoint of each record's time bounds, so the
    record order in the file and any ``time`` labels are not trusted (the PAMIP
    files label their records January-December but start in December).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset opened with ``decode_times=False``.
    source : str, optional
        Name used in error messages.

    Returns
    -------
    numpy.ndarray
        Month of each record, in file order.

    Raises
    ------
    ValueError
        If the bounds are missing or carry no units.
    """
    time = ds["time"]
    bounds_name = time.attrs.get("bounds")
    if bounds_name not in ds:
        bounds_name = next((b for b in ("time_bnds", "time_bounds") if b in ds), None)
    if bounds_name is None:
        raise ValueError(f"{source}: no time bounds to read the months from")
    bounds = ds[bounds_name]
    units = bounds.attrs.get("units") or time.attrs.get("units")
    calendar = bounds.attrs.get("calendar") or time.attrs.get("calendar", "standard")
    if not units:
        raise ValueError(f"{source}: time bounds '{bounds_name}' have no units")
    mid = bounds.values.astype("float64").mean(axis=1)
    return np.array([d.month for d in cftime.num2date(mid, units, calendar)])


def _monthly_climatology(path: Path, var: str, units: str, month_offset: int = 0) -> xr.DataArray:
    """
    Read a 12-record monthly field, ordered January to December, in ``units``.

    Parameters
    ----------
    path : Path
        NetCDF file holding ``var`` on ``(time, lat, lon)``.
    var : str
        Variable name.
    units : str
        Target units (``"K"`` or ``"kg m^-2 s^-1"``).
    month_offset : int, optional
        Months added to the month read from the time bounds, for files whose
        bounds are known to be shifted (e.g. ``-1`` for CESM2, whose bounds are
        one month late). Default 0.

    Returns
    -------
    xarray.DataArray
        ``var`` on ``(month, lat, lon)`` with ``month`` = 1..12.

    Raises
    ------
    ValueError
        If the file does not hold each calendar month exactly once.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        months = (_record_months(ds, source=str(path)) - 1 + month_offset) % 12 + 1
        if sorted(months.tolist()) != list(range(1, 13)):
            raise ValueError(f"{path}: expected one record per calendar month, found months {months.tolist()}")
        if var == "pr":
            scale = _precipitation_scale(path, var)
            values = ds[var].values.astype("float64") * scale
        else:
            src_units = ds[var].attrs.get("units")
            if not src_units:
                raise ValueError(f"{path}: '{var}' has no units attribute")
            values = ureg.Quantity(ds[var].values.astype("float64"), src_units).to(units).magnitude
        da = xr.DataArray(
            values,
            dims=("month", "lat", "lon"),
            coords={"month": months, "lat": ds["lat"].values, "lon": ds["lon"].values},
            attrs={"units": units},
        )
    return da.sortby("month")


def _check_seasonal_cycle(air_temp: xr.DataArray, source: str = "") -> None:
    """
    Check that a monthly temperature climatology has its months in the right place.

    The 30-70 N mean near-surface temperature of every model is warmest in July
    and coldest in January, so a field ordered from wrong time bounds shows up
    as a shifted extreme.

    Parameters
    ----------
    air_temp : xarray.DataArray
        Temperature on ``(month, lat, lon)``, ordered January to December.
    source : str, optional
        Name used in the error message.

    Raises
    ------
    ValueError
        If the 30-70 N mean is not warmest in July and coldest in January.
    """
    band = air_temp.where((air_temp["lat"] > 30) & (air_temp["lat"] < 70)).mean(("lat", "lon"))
    months = band["month"].values
    warmest, coldest = int(months[int(band.argmax())]), int(months[int(band.argmin())])
    if (warmest, coldest) != (7, 1):
        raise ValueError(
            f"{source}: 30-70N mean temperature is warmest in month {warmest} and coldest in month {coldest} "
            "(expected 7 and 1); its time bounds are probably shifted. Set [forcing.month_offset] for this GCM."
        )


def _orography(path: Path, like: xr.DataArray) -> xr.DataArray:
    """
    Read a GCM's surface altitude in m and check it is on the forcing grid.

    Parameters
    ----------
    path : Path
        CMIP6 ``orog`` file.
    like : xarray.DataArray
        A forcing field whose ``lat``/``lon`` the orography must match.

    Returns
    -------
    xarray.DataArray
        Surface altitude (m) on ``(lat, lon)``.

    Raises
    ------
    ValueError
        If the orography is on a different grid than the forcing.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        orog = ds["orog"]
        if orog.shape != (like.sizes["lat"], like.sizes["lon"]) or not (
            np.allclose(ds["lat"].values, like["lat"].values, atol=1e-4)
            and np.allclose(ds["lon"].values, like["lon"].values, atol=1e-4)
        ):
            raise ValueError(f"{path}: orography grid {orog.shape} does not match the forcing grid")
        values = ureg.Quantity(orog.values.astype("float64"), orog.attrs.get("units", "m")).to("m").magnitude
    return xr.DataArray(values, dims=("lat", "lon"), coords={"lat": like["lat"], "lon": like["lon"]})


def _grid_template(path: Path) -> xr.Dataset:
    """
    Return the horizontal coordinates (and their bounds) of a raw forcing file.

    Parameters
    ----------
    path : Path
        Raw forcing file.

    Returns
    -------
    xarray.Dataset
        ``lat``/``lon`` with attributes and, where present, ``lat_bnds``/``lon_bnds``.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        keep = [v for v in ("lat", "lon", "lat_bnds", "lon_bnds") if v in ds.variables]
        grid = ds[keep].load()
    return grid.drop_vars([v for v in grid.coords if v not in ("lat", "lon")])


def prepare_anomalies(
    output_path: Path | str,
    bucket: str,
    prefix: str,
    gcms: dict,
    version: str,
    data_path: Path | str | None = None,
    month_offset: dict[str, int] | None = None,
    n_workers: int = 4,
    force_overwrite: bool = False,
) -> list[Path]:
    """
    Process forcing data for all GCMs and forcings.

    The raw GCM forcing is read from ``data_path / prefix``. It is synced from
    ``s3://bucket/prefix`` only when a file the requested anomalies need is
    missing there (or ``force_overwrite`` is set), so a populated data directory
    needs no AWS access.

    Parameters
    ----------
    output_path : Path or str
        Output directory for the processed anomaly files.
    bucket : str
        AWS S3 bucket name containing the raw forcing data.
    prefix : str
        S3 key prefix for the raw forcing data; also its sub-directory under ``data_path``.
    gcms : dict[str, list[list[str]]]
        Mapping of GCM names to their forcing pairs ``[[future, present], ...]``
        (e.g. ``{"CESM2": [["futSST-pdSIC", "pdSST-pdSIC"]]}``).
    version : str
        Version string appended to the output filename.
    data_path : Path or str or None, optional
        Local directory the raw forcing is downloaded to (under ``prefix``).
        Defaults to ``output_path``.
    month_offset : dict[str, int] or None, optional
        Per-GCM months added to the month read from the raw files' time bounds,
        for models whose bounds are shifted (e.g. ``{"CESM2": -1}``).
    n_workers : int, optional
        Number of dask workers, by default 4.
    force_overwrite : bool, default ``False``
        If ``True``, re-sync the raw forcing from S3 and regenerate the anomaly
        files even if they exist.

    Returns
    -------
    list[Path]
        List of output file paths.
    """

    _ = n_workers

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    forcing_path = Path(data_path if data_path is not None else output_path) / Path(prefix)

    # Build list of (gcm, pd_forcing, ff_forcing) tasks from per-GCM forcing pairs [[future, present], ...]
    tasks = [(gcm, pair[1], pair[0]) for gcm, pairs in gcms.items() for pair in pairs]

    required = {
        f for gcm, pd_forcing, ff in tasks for f in _raw_forcing_files(forcing_path, gcm, pd_forcing, ff).values()
    }
    missing = sorted(f for f in required if not f.exists())
    missing_orog = sorted(gcm for gcm in gcms if _orog_file(forcing_path, gcm) is None)
    if missing or missing_orog or force_overwrite:
        logger.info(
            "Syncing raw KITP forcing s3://%s/%s -> %s (%d of %d files and %d orography files missing)",
            bucket,
            prefix,
            forcing_path,
            len(missing),
            len(required),
            len(missing_orog),
        )
        s3_to_local(bucket, prefix=prefix, dest=forcing_path)
        still_missing = sorted(str(f) for f in required if not f.exists())
        still_missing += [
            f"{forcing_path / gcm}/orog_fx_{gcm}_*.nc" for gcm in gcms if _orog_file(forcing_path, gcm) is None
        ]
        if still_missing:
            raise FileNotFoundError(f"Raw forcing not found under s3://{bucket}/{prefix}: " + ", ".join(still_missing))
    else:
        logger.info("Using raw KITP forcing in %s", forcing_path)

    target_grid_path = output_path / Path("ismip6_grid.txt")
    target_grid_path.write_text(ismip6_grid)

    start = time.perf_counter()

    def _process_anomaly(args):
        """
        Process a single GCM anomaly combination.

        Parameters
        ----------
        args : tuple
            A ``(gcm, pd_forcing, ff)`` triple.

        Returns
        -------
        Path
            Path to the output file.
        """
        gcm, pd_forcing, ff = args
        raw = _raw_forcing_files(forcing_path, gcm, pd_forcing, ff)
        ff_tas_file, ff_pr_file = raw["ff_tas"], raw["ff_pr"]
        pd_tas_file, pd_pr_file = raw["pd_tas"], raw["pd_pr"]
        output_file = output_path / Path(f"{gcm}_anomalies_{ff}_{pd_forcing}_{version}.nc")

        if (not check_xr_lazy(output_file, verbose=False)) or force_overwrite:
            # Every field is ordered January-December from its time bounds and
            # brought to K / kg m-2 s-1 before the future - present difference.
            offset = int((month_offset or {}).get(gcm, 0))
            ff_tas = _monthly_climatology(ff_tas_file, "tas", "K", offset)
            pd_tas = _monthly_climatology(pd_tas_file, "tas", "K", offset)
            _check_seasonal_cycle(ff_tas, str(ff_tas_file))
            _check_seasonal_cycle(pd_tas, str(pd_tas_file))
            fields = {
                "air_temp": ff_tas - pd_tas,
                "precipitation": _monthly_climatology(ff_pr_file, "pr", "kg m^-2 s^-1", offset).clip(min=0.0)
                - _monthly_climatology(pd_pr_file, "pr", "kg m^-2 s^-1", offset).clip(min=0.0),
            }
            orog_file = _orog_file(forcing_path, gcm)
            if orog_file is None:
                raise FileNotFoundError(f"No orography file for {gcm} under {forcing_path / gcm}")
            usurf = _orography(orog_file, fields["air_temp"])

            grid = _grid_template(ff_tas_file)
            anomaly = grid.copy()
            for name, da in fields.items():
                anomaly[name] = (("time", "lat", "lon"), da.values)
            anomaly["usurf"] = (("lat", "lon"), usurf.values)
            anomaly["time"] = ("time", np.arange(12, dtype="float64"), {"units": "days since 0001-01-01"})

            with tempfile.TemporaryDirectory() as tmpdir:
                gcm_grid_file = Path(tmpdir) / "anomaly_gcm_grid.nc"
                anomaly.to_netcdf(gcm_grid_file)
                cdo_local = Cdo(tempdir=tmpdir)
                ds = cdo_local.setmisstodis(
                    input=f"-remapycon,{str(target_grid_path.resolve())} {str(gcm_grid_file)}",
                    returnXDataset=True,
                    options="-f nc4 -z zip_2 -P 1",
                ).load()

            # Replace inf values introduced by CDO's setmisstodis interpolation
            for v in list(ds.data_vars) + list(ds.coords):
                if np.issubdtype(ds[v].dtype, np.floating):
                    ds[v] = ds[v].where(np.isfinite(ds[v]), 0.0)

            ds = ds.drop_vars(["time_bnds", "height"], errors="ignore")
            if "time" in ds["usurf"].dims:
                ds["usurf"] = ds["usurf"].isel(time=0, drop=True)
            ds["usurf"].attrs = {
                "standard_name": "surface_altitude",
                "long_name": f"{gcm} surface altitude (CMIP6 orog, {orog_file.name})",
                "units": "m",
            }
            ds["air_temp"].attrs = {
                "long_name": f"near-surface air temperature anomaly, {ff} - {pd_forcing}",
                "units": "kelvin",
            }
            ds["precipitation"] = ds["precipitation"] * 86400.0
            ds["precipitation"].attrs = {
                "long_name": f"precipitation anomaly, {ff} - {pd_forcing}",
                "units": "kg m^-2 day^-1",
            }

            month_lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            bounds_start = np.cumsum([0] + month_lengths[:-1]).astype("float64")
            bounds_end = np.cumsum(month_lengths).astype("float64")
            time_mid = (bounds_start + bounds_end) / 2.0

            time_bounds = np.column_stack([bounds_start, bounds_end])

            ds = ds.assign_coords(time=("time", time_mid))
            ds["time"].attrs = {
                "standard_name": "time",
                "units": "days since 0001-01-01",
                "calendar": "365_day",
                "bounds": "time_bounds",
            }
            ds["time"].encoding = {}
            ds["time_bounds"] = (("time", "nv"), time_bounds)

            for var in list(ds.data_vars) + list(ds.coords):
                ds[var].attrs.pop("missing_value", None)
                ds[var].attrs.pop("_FillValue", None)
                ds[var].encoding["missing_value"] = None
                ds[var].encoding["_FillValue"] = None

            ds.to_netcdf(output_file)

        return output_file

    result = []
    for task in tqdm(tasks, desc="Processing anomalies"):
        gcm, pd_forcing, ff = task
        try:
            result.append(_process_anomaly(task))
        except Exception as exc:
            print(f"Failed {gcm} {ff} vs {pd_forcing}: {exc}")

    elapsed = time.perf_counter() - start
    print(f"Total processing time: {elapsed:.2f} seconds")

    return result


def baseline_with_anomalies(
    baseline_file: str | Path,
    forcing_files: Sequence[str | Path],
    force_overwrite: bool = False,
) -> list[Path]:
    """
    Add baseline climatology to each anomaly forcing file.

    For precipitation and air_temp the baseline values are added to the
    anomaly. Output files are written next to the baseline file with
    a combined name.

    Parameters
    ----------
    baseline_file : str or Path
        Path to the baseline climatology NetCDF file
        (e.g. ``HIRHAM5-ERA5_YMM_1990_2019_v1.nc``).
    forcing_files : list of str or Path
        Anomaly forcing files
        (e.g. ``CESM1-WACCM-SC_anomalies_futSST-pdSIC_pdSST-pdSICSIT_v1.nc``).
    force_overwrite : bool, default False
        If True, regenerate output even if it already exists.

    Returns
    -------
    list of Path
        Paths to the output files.
    """
    baseline_file = Path(baseline_file)
    # Strip version suffix (e.g. _v1) from baseline stem
    baseline_stem = re.sub(r"_v\d+$", "", baseline_file.stem)  # e.g. HIRHAM5-ERA5_YMM_1990_2019
    output_dir = baseline_file.parent

    result = []
    for forcing_file in tqdm(forcing_files, desc="Adding anomalies to baseline"):
        forcing_file = Path(forcing_file)
        forcing_stem = forcing_file.stem  # e.g. CESM1-WACCM-SC_anomalies_futSST-pdSIC_pdSST-pdSICSIT_v1
        output_file = output_dir / f"{baseline_stem}_{forcing_stem}.nc"

        if (not check_xr_lazy(output_file, verbose=False)) or force_overwrite:
            baseline = xr.open_dataset(baseline_file)
            anomaly = xr.open_dataset(forcing_file)

            ds = baseline.copy(deep=True)
            ds["precipitation"] = baseline["precipitation"] + anomaly["precipitation"]
            ds["air_temp"] = baseline["air_temp"] + anomaly["air_temp"]
            if "usurf" in anomaly:
                ds["usurf"] = anomaly["usurf"]

            for var in list(ds.data_vars) + list(ds.coords):
                ds[var].attrs.pop("missing_value", None)
                ds[var].attrs.pop("_FillValue", None)
                ds[var].encoding["missing_value"] = None
                ds[var].encoding["_FillValue"] = None

            ds.to_netcdf(output_file)
            baseline.close()
            anomaly.close()

        result.append(output_file)

    return result


ICE_DENSITY = 910.0  # kg m^-3


def prepare_ocean_forcing(
    input_path: str | Path,
    output_path: str | Path,
    bmelt_0: float = 228.0,
    bmelt_1: float = 10.0,
    lat_0: float = 69.0,
    lat_1: float = 80.0,
    process_mask: bool = False,
    crs: str = "EPSG:3413",
) -> None:
    """
    Write latitude-dependent ocean forcing.

    Parameters
    ----------
    input_path : str or Path
        Path to the input NetCDF file.
    output_path : str or Path
        Path to the output NetCDF file.
    bmelt_0 : float
        Southern basal melt rate in m yr-1.
    bmelt_1 : float
        Northern basal melt rate in m yr-1.
    lat_0 : float
        Latitude for the southern melt rate.
    lat_1 : float
        Latitude for the northern melt rate.
    process_mask : bool
        If True, zero out melt on non-ocean cells.
    crs : str
        Coordinate reference system string.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)
    ds = xr.open_dataset(input_path)
    proj = Proj(crs)

    x = ds["x"].values
    y = ds["y"].values
    X, Y = np.meshgrid(x, y)
    _, Lat = proj(X, Y, inverse=True)

    # Convert melt rates: m yr-1 -> kg m-2 yr-1
    bmelt_0_kg = bmelt_0 * ICE_DENSITY
    bmelt_1_kg = bmelt_1 * ICE_DENSITY

    # Linear interpolation: bmelt = a * lat + b
    a = (bmelt_1_kg - bmelt_0_kg) / (lat_1 - lat_0)
    b_intercept = bmelt_0_kg - a * lat_0

    bmelt = a * Lat + b_intercept
    bmelt = np.clip(bmelt, min(bmelt_0_kg, bmelt_1_kg), max(bmelt_0_kg, bmelt_1_kg))

    if process_mask and "mask" in ds:
        land_mask = (ds["mask"].values != 0) & (ds["mask"].values != 3)
        if land_mask.ndim == 3:
            land_mask = land_mask[0]
        bmelt[land_mask] = 0.0

    ds.close()

    # Build output dataset
    time_mid = np.array([187.5])
    time_bnds = np.array([[0.0, 365.0]])

    time_coord = xr.Variable(
        "time",
        time_mid,
        attrs={
            "units": "days since 0001-01-01",
            "calendar": "365_day",
            "standard_name": "time",
            "axis": "T",
            "bounds": "time_bnds",
        },
    )

    out = xr.Dataset(
        {
            "shelfbmassflux": xr.Variable(
                ("time", "y", "x"),
                bmelt[np.newaxis, :, :],
                attrs={"units": "kg m-2 yr-1", "grid_mapping": "mapping"},
            ),
            "shelfbtemp": xr.Variable(
                ("time", "y", "x"),
                np.zeros((1, len(y), len(x))),
                attrs={"units": "deg_C", "grid_mapping": "mapping"},
            ),
            "time_bnds": xr.Variable(("time", "nb2"), time_bnds),
        },
        coords={
            "time": time_coord,
            "x": xr.Variable("x", x, attrs={"units": "m", "standard_name": "projection_x_coordinate", "axis": "X"}),
            "y": xr.Variable("y", y, attrs={"units": "m", "standard_name": "projection_y_coordinate", "axis": "Y"}),
        },
    )
    out.rio.write_crs(crs, inplace=True)

    for var in list(ds.data_vars) + list(ds.coords):
        ds[var].attrs.pop("missing_value", None)
        ds[var].attrs.pop("_FillValue", None)
        ds[var].encoding["missing_value"] = None
        ds[var].encoding["_FillValue"] = None

    encoding: dict[str, dict[str, Any]] = {var: {"_FillValue": None} for var in list(out.data_vars) + list(out.coords)}
    encoding["shelfbmassflux"].update({"zlib": True, "complevel": 2})
    encoding["shelfbtemp"].update({"zlib": True, "complevel": 2})
    out.to_netcdf(output_path, encoding=encoding, engine="h5netcdf")
