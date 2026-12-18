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

# pylint: disable=too-many-positional-arguments,unused-import
"""
Prepare ISMIP7 Greenland data sets.
"""

import logging
import os
import re
import shutil
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Sequence

import cf_xarray
import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # pylint: disable=unused-import
import toml
import xarray as xr
import xarray_regrid.methods.conservative  # pylint: disable=unused-import
from cdo import Cdo
from dask.distributed import Client, as_completed
from pyfiglet import Figlet
from tqdm.auto import tqdm

from pism_terra.domain import create_domain
from pism_terra.ismip7.greenland.forcing import (
    CALFIN_RESOLUTIONS,
    prepare_calfin_snapshot,
    prepare_observations,
)
from pism_terra.kitp.forcing import (
    baseline_with_anomalies,
    prepare_anomalies,
    prepare_carra2_climatology,
    prepare_hirham5_climatology,
    prepare_ocean_forcing,
)
from pism_terra.prepare_select import add_include_argument, select_datasets
from pism_terra.raster import create_ds
from pism_terra.vector import dissolve
from pism_terra.workflow import check_xr_fully, check_xr_lazy

xr.set_options(keep_attrs=True)

logger = logging.getLogger(__name__)

# Datasets the KITP Greenland prepare can process, in execution order.
KITP_DATASETS = ["grid", "observations", "ocean", "baseline", "anomalies", "calfin"]


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """
    Prepare KITP Greenland input data sets.

    This function is the programmatic entry point. It parses command-line style
    arguments, creates the target grid, downloads and processes observation data,
    and prepares climate/ocean forcing files for PISM simulations.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments **excluding** the program name (i.e., like
        ``sys.argv[1:]``). If ``None`` (default), arguments are taken from the
        current process' ``sys.argv[1:]``. Passing ``argv=[]`` is recommended
        when calling from a Jupyter notebook to avoid ipykernel arguments.

    Returns
    -------
    dict[str, Any]
        Results dictionary containing:

        - ``"config"`` : dict — parsed TOML configuration.
        - ``"grid_file"`` : Path — generated grid NetCDF.
        - ``"boot_file"`` : Path — observation-derived boot NetCDF.
        - ``"heatflux_file"`` : Path — geothermal heat-flux NetCDF.
        - ``"baseline_file"`` : Path — baseline climatology NetCDF.
        - ``"retreat_files"`` : dict — CALFIN front-retreat NetCDF per resolution (m).
    """

    parser = ArgumentParser()
    parser.add_argument("--data-path", default="data")
    parser.add_argument(
        "--force-overwrite",
        help="Force downloading all files.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--ntasks",
        help="Parallel tasks.",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--calfin-resolutions",
        metavar="RES[,RES...]",
        default=",".join(str(r) for r in CALFIN_RESOLUTIONS),
        help="Grid resolutions (m) the CalFin retreat mask is built at in the 'calfin' step. "
        "The setup's own resolution is always included.",
    )
    parser.add_argument(
        "--calfin-date",
        metavar="YYYY-MM",
        default="2007-07",
        help="Month of the CalFin front the 'calfin' masks hold for the whole run.",
    )
    add_include_argument(parser, KITP_DATASETS)
    parser.add_argument("CONFIG_FILE", nargs=1)
    parser.add_argument("OUTPUT_PATH", nargs=1)
    args = parser.parse_args(list(argv) if argv is not None else None)

    config_file = args.CONFIG_FILE[0]
    force_overwrite = args.force_overwrite
    ntasks = args.ntasks
    data_path = Path(args.data_path)
    selected = select_datasets(args.include, KITP_DATASETS)

    output_path = Path(args.OUTPUT_PATH[0])
    output_path.mkdir(parents=True, exist_ok=True)

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.WARNING, format=log_format)
    for handler in logging.root.handlers:
        handler.setLevel(logging.WARNING)
    file_handler = logging.FileHandler(output_path / "prepare.log")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format))
    logging.getLogger("pism_terra").setLevel(logging.INFO)
    logging.getLogger("pism_terra").addHandler(file_handler)

    f = Figlet(font="standard")
    banner = f.renderText("pism-terra")
    logger.info("=" * 120)
    logger.info("\n%s", banner)
    logger.info("=" * 120)
    logger.info("Preparing ISMIP7 Greenland data")
    logger.info("-" * 120)

    config = toml.loads(Path(config_file).read_text("utf-8"))
    version = config["version"]

    stage_path = output_path / Path(f"stage_{config["version"]}")
    stage_path.mkdir(exist_ok=True)

    crs = config["domain"]["crs"]
    x_bnds = config["domain"]["x_bounds"]
    y_bnds = config["domain"]["y_bounds"]
    resolution_str = config["domain"]["resolution"]
    match = re.match(r"^([\d.]+)(.+)$", resolution_str)
    if match is None:
        raise ValueError(f"Cannot parse resolution string: {resolution_str!r}")
    resolution, _ = int(match.group(1)), match.group(2)

    # --- Grid (a dependency of the observations target grid) ---
    grid_file = data_path / Path("ismip7_greenland_grid.nc")
    grid_ds = None
    if {"grid", "observations"} & set(selected):
        logger.info("-" * 120)
        logger.info("Grid File")
        logger.info("-" * 120)
        grid_ds = create_domain(x_bnds, y_bnds, resolution, crs=crs)
        if "grid" in selected:
            grid_ds.to_netcdf(grid_file)
            check_xr_fully(grid_file)

    # --- Observations (boot, heatflux) ---
    obs_files: dict[str, Any] = {}
    if "observations" in selected:
        url = "https://g-ab4495.8c185.08cc.data.globus.org/ISMIP6/ISMIP7_Prep/Observations/Greenland/GreenlandObsISMIP7-v1.3.nc"
        logger.info("-" * 120)
        logger.info("Boot File")
        logger.info("-" * 120)
        obs_path = data_path / Path("obs")
        obs_files = prepare_observations(
            url,
            obs_path,
            stage_path,
            config,
            target_grid=grid_ds,
            force_overwrite=force_overwrite,
        )
        for v in obs_files.values():
            check_xr_lazy(v)

    # --- Ocean forcing (needs the boot file from observations) ---
    ocean_forcing_file = None
    if "ocean" in selected:
        if "boot_file" not in obs_files:
            raise SystemExit("--include ocean requires 'observations' (it reads the boot file).")
        logger.info("-" * 120)
        logger.info("Ocean Forcing")
        logger.info("-" * 120)

        bmelt_0: float = 228.0
        bmelt_1: float = 10.0
        lat_0: float = 69.0
        lat_1: float = 80.0

        ocean_forcing_file = stage_path / Path(f"ocean_forcing_{bmelt_0}_{bmelt_1}_{lat_0}_{lat_1}.nc")
        prepare_ocean_forcing(
            input_path=obs_files["boot_file"],
            output_path=ocean_forcing_file,
            bmelt_0=bmelt_0,
            bmelt_1=bmelt_1,
            lat_0=lat_0,
            lat_1=lat_1,
        )

    # --- Baseline climatology ---
    baseline_file = None
    if "baseline" in selected:
        logger.info("-" * 120)
        logger.info("Baseline Climatology")
        logger.info("-" * 120)
        baseline = config["baseline"]
        if baseline == "hirham5":
            start_year = config["climatology"][baseline]["start_year"]
            end_year = config["climatology"][baseline]["end_year"]
            baseline_file = stage_path / Path(f"HIRHAM5-ERA5_YMM_{start_year}_{end_year}_{version}.nc")
            prepare_hirham5_climatology(
                baseline_file,
                data_path,
                start_year=start_year,
                end_year=end_year,
                n_workers=ntasks,
                force_overwrite=force_overwrite,
            )
        elif baseline == "carra2":
            year = config["climatology"][baseline]["year"]
            baseline_file = prepare_carra2_climatology(
                data_path,
                year=year,
                version=version,
                n_workers=ntasks,
                force_overwrite=force_overwrite,
            )
        else:
            raise ValueError(f"Unknown baseline {baseline!r}. Supported: 'hirham5', 'carra2'.")

    # --- Anomaly forcing (combined with the baseline when both are present) ---
    forcing_files: list = []
    combined_files: list = []
    if "anomalies" in selected:
        logger.info("-" * 120)
        logger.info("Anomaly Forcing")
        logger.info("-" * 120)

        bucket = config["forcing"]["bucket"]
        prefix = config["forcing"]["prefix"]
        gcms = config["gcms"]

        forcing_files = list(
            prepare_anomalies(
                stage_path,
                bucket=bucket,
                prefix=prefix,
                gcms=gcms,
                version=version,
                data_path=data_path,
                month_offset=config["forcing"].get("month_offset", {}),
                n_workers=ntasks,
                force_overwrite=force_overwrite,
            )
        )
        if baseline_file is not None:
            combined_files = list(baseline_with_anomalies(baseline_file, forcing_files))
        else:
            logger.warning("Anomalies produced without a baseline; skipping baseline_with_anomalies merge.")

    # --- CalFin front, fixed at one summer month ---
    # KITP runs on an idealized 365_day axis from year 1, so the mask is a
    # single record whose bounds cover the whole run rather than the dated
    # monthly series the ISMIP7 runs read.
    retreat_files: dict[int, Path] = {}
    if "calfin" in selected:
        logger.info("-" * 120)
        logger.info("Calfin Glacier Fronts Files")
        logger.info("-" * 120)
        calfin_resolutions = sorted({int(r) for r in args.calfin_resolutions.split(",") if r.strip()} | {resolution})
        retreat_files = prepare_calfin_snapshot(
            stage_path,
            calfin_resolutions,
            x_bnds=x_bnds,
            y_bnds=y_bnds,
            date=args.calfin_date,
            start="0001-01-01",
            end="1001-01-01",
            calendar="365_day",
            calfin_path=output_path / Path("calfin"),
            force_overwrite=force_overwrite,
        )
        for v in retreat_files.values():
            check_xr_lazy(v)

    # Ship only the outputs produced by the selected datasets.
    input_files: list = []
    if "grid" in selected:
        input_files.append(grid_file)
    input_files += list(obs_files.values())
    if baseline_file is not None:
        input_files.append(baseline_file)
    if ocean_forcing_file is not None:
        input_files.append(ocean_forcing_file)
    input_files += combined_files
    input_files += list(retreat_files.values())

    s3_output_path = output_path / Path(config["prefix"]) / Path(config["version"])
    s3_output_path.mkdir(parents=True, exist_ok=True)
    logger.info("-" * 120)
    logger.info("Copying input files to %s", s3_output_path)
    logger.info("-" * 120)
    for f in input_files:
        dest = s3_output_path / Path(f).name
        shutil.copy2(f, dest)
        logger.info("  %s", dest)

    return {
        "config": config,
        "grid_file": grid_file,
        "boot_file": obs_files.get("boot_file"),
        "heatflux_file": obs_files.get("heatflux_file"),
        "baseline_file": baseline_file,
        "retreat_files": retreat_files,
    }


def cli(argv: Sequence[str] | None = None) -> int:
    """
    Console entry point.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments (without the program name). If None, uses sys.argv.

    Returns
    -------
    int
        Exit code (0 for success).
    """
    _ = main(argv=argv)
    return 0


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    raise SystemExit(cli())
