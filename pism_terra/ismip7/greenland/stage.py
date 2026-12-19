# Copyright (C) 2025-26 Andy Aschwanden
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

# pylint: disable=unused-import,unused-variable,broad-exception-caught,too-many-positional-arguments

"""
Staging.
"""

import re
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import xarray as xr
from pyfiglet import Figlet
from tqdm.auto import tqdm

from pism_terra.aws import download_from_s3, list_s3_keys, local_to_s3, s3_key_exists
from pism_terra.config import load_config, version_tag
from pism_terra.ismip7.greenland.observations import place_files, prepare_observations
from pism_terra.structure import ensure_local_structure
from pism_terra.workflow import check_xr_fully, check_xr_lazy

xr.set_options(keep_attrs=True)


_RESOLUTION_TOKEN = re.compile(r"g(\d+)m")


def resolution_in_meters(resolution: int | float | str) -> int:
    """
    Turn a grid resolution into whole meters.

    Parameters
    ----------
    resolution : int, float or str
        ``1800``, ``"1800m"``, ``"1800 m"`` or ``"1.8km"``.

    Returns
    -------
    int
        The resolution in meters.

    Raises
    ------
    ValueError
        If a string is not ``<number><m|km>``.
    """
    if isinstance(resolution, (int, float)):
        return int(round(resolution))
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|km)\s*", str(resolution))
    if m is None:
        raise ValueError(f"resolution must look like '900m' or '0.9km', got {resolution!r}")
    return int(round(float(m.group(1)) * (1000 if m.group(2) == "km" else 1)))


def retreat_file_for_resolution(name: str, resolution: int | float | str | None) -> str:
    """
    Name of the front-retreat mask built for one grid resolution.

    ``prepare`` publishes the CalFin mask once per resolution, named by a
    ``g<res>m`` token (``pism_g450m_frontretreat_...``). PISM zeroes the ice of
    any margin cell whose mask value is below 1, and interpolating a 0/1 mask
    onto a grid it was not built for puts a fraction on every margin cell, so a
    run must read the mask of its own grid.

    Parameters
    ----------
    name : str
        The configured filename (``campaign.retreat_file``).
    resolution : int, float, str or None
        The run's grid resolution; ``None`` leaves the name alone.

    Returns
    -------
    str
        ``name`` with its ``g<res>m`` token swapped for the resolution, or
        ``name`` itself when it carries no such token.
    """
    if resolution is None or not _RESOLUTION_TOKEN.search(name):
        return name
    return _RESOLUTION_TOKEN.sub(f"g{resolution_in_meters(resolution)}m", name, count=1)


def retreat_disabled(name: str | None) -> bool:
    """
    Tell whether ``campaign.retreat_file`` turns the prescribed retreat off.

    Parameters
    ----------
    name : str or None
        ``campaign.retreat_file`` as written in the config.

    Returns
    -------
    bool
        True for a missing value, an empty string or ``"none"`` (any case):
        no mask is staged and PISM's front is not prescribed.
    """
    return name is None or str(name).strip().lower() in {"", "none"}


# Subdirectory of the inputs (locally and in the bucket) that holds the grid
# files: the ice-sheet-wide grid and the regional ones.
GRIDS_DIR = "grids"


def select_grid_file(configured: str, input_path: Path, bucket: str, prefix: str) -> str:
    """
    Locate the grid file among the inputs.

    Grid files live in the ``grids`` subdirectory of the inputs, and the
    campaign names only the file. Inputs uploaded before that layout keep the
    grid file beside the other inputs, which is still found.

    Parameters
    ----------
    configured : str
        ``campaign.grid_file`` as written in the config. A name that already
        carries a directory is used as is.
    input_path : pathlib.Path
        Local staging directory (a file already there needs no bucket lookup).
    bucket : str
        Bucket the inputs are staged from.
    prefix : str
        Key prefix (with version) the inputs live under.

    Returns
    -------
    str
        The file to stage, relative to ``prefix``.
    """
    if Path(configured).parent != Path("."):
        return configured
    wanted = f"{GRIDS_DIR}/{configured}"

    def present(name: str) -> bool:
        """
        Whether a file is staged already or in the bucket.

        Parameters
        ----------
        name : str
            File, relative to ``prefix``.

        Returns
        -------
        bool
            ``False`` also when the bucket cannot be asked.
        """
        if (input_path / Path(name)).exists():
            return True
        try:
            return s3_key_exists(bucket, f"{prefix}/{name}")
        except Exception:  # pylint: disable=broad-exception-caught
            return False

    if not present(wanted) and present(configured):
        print(
            f"Grid file: {wanted} is neither in {input_path} nor in s3://{bucket}/{prefix}/; "
            f"using {configured} beside the other inputs (the layout before '{GRIDS_DIR}/')."
        )
        return configured
    return wanted


def select_retreat_file(
    configured: str, resolution: int | float | str | None, input_path: Path, bucket: str, prefix: str
) -> str:
    """
    Pick the retreat mask of the run's grid, or warn and keep the configured one.

    Parameters
    ----------
    configured : str
        ``campaign.retreat_file`` as written in the config.
    resolution : int, float, str or None
        The run's grid resolution; ``None`` keeps the configured file.
    input_path : pathlib.Path
        Local staging directory (a file already there needs no bucket lookup).
    bucket : str
        Bucket the inputs are staged from.
    prefix : str
        Key prefix (with version) the inputs live under.

    Returns
    -------
    str
        The filename to stage, relative to ``prefix``.
    """
    if resolution is None:
        return configured
    wanted = retreat_file_for_resolution(configured, resolution)
    if wanted == configured:
        return configured
    meters = resolution_in_meters(resolution)
    if (input_path / Path(wanted)).exists() or s3_key_exists(bucket, f"{prefix}/{wanted}"):
        print(f"Front retreat mask: {wanted} (built for the {meters} m grid)")
        return wanted
    print("!" * 120)
    print(
        f"WARNING: no front-retreat mask for the {meters} m grid: {wanted} is neither in {input_path} "
        f"nor in s3://{bucket}/{prefix}/. Falling back to {configured}."
    )
    print(
        f"         PISM will interpolate that mask onto the {meters} m grid, which leaves a value below 1 on "
        "every margin cell, and its prescribed retreat then removes the ice of those cells at every step: "
        "expect holes along the margin and 'ice thickness would exceed Lz' aborts."
    )
    print(
        "         Build the masks with 'pism-ismip7-greenland-prepare --include calfin' (all resolutions of "
        "CALFIN_RESOLUTIONS by default) and upload them to the bucket."
    )
    print("!" * 120)
    return configured


def forcing_filename(forcing: str, pathway: str, gcm: str, version: str, start_year: int, end_year: int) -> str:
    """
    Build the conventional name of one ISMIP7 Greenland forcing file.

    Parameters
    ----------
    forcing : str
        ``"climate"``, ``"climate_gradient"``, or ``"ocean"``.
    pathway : str
        ``"historical"`` or the projection pathway (e.g. ``"ssp370"``).
    gcm : str
        GCM name (e.g. ``"MRI-ESM2-0"``).
    version : str
        Version tag embedded in the filename (e.g. ``"v2"``).
    start_year, end_year : int
        Inclusive year range embedded in the filename.

    Returns
    -------
    str
        E.g. ``"ismip7_greenland_ocean_historical_MRI-ESM2-0_v1_1900_2014.nc"``.
    """
    return f"ismip7_greenland_{forcing}_{pathway}_{gcm}_{version}_{start_year}_{end_year}.nc"


def explicit_forcing_version(config: dict, gcm: str, forcing: str) -> str | None:
    """
    Return the forcing version the campaign config pins for one GCM, if any.

    Precedence: ``campaign.forcing_versions[gcm][product]`` (with the
    climate-gradient file sharing the ``climate`` entry), then the
    campaign-wide ``climate_version`` / ``ocean_version`` (which the Core
    Experiment counter fills for its single ESM). ``None`` means nothing is
    pinned and the caller has to discover the file.

    Parameters
    ----------
    config : dict
        Campaign section as exported by ``CampaignConfig.as_params()``.
    gcm : str
        GCM name (e.g. ``"CESM2-WACCM"``).
    forcing : str
        ``"climate"``, ``"climate_gradient"``, or ``"ocean"``.

    Returns
    -------
    str or None
        The ``"v<n>"`` tag, or ``None`` when the config pins nothing.
    """
    product = "climate" if forcing == "climate_gradient" else forcing
    per_gcm = (config.get("forcing_versions") or {}).get(gcm) or {}
    value = per_gcm.get(product)
    if value is None:
        value = config.get(f"{product}_version")
    return version_tag(value) if value is not None else None


def resolve_forcing_name(
    candidates: set[str],
    forcing: str,
    pathway: str,
    gcm: str,
    start_year: int,
    end_year: int,
    fallback_version: str,
    version: str | None = None,
) -> str:
    """
    Pick the actual filename of one (forcing, pathway, gcm, epoch) product.

    Forcing filenames carry the *forcing product's* per-GCM version (set in
    the prepare setup TOML, e.g. ``_v2_`` for MRI-ESM2-0 while CESM2-WACCM
    ships ``_v3_``), which is independent of the campaign ``version`` that
    selects the S3 subdirectory. When the campaign pins that version
    (``version``), the conventional name is used verbatim: superseded
    products keep their old tags on S3 and in shared input directories, so
    "the newest file present" is not reliably the current one. Without a
    pinned version the name is discovered from what actually exists, and
    when several versions of one file are present the newest wins.

    Parameters
    ----------
    candidates : set of str
        Available filenames (locally staged files plus the bucket listing).
    forcing : str
        ``"climate"``, ``"climate_gradient"``, or ``"ocean"``.
    pathway : str
        ``"historical"`` or the projection pathway (e.g. ``"ssp370"``).
    gcm : str
        GCM name (e.g. ``"MRI-ESM2-0"``).
    start_year, end_year : int
        Inclusive year range embedded in the filename.
    fallback_version : str
        Version tag (e.g. ``"v2"``) used to build the conventional name when
        nothing is pinned and no candidate matches — typically the campaign
        ``version``; the later download then fails with that name in the
        message.
    version : str or None, optional
        Pinned version tag (see :func:`explicit_forcing_version`). When
        given, ``candidates`` are not consulted.

    Returns
    -------
    str
        The resolved (or fallback) filename.
    """
    if version is not None:
        return forcing_filename(forcing, pathway, gcm, version, start_year, end_year)
    pattern = re.compile(
        rf"^ismip7_greenland_{re.escape(forcing)}_{re.escape(pathway)}_{re.escape(gcm)}"
        rf"_v(\d+)_{start_year}_{end_year}\.nc$"
    )
    best, best_version = None, -1
    for name in candidates:
        match = pattern.match(name)
        if match and int(match.group(1)) > best_version:
            best, best_version = name, int(match.group(1))
    if best is None:
        return forcing_filename(forcing, pathway, gcm, fallback_version, start_year, end_year)
    return best


def place_dh_observations(config: dict, input_dir: Path | str, path: Path | str) -> list[Path]:
    """
    Copy the staged observed thickness change beside the run's output.

    ``campaign.dh_files`` are staged with the inputs, which may be a shared
    directory; the analysis reads observations from
    ``<path>/output/observations``, next to the mass-balance products, so
    the files are copied there too.

    Parameters
    ----------
    config : dict
        Campaign config; ``dh_files`` names the files, relative to ``input_dir``.
    input_dir : Path or str
        Where the inputs were staged.
    path : Path or str
        Run directory.

    Returns
    -------
    list of pathlib.Path
        The copies; empty when the config names no dh files.
    """
    names = config.get("dh_files") or []
    if not names:
        return []
    return place_files(path, [Path(input_dir) / name for name in names])


def place_outline(config: dict, input_dir: Path | str, path: Path | str) -> list[Path]:
    """
    Copy the staged basin outline beside the run's output.

    ``campaign.outline_file`` is staged with the inputs, which may be a
    shared directory, and the per-region post-processing reads it from
    there. Analysis afterwards reduces the *output* over the same outlines,
    so a copy goes next to the observations it is compared against — the
    submission tree is then self-describing wherever it is synced to.

    Parameters
    ----------
    config : dict
        Campaign config; ``outline_file`` names the file, relative to ``input_dir``.
    input_dir : Path or str
        Where the inputs were staged.
    path : Path or str
        Run directory.

    Returns
    -------
    list of pathlib.Path
        The copy, or empty when the config names no outline.
    """
    name = config.get("outline_file")
    if not name:
        return []
    return place_files(path, [Path(input_dir) / name])


def stage(
    config: dict,
    paths: dict[str, Path],
    force_overwrite: bool = False,
    include_projection: bool = True,
    resolution: int | float | str | None = None,
    extra_files: Sequence[str] = (),
) -> pd.DataFrame:
    """
    Stage ISMIP7 Greenland inputs and return a file index.

    Syncs pre-built input data from S3, validates each file, and returns
    a single-row DataFrame with absolute paths to all staged artifacts
    (boot, grid, heatflux, regrid, retreat, climate, and ocean files).

    Parameters
    ----------
    config : dict
        Configuration mapping. Must contain at least:

        - ``"grid_file"`` : str
            Path to the grid NetCDF file relative to the input directory.
        - ``"boot_file"`` : str
            Path to the boot NetCDF file relative to the input directory.
        - ``"heatflux_file"`` : str
            Path to the heatflux NetCDF file relative to the input directory.
        - ``"regrid_file"`` : str
            Path to the regrid NetCDF file relative to the input directory.
        - ``"gcms"`` : str or list[str]
            GCM model name(s).
        - ``"version"`` : str
            Dataset version, naming the S3 directory (``<prefix>/<version>/``).
        - ``"forcing_versions"`` : dict, optional
            Per-GCM version tags inside the forcing filenames,
            ``{gcm: {"climate": "v3", "ocean": "v2"}}`` (the climate-gradient
            file shares the ``climate`` tag). Pinned tags are used verbatim.
        - ``"climate_version"`` / ``"ocean_version"`` : str, optional
            Campaign-wide fallback for the same tags (filled from the Core
            Experiment counter). GCMs with neither pinned are discovered from
            the files present, newest version first, and finally assumed to
            carry ``version``.
        - ``"historical_start_year"`` : int
            First year of the historical forcing file.
        - ``"historical_end_year"`` : int
            Last (inclusive) year of the historical forcing file.

        The following are required only when ``include_projection`` is ``True``
        (forward runs); an inverse/calibration config may omit them:

        - ``"pathway"`` : str
            ISMIP7 pathway identifier.
        - ``"projection_start_year"`` : int
            First year of the projection forcing file.
        - ``"projection_end_year"`` : int
            Last (inclusive) year of the projection forcing file
            (differs per pathway — 2100 for ssp370, 2300 for ssp126/585).
    paths : dict[str, pathlib.Path]
        Dictionary of local directory structure expected containing an output path
        item (see :func:`ensure_local_structure`).
    force_overwrite : bool, default ``False``
        If ``True``, downstream helpers may regenerate intermediate/final artifacts
        even if cache files exist.
    include_projection : bool, default ``True``
        If ``True``, stage both the historical and the projection (pathway) forcing
        epochs. If ``False``, stage only the historical epoch and omit the ``*_proj_*``
        columns from the returned index. Historical(-only) runs pass ``False`` because
        they never run a projection continuation, so the (large) projection files
        never need to be downloaded.
    resolution : int, float, str or None, default ``None``
        The run's grid resolution (``"1800m"``). Selects the front-retreat mask
        built for that grid (see :func:`select_retreat_file`); with ``None`` the
        configured ``retreat_file`` is staged as is.
    extra_files : sequence of str, default ``()``
        Further files to stage beside the configured ones, named like
        ``boot_file``: those an ensemble chooses between
        (:meth:`pism_terra.config.UQConfig.linked_files`).

    Returns
    -------
    pandas.DataFrame
        DataFrame with one row per GCM and absolute-path columns including
        ``boot_file``, ``grid_file``, ``heatflux_file``, ``regrid_file``,
        ``outline_file``, ``climate_file``, ``ocean_file``,
        ``surface_input_file``, ``frontal_melt_file``, and ``sample``.

    Raises
    ------
    FileNotFoundError
        If one of ``extra_files`` could not be staged.
    """

    f = Figlet(font="standard")
    banner = f.renderText("pism-terra")
    print("=" * 120)
    print(banner)
    print("=" * 120)
    print("Stage ISMIP7 Greenland")
    print("-" * 120)
    print("")

    path = paths["work"]
    input_path = paths["input"]
    if force_overwrite:
        input_path.unlink(missing_ok=True)
    input_path.mkdir(parents=True, exist_ok=True)

    bucket = config["bucket"]
    # ``prefix`` is a plain string in CampaignConfig; build the S3-side
    # prefix with f-string concatenation rather than Path division (Path /
    # str would TypeError on the leading str, and S3 keys aren't filesystem
    # paths anyway). Include ``version`` so the URL resolves to the layout
    # ``prepare`` writes, e.g. ``s3://…/ismip7/greenland/input/v2/…``.
    prefix = f"{config['prefix']}/{config['version']}"

    gcms = config["gcms"]
    gcms = [gcms] if isinstance(gcms, str) else gcms
    version = config["version"]
    # Version tags inside the forcing *filenames* are per-GCM and
    # per-forcing (``campaign.forcing_versions``, or the counter-filled
    # ``climate_version`` / ``ocean_version``); ``version`` only names the S3
    # directory. A pinned tag is used verbatim; a GCM with nothing pinned is
    # discovered from the files present and, failing that, assumed to carry
    # the directory version.
    pinned_versions: dict[tuple[str, str], str | None] = {
        (gcm, forcing): explicit_forcing_version(config, gcm, forcing)
        for gcm in gcms
        for forcing in ("climate", "climate_gradient", "ocean")
    }
    for gcm in gcms:
        tags = {f: pinned_versions[(gcm, f)] for f in ("climate", "ocean")}
        if all(tags.values()):
            print(f"{gcm}: forcing versions pinned by the config: climate {tags['climate']}, ocean {tags['ocean']}")
        else:
            missing = [f for f, tag in tags.items() if tag is None]
            print(
                f"{gcm}: no forcing version pinned for {', '.join(missing)}; picking the newest file present. "
                f"Set [campaign.forcing_versions] {gcm} = {{climate = <n>, ocean = <n>}} to make this explicit."
            )
    # Historical and projection year ranges. End years are inclusive per
    # the campaign-config convention (see CampaignConfig). Projection years are
    # only needed when the projection epoch is staged (forward runs).
    hist_start = int(config["historical_start_year"])
    hist_end = int(config["historical_end_year"])

    grid_name = select_grid_file(config["grid_file"], input_path, bucket, prefix)
    grid_file = input_path / Path(grid_name)
    boot_file = input_path / Path(config["boot_file"])
    heatflux_file = input_path / Path(config["heatflux_file"])
    regrid_file = input_path / Path(config["regrid_file"])
    # ``retreat_file = "none"`` (or no key) runs without a prescribed front:
    # nothing is staged and the run leaves the retreat options out.
    retreat_name: str | None = None
    retreat_file: Path | None = None
    if retreat_disabled(config.get("retreat_file")):
        print("Front retreat mask: none (campaign.retreat_file), the front is not prescribed")
    else:
        retreat_name = select_retreat_file(config["retreat_file"], resolution, input_path, bucket, prefix)
        retreat_file = input_path / Path(retreat_name)
    outline_file = input_path / Path(config["outline_file"])
    obs_file = input_path / Path(config["obs_file"])

    # Enumerate every S3 key we actually need so we don't bulk-sync the
    # whole prefix (which carries per-GCM forcings for GCMs we aren't
    # running, plus assorted bookkeeping files). ``required_files`` pairs
    # the rel-key under ``prefix`` with its target local path.
    required_files: list[tuple[str, Path]] = [
        (grid_name, grid_file),
        (config["boot_file"], boot_file),
        (config["heatflux_file"], heatflux_file),
        (config["regrid_file"], regrid_file),
        (config["outline_file"], outline_file),
        (config["obs_file"], obs_file),
    ]
    if retreat_name is not None and retreat_file is not None:
        required_files.append((retreat_name, retreat_file))
    # Observed thickness change, for comparing the run against afterwards.
    # Optional: PISM never reads these, so a config without them stages
    # exactly as before.
    for name in config.get("dh_files") or []:
        required_files.append((name, input_path / Path(name)))
    # One of these is usually the configured file too; fetching it twice at
    # once would have two downloads write the same path.
    configured = {rel for rel, _ in required_files}
    extra_paths = {name: input_path / Path(name) for name in extra_files if name not in configured}
    required_files.extend(extra_paths.items())
    # ``prepare`` publishes one file per (epoch, gcm, forcing) — the
    # historical span and each projection pathway live side-by-side.
    # ``climate_gradient`` is the annual elevation-gradient companion of
    # ``climate`` (see ``prepare_ismip7_forcing``); validation downstream
    # expects all three per epoch.
    #
    # Per-epoch spec: (pathway_name, start_year, end_year, column_suffix)
    epoch_specs = [
        ("historical", hist_start, hist_end, "hist"),
    ]
    if include_projection:
        # ``pathway`` and the projection year range are only needed for the
        # projection epoch, so an inverse/calibration config need not set them.
        pathway = config["pathway"]
        proj_start = int(config["projection_start_year"])
        proj_end = int(config["projection_end_year"])
        epoch_specs.append((pathway, proj_start, proj_end, "proj"))
    # Forcing filenames carry a per-GCM version independent of the campaign
    # ``version`` (which only names the S3 subdirectory). Pinned versions are
    # used as-is; anything unpinned is resolved against what exists — locally
    # staged files first, then the bucket (see :func:`resolve_forcing_name`).
    # The listing is only needed for the unpinned case.
    candidates: set[str] = set()
    if not all(pinned_versions.values()):
        candidates = {p.name for p in input_path.glob("ismip7_greenland_*.nc")}
        try:
            candidates |= {key.rsplit("/", 1)[-1] for key in list_s3_keys(bucket, prefix)}
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f"Could not list s3://{bucket}/{prefix} ({exc}); assuming {version} forcing filenames")

    forcing_names: dict[tuple[str, str, str], str] = {}
    for gcm in gcms:
        for epoch_pathway, ep_start, ep_end, _ in epoch_specs:
            for forcing in ("climate", "climate_gradient", "ocean"):
                rel = resolve_forcing_name(
                    candidates,
                    forcing,
                    epoch_pathway,
                    gcm,
                    ep_start,
                    ep_end,
                    version,
                    version=pinned_versions[(gcm, forcing)],
                )
                forcing_names[(gcm, epoch_pathway, forcing)] = rel
                required_files.append((rel, input_path / rel))

    # Skip files that already exist locally unless force_overwrite is set.
    # We intentionally do not re-validate cached files here; the explicit
    # validation passes below do that and surface failures.
    to_download = [
        (rel_key, local_path) for rel_key, local_path in required_files if force_overwrite or not local_path.exists()
    ]

    if to_download:
        # boto3 clients are safe for concurrent ``download_from_s3``; the
        # outer 4-way fan-out keeps the connection pool busy without
        # interleaving the per-file tqdm bars too aggressively.
        # Use a distinct name from the ``ProcessPoolExecutor`` blocks below
        # so mypy doesn't narrow the variable's type across reuse.
        with ThreadPoolExecutor(max_workers=4) as dl_executor:
            futures = {
                dl_executor.submit(
                    download_from_s3,
                    f"s3://{bucket}/{prefix}/{rel_key}",
                    local_path,
                ): rel_key
                for rel_key, local_path in to_download
            }
            for dl_future in as_completed(futures):
                try:
                    dl_future.result()
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    print(f"Failed to download s3://{bucket}/{prefix}/{futures[dl_future]}: {exc}")

    # Members drawn from a choice whose files are missing would only fail once
    # they run, so stop here.
    missing = [name for name, p in extra_paths.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"could not stage {missing} from s3://{bucket}/{prefix}/")

    # Grid file gets the heavier full-load check; leave it sequential.
    check_xr_fully(grid_file)

    # Validate the lazy-check inputs concurrently; only invalid files print.
    input_lazy_files = [f for f in (boot_file, heatflux_file, regrid_file, retreat_file) if f is not None]
    input_lazy_files += extra_paths.values()
    # Processes (not threads): HDF5 isn't reliably thread-safe across all
    # builds (Chinook segfaults), so each worker gets its own interpreter
    # and HDF5 state.
    with ProcessPoolExecutor(max_workers=8) as executor:
        future_to_path = {executor.submit(check_xr_lazy, p, verbose=False): p for p in input_lazy_files}
        for future in tqdm(
            as_completed(future_to_path),
            total=len(future_to_path),
            desc="Checking input files",
            unit="file",
        ):
            p = future_to_path[future]
            if not future.result():
                print(f"{p.resolve()} is not valid ✗")

    # Build file index (one row per climate file)
    files_dict = {
        "boot_file": boot_file.resolve(),
        "grid_file": grid_file.resolve(),
        "heatflux_file": heatflux_file.resolve(),
        "regrid_file": regrid_file.resolve(),
        # "none" leaves the prescribed retreat out of the run (run.py).
        "retreat_file": retreat_file.resolve() if retreat_file is not None else "none",
        "outline_file": outline_file.resolve(),
        "obs_file": obs_file.resolve(),
    }

    # Per-GCM per-epoch forcing paths. Every forward run needs both a
    # historical file and a projection file per (climate, climate_gradient,
    # ocean); ``run.py`` wires them into ``run_hist`` and ``run_proj``
    # respectively. Aliases keep the column names PISM's ISMIP6 module
    # expects (``surface_input`` = climate, ``frontal_melt`` = ocean).

    forcing_paths: dict[tuple[str, str, str], Path] = {}
    for gcm in gcms:
        for epoch_pathway, ep_start, ep_end, epoch_key in epoch_specs:
            for forcing in ("climate", "climate_gradient", "ocean"):
                forcing_paths[(gcm, epoch_key, forcing)] = input_path / forcing_names[(gcm, epoch_pathway, forcing)]

    # Processes (not threads): HDF5 isn't reliably thread-safe across all
    # builds (Chinook segfaults), so each worker gets its own interpreter
    # and HDF5 state.
    with ProcessPoolExecutor(max_workers=8) as executor:
        future_to_path = {executor.submit(check_xr_lazy, p, verbose=False): p for p in forcing_paths.values()}
        for future in tqdm(
            as_completed(future_to_path),
            total=len(future_to_path),
            desc="Checking forcing files",
            unit="file",
        ):
            p = future_to_path[future]
            if not future.result():
                print(f"{p.resolve()} is not valid ✗")

    dfs: list[pd.DataFrame] = []
    epoch_keys = [key for *_, key in epoch_specs]
    for gcm in gcms:
        row = dict(files_dict)
        for epoch_key in epoch_keys:
            climate_f = forcing_paths[(gcm, epoch_key, "climate")]
            climate_grad_f = forcing_paths[(gcm, epoch_key, "climate_gradient")]
            ocean_f = forcing_paths[(gcm, epoch_key, "ocean")]
            row[f"climate_{epoch_key}_file"] = climate_f.resolve()
            row[f"climate_gradient_{epoch_key}_file"] = climate_grad_f.resolve()
            row[f"ocean_{epoch_key}_file"] = ocean_f.resolve()
            row[f"surface_input_{epoch_key}_file"] = climate_f.resolve()
            row[f"frontal_melt_{epoch_key}_file"] = ocean_f.resolve()
        row["sample"] = gcm
        dfs.append(pd.DataFrame.from_dict([row]))

    df = pd.concat(dfs).reset_index(drop=True)
    return df


def main():
    """
    Run main script.
    """

    # set up the option parser
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = "Stage ISMIP7 Greenland."
    parser.add_argument("--bucket", help="AWS S3 Bucket to upload output files to")
    parser.add_argument(
        "--bucket-prefix",
        help="AWS prefix (location in bucket) to add to product files",
        default="",
    )
    parser.add_argument(
        "--output-path",
        help="Path to save all files.",
        type=Path,
        default=Path("data/ismip7_greenland"),
    )
    parser.add_argument(
        "--data-path",
        help="Shared directory for staged input data (reused across runs). " "Defaults to <output-path>/input.",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--dataset-version",
        help="Overrides campaign.version, the S3 subdirectory (<prefix>/<version>/) the staged inputs are fetched from.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--force-overwrite",
        help="Force downloading all files.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-observations",
        help="Skip preparing the observed mass balance into <output-path>/output/observations.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--resolution",
        help="Grid resolution the run will use (e.g. 1800m); picks the front-retreat mask built for it. "
        "Defaults to the config's grid.resolution.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "CONFIG_FILE",
        help="CONFIG TOML.",
        nargs=1,
    )

    options, unknown = parser.parse_known_args()

    force_overwrite = options.force_overwrite

    config_file = options.CONFIG_FILE[0]
    cfg = load_config(config_file)

    counter = cfg.run_info.counter
    paths = ensure_local_structure(work_dir=options.output_path, input_dir=options.data_path, counter=counter)
    path = paths["work"]
    input_dir = paths["input"]

    # Applied before as_params(): the campaign dict is a plain snapshot, so a
    # later assignment would not reach the value stage() actually reads.
    if options.dataset_version is not None:
        cfg.campaign.version = options.dataset_version
    config = cfg.campaign.as_params()

    is_df = stage(
        config,
        paths=paths,
        force_overwrite=force_overwrite,
        resolution=options.resolution or cfg.grid.resolution,
    )
    is_df.to_csv(input_dir / Path("ismip7_greenland_files.csv"))
    # The observed thickness change goes beside the output like the
    # mass-balance products below, whatever --no-observations says: it is
    # already on disk, and the comparison tools look in one place.
    place_dh_observations(config, input_dir, path)
    # The basin outline the per-region post-processing reduces over, so the
    # regions can be recomputed from the submission tree alone.
    place_outline(config, input_dir, path)

    # Observed mass balance, for validating the run against afterwards. The
    # cache sits beside the staged inputs, which is already the directory
    # shared between runs, so the ~500 MB is fetched once and not per run.
    # ``skip_errors``: these are not run inputs, and the GRACE Tellus product
    # needs an Earthdata login, so a missing one must not fail the staging.
    if not options.no_observations:
        prepare_observations(
            path,
            cache_path=input_dir / Path("observations"),
            force_overwrite=force_overwrite,
            skip_errors=True,
        )

    if options.bucket:
        prefix = f"{options.bucket_prefix}/ismip7_greenland" if options.bucket_prefix else "ismip7_greenland"
        local_to_s3(path, bucket=options.bucket, prefix=prefix)


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    main()
