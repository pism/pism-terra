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

# pylint: disable=too-many-positional-arguments,broad-exception-caught,unused-variable

"""
Running.
"""

from __future__ import annotations

import re
import shutil
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pyfiglet import Figlet

from pism_terra.aws import local_to_s3
from pism_terra.config import PASS_THROUGH_SECTIONS, JobConfig, load_config, load_uq
from pism_terra.download import file_localizer
from pism_terra.glacier.execute import find_first_and_execute
from pism_terra.glacier.observations import DH_END, DH_START
from pism_terra.glacier.stage import campaign_years, place_observations, stage_glacier
from pism_terra.inversion import forward_leg_from_inversion
from pism_terra.sampling import generate_samples
from pism_terra.workflow import (
    RGI_ID_PATTERN,
    add_profile_option,
    add_provenance,
    apply_choice_mapping,
    check_template_legs,
    dict2str,
    filter_overrides_by_config,
    normalize_row,
    postprocess_ntasks,
    sort_dict_by_key,
    validate_pism_options,
)

# one Jinja environment for all renders
_JINJA = Environment(undefined=StrictUndefined, autoescape=False)


# Dotted PISM flags that name the climate forcing file. The init leg swaps
# them to ``campaign.init_climate``'s file so a run can spin up on a
# climatology and then continue on the transient forcing. The lapse-rate
# correction (``atmosphere.elevation_change.file``) reads the surface of the
# forcing it corrects, so it follows ``atmosphere.given.file``.
CLIMATE_FILE_OPTIONS = (
    "atmosphere.elevation_change.file",
    "atmosphere.given.file",
    "surface.debm_simple.albedo_input.file",
)

#: Fields regridded from a spin-up state when ``['input']`` does not pin
#: ``input.regrid.vars``: the thermal/basal state, leaving the geometry to the
#: boot file. Same choice as the ISMIP7 Greenland configs.
DEFAULT_REGRID_VARS = "litho_temp,enthalpy,age,tillwat"

#: Debris transport state carried over from a spin-up that ran the debris
#: model. A spin-up without it has neither, and the run keeps the debris
#: cover it bootstraps from the boot file.
DEBRIS_REGRID_VARS = ("debris_thickness", "englacial_debris_concentration")


def _debris_transport_on(run: Mapping[str, object]) -> bool:
    """
    Tell whether a run's options switch on PISM's debris transport model.

    Parameters
    ----------
    run : Mapping[str, object]
        Assembled option dict.

    Returns
    -------
    bool
        ``True`` when ``debris.models`` lists ``transport``.
    """
    models = str(run.get("debris.models", ""))
    return "transport" in [m.strip() for m in models.split(",")]


#: Surface options that read the staged debris file. PISM takes one or the
#: other: ``thickness`` turns ``debris_thickness`` into a melt factor
#: (Verhaegen et al.), ``ice_melt_scaling`` reads ``ice_melt_scaling_factor``.
DEBRIS_SURFACE_FILE_OPTIONS = ("surface.debris.thickness.file", "surface.debris.ice_melt_scaling.file")


def _is_placeholder(value: object) -> bool:
    """
    Tell whether a config value is the ``"none"`` placeholder that staging fills in.

    Parameters
    ----------
    value : object
        The config value.

    Returns
    -------
    bool
        ``True`` for ``"none"`` in any case and spacing.
    """
    return isinstance(value, str) and value.strip().lower() == "none"


def _fill_debris_placeholders(overrides: Mapping[str, object], options: Mapping[str, object]) -> dict[str, object]:
    """
    Keep the staged debris file only for the debris surface options the config asks to fill.

    The run offers the staged debris file to both
    :data:`DEBRIS_SURFACE_FILE_OPTIONS`; a surface model takes it where its
    config holds the ``"none"`` placeholder. An empty value means the option
    is unused and stays so, since PISM refuses both set at once.

    Parameters
    ----------
    overrides : Mapping[str, object]
        Overrides already filtered to the options of *options*.
    options : Mapping[str, object]
        The config's options for the leg.

    Returns
    -------
    dict[str, object]
        *overrides* without the debris surface options *options* leaves unset.
    """
    return {
        key: value
        for key, value in overrides.items()
        if key not in DEBRIS_SURFACE_FILE_OPTIONS or _is_placeholder(options.get(key, ""))
    }


def _require_debris_input(run: Mapping[str, object]) -> None:
    """
    Stop when a debris option needs the debris file but none was staged.

    The config carries ``debris.transport.input.file = "none"`` (debris
    transport) and ``surface.debris.thickness.file`` or
    ``surface.debris.ice_melt_scaling.file = "none"`` (debris melt scaling)
    as placeholders that staging fills with ``debris_{rgi_id}.nc``; it only
    does so when ``campaign.debris`` names a dataset. Left as ``"none"``, PISM
    would try to open a file of that name.

    Parameters
    ----------
    run : Mapping[str, object]
        Option dict after the staged files were applied.

    Raises
    ------
    ValueError
        If a placeholder is still in place: a melt scaling one at all, the
        transport one with the debris transport model on.
    """
    for option in DEBRIS_SURFACE_FILE_OPTIONS:
        if _is_placeholder(run.get(option, "")):
            raise ValueError(
                f"{option} is still 'none': no debris file was staged. Set "
                'campaign.debris (e.g. debris = "rounce") so pism-glacier-stage writes debris_{rgi_id}.nc '
                "and the run points at it, or pick a surface model without debris melt scaling."
            )
    if not _debris_transport_on(run):
        return
    if _is_placeholder(run.get("debris.transport.input.file", "")):
        raise ValueError(
            "debris.models = transport but no debris file was staged, so debris.transport.input.file is still "
            "'none'. Set campaign.debris (e.g. debris = \"rounce\") so pism-glacier-stage writes "
            "debris_{rgi_id}.nc and the run points at it."
        )


#: Options that would read a temperature spread from a file.
SPREAD_FILE_OPTIONS = ("surface.debm_simple.std_dev.file", "surface.pdd.std_dev.file")


def _require_spread_file(run: Mapping[str, object]) -> None:
    """
    Stop when a surface model reads the temperature spread from no file.

    No climate forcing carries a temperature spread (``air_temp_sd``): the
    surface models use a constant ``std_dev.value``. A config that still
    declares ``surface.pdd.std_dev.file`` or ``surface.debm_simple.std_dev.file``
    is left with its ``"none"`` placeholder, and PISM would try to open a file
    of that name.

    Parameters
    ----------
    run : Mapping[str, object]
        Option dict after the staged files were applied.

    Raises
    ------
    ValueError
        If a spread-file option is still ``"none"``.
    """
    unset = [option for option in SPREAD_FILE_OPTIONS if str(run.get(option, "")).strip().lower() == "none"]
    if unset:
        raise ValueError(
            f"{', '.join(unset)} still 'none': no climate forcing carries air_temp_sd. Set a constant "
            "spread instead (surface.pdd.std_dev.value, surface.debm_simple.std_dev.value) and drop the file option."
        )


def _debris_vars_in(path: Path) -> list[str]:
    """
    List the debris transport variables a state file holds.

    Parameters
    ----------
    path : pathlib.Path
        PISM state file.

    Returns
    -------
    list of str
        The members of :data:`DEBRIS_REGRID_VARS` found in ``path``, in that order.
    """
    with xr.open_dataset(path, decode_times=False, decode_cf=False) as ds:
        return [name for name in DEBRIS_REGRID_VARS if name in ds.variables]


def _bootstrap_from_init_state(cfg, run: dict, state_init: Path) -> None:
    """
    Start the main leg of a forward run from the init leg's state, in place.

    The init leg runs on a 365-day calendar counted from year 1
    (:data:`INIT_TIME_OPTIONS`) and the main leg on the config's, so the main
    leg cannot restart from the init state: a restart takes the time axis of
    the file it reads. It bootstraps from the state instead, which carries
    over the spun-up geometry, and regrids the rest of the spun-up state from
    the same file: ``['input'] input.regrid.vars`` when the config pins it,
    otherwise :data:`DEFAULT_REGRID_VARS`, plus :data:`DEBRIS_REGRID_VARS`
    when the debris transport model is on. The init leg is built from the
    same options, so it ran the debris model too and its state holds them.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration; its ``['input']`` table may pin the variables.
    run : dict
        Assembled option dict of the main leg. Mutated.
    state_init : pathlib.Path
        State file the init leg writes.
    """
    pinned = str(cfg.input.get("input.regrid.vars", "none")).strip()
    if pinned.lower() == "none":
        regrid_vars = DEFAULT_REGRID_VARS.split(",")
        if _debris_transport_on(run):
            regrid_vars += list(DEBRIS_REGRID_VARS)
        pinned = ",".join(regrid_vars)
    run.update(
        {
            "input.file": state_init.resolve(),
            "input.bootstrap": "yes",
            "input.regrid.file": state_init.resolve(),
            "input.regrid.vars": pinned,
        }
    )


def _resolve_regrid_file(spec: str | Path | None, input_path: Path) -> Path | None:
    """
    Resolve the state file a run regrids from.

    Parameters
    ----------
    spec : str or pathlib.Path or None
        ``--regrid-file`` if given, else ``campaign.regrid_file``. ``None`` and
        the ``"none"`` placeholder both mean "bootstrap only". A local path is
        resolved as is; an S3/HTTP URI is downloaded into ``input_path``.
    input_path : pathlib.Path
        Per-glacier input directory that remote files are localized into.

    Returns
    -------
    pathlib.Path or None
        Absolute path of the state file, or ``None`` when no regridding is wanted.

    Raises
    ------
    FileNotFoundError
        If a local ``spec`` does not exist — typically the spin-up has not
        finished yet, or its state file is named differently than expected.
    """
    if spec is None or str(spec).strip().lower() == "none":
        return None
    spec = str(spec)
    if spec.startswith(("s3://", "https://", "http://")):
        return Path(file_localizer(spec, input_path)).resolve()
    regrid_file = Path(spec).expanduser().resolve()
    if not regrid_file.is_file():
        raise FileNotFoundError(
            f"regrid file {regrid_file} does not exist. Runs write their state to "
            "<output-path>/<RGI_ID>/output/state/state_g<res>_<RGI_ID>_id_<n>_<start>_<end>.nc; "
            "has the spin-up finished?"
        )
    return regrid_file


def _apply_regrid(run: dict, regrid_file: str | Path | None) -> None:
    """
    Wire ``input.regrid.*`` into the leg that bootstraps, in place.

    With a state file the run keeps bootstrapping from the boot file and
    regrids ``input.regrid.vars`` from that state, so the spin-up may have run
    at another resolution. Without one, the ``"none"`` placeholders a config
    may carry are removed so PISM never sees them.

    With the debris transport model on, the default variable list also takes
    the debris state (:data:`DEBRIS_REGRID_VARS`) when the spin-up holds it.
    A spin-up that ran without the debris model holds none, and the run keeps
    the debris cover it bootstraps from the boot file. (PISM cannot *restart*
    from such a state: it stops when ``debris_thickness`` is missing, which is
    why the debris-free case goes through the bootstrap-and-regrid path.)

    Parameters
    ----------
    run : dict
        Assembled option dict of the bootstrapping leg. Mutated.
    regrid_file : str or pathlib.Path or None
        State file to regrid from, or ``None``.
    """
    if regrid_file:
        run["input.regrid.file"] = Path(regrid_file).resolve()
        # ['input'] may pin the variable list (e.g. add thk to carry the spun-up
        # geometry); otherwise fall back to the thermal state.
        if str(run.get("input.regrid.vars", "none")).strip().lower() == "none":
            regrid_vars = DEFAULT_REGRID_VARS.split(",")
            if _debris_transport_on(run):
                regrid_vars += _debris_vars_in(Path(regrid_file))
            run["input.regrid.vars"] = ",".join(regrid_vars)
    else:
        run.pop("input.regrid.file", None)
        run.pop("input.regrid.vars", None)


#: Interval of the per-run elevation/mass-change extraction, matching the
#: Hugonnet et al. (2021) observational record the output is compared against
#: (re-exported from the observations module, which stages that record).


def snapshot_project_file(src: str | Path, dest_dir: str | Path) -> Path:
    """
    Copy a project file (config, template, UQ spec) into an experiment directory.

    An experiment's ``config/``, ``templates/`` and ``uq/`` directories record
    which files generated its run scripts. :func:`file_localizer` only writes
    there when it downloads a remote file, so local and package files are
    copied explicitly here. An identical copy is left untouched; a copy whose
    contents differ is overwritten with a notice, so re-running the generator
    for another glacier of the same experiment keeps the snapshot current.

    Parameters
    ----------
    src : str or pathlib.Path
        File to snapshot.
    dest_dir : str or pathlib.Path
        Directory the copy goes to; created if missing.

    Returns
    -------
    pathlib.Path
        Absolute path of the copy. Callers use it from here on, so the
        generated scripts refer to the snapshot rather than the original.
    """
    src = Path(src).expanduser().resolve()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = (dest_dir / src.name).resolve()
    if dest.exists():
        if dest.samefile(src) or dest.read_bytes() == src.read_bytes():
            return dest
        print(f"Updating snapshot {dest}: {src} changed since it was last copied")
    shutil.copy2(src, dest)
    return dest


def _dh_command(spatial_file: Path, output_path: Path, rgi_id: str, name_options: str) -> str:
    """
    Build the per-run change-extraction (dh) command.

    Renders a ``pism-glacier-postprocess-dh`` call that reduces the run's
    spatial output to the change in surface elevation between
    :data:`DH_START` and :data:`DH_END` (the Hugonnet et al. (2021) record),
    written to ``output/dh/``. Only ``usurf`` is differenced — that is what
    dh means here, and differencing every spatial variable would write a far
    larger file that nothing reads. Unlike the scalar reductions this needs
    no outline, so a command is always emitted.

    Parameters
    ----------
    spatial_file : pathlib.Path
        The run's spatial output, the input to the extraction.
    output_path : pathlib.Path
        The run's ``output/`` directory; the result goes in ``dh/`` beneath
        it (created by the tool).
    rgi_id : str
        Glacier identifier, for the output filename.
    name_options : str
        Filename stem chunk shared with the run outputs (``id_<sample>``,
        with the ``_uq_<n>`` suffix for ensemble members, or the descriptive
        fallback). Keeps members of one ensemble from overwriting each
        other's dh file.

    Returns
    -------
    str
        The command line.
    """
    outfile = output_path / "dh" / f"dh_{rgi_id}_{name_options}_{DH_START}_{DH_END}.nc"
    return (
        f"pism-glacier-postprocess-dh --vars usurf --start {DH_START} --end {DH_END} "
        f"{spatial_file.resolve()} {outfile.resolve()}"
    )


def _stakes_command(spatial_file: Path) -> str:
    """
    Build the per-run USGS stake extraction command.

    Renders a ``pism-glacier-extract-stakes`` call that samples the run's
    spatial output at every USGS benchmark stake and writes the series to
    ``output/stakes/`` beside ``spatial/``. A spatial file holds one whole
    grid per chunk, so reading a few stakes costs a pass over it; doing that
    once in the job, while the file is fresh, spares
    ``pism-glacier-usgs-benchmark-stakes`` (and ``pism-s4f-report``) from
    re-reading every run's spatial file. A run without stakes in its grid
    gets a small file saying so.

    Parameters
    ----------
    spatial_file : pathlib.Path
        The run's spatial output, the input to the extraction.

    Returns
    -------
    str
        The command line.
    """
    return f"pism-glacier-extract-stakes {spatial_file.resolve()}"


def _postprocess_commands(
    spatial_file: Path,
    output_path: Path,
    outline_c_file: str,
    outline_g_file: str,
    config_cli: dict,
    rgi_id: str | None = None,
) -> str:
    """
    Build the per-run post-processing commands.

    A glacier run is reduced twice: once against the complex outline (``-C``,
    one region — the whole glacier complex) and once against the per-glacier
    outlines (``-G``, one region per glacier). Both read the same spatial file,
    so the outputs are named for the outline type to keep them apart.

    Parameters
    ----------
    spatial_file : pathlib.Path
        The run's spatial output, the input to both reductions.
    output_path : pathlib.Path
        The run's ``output/`` directory; the results go in
        ``processed_scalar/`` beneath it.
    outline_c_file, outline_g_file : str
        Complex and glacier outline paths, or ``"none"`` when the run was
        staged without outlines.
    config_cli : dict
        CLI overrides; only ``"ntasks"`` is consulted, to size the Dask
        cluster the reduction runs on.
    rgi_id : str or None, optional
        RGI id of the run's complex. When it is one, the per-glacier
        reduction numbers its glaciers by complex and glacier (``--group``),
        so the ``scalar_G_*`` files of several complexes combine with
        :func:`xarray.open_mfdataset`.

    Returns
    -------
    str
        Newline-separated commands, or an empty string when no outline is
        available to reduce over.
    """
    stem = spatial_file.name
    stem = stem[len("spatial_") :] if stem.startswith("spatial_") else stem
    scalar_dir = output_path / "processed_scalar"
    ntasks = postprocess_ntasks(config_cli)

    commands = []
    group = f" --group {rgi_id}" if rgi_id is not None and RGI_ID_PATTERN.match(rgi_id) else ""
    for kind, outline in (("C", outline_c_file), ("G", outline_g_file)):
        if outline == "none":
            continue
        outfile = scalar_dir / f"scalar_{kind}_{stem}"
        options = ntasks + (group if kind == "G" else "")
        commands.append(f"pism-postprocess-scalar {spatial_file.resolve()} {outfile.resolve()} {outline}{options}")
    return "\n".join(commands)


#: Time axis of the init leg. It is a spin-up in model years (0001, 0002, ...)
#: on a forcing that is cycled, normally a monthly climatology written on a
#: 365-day axis counted from year 1; the leg uses that same calendar and
#: reference date whatever the main leg's ``[time]`` section says.
INIT_TIME_OPTIONS = {"time.calendar": "365_day", "time.reference_date": "0001-01-01"}


def _init_span(cfg, config_cli: dict | None) -> tuple[str | None, str | None]:
    """
    Resolve the bounds of the init leg: command line first, then the config.

    Parameters
    ----------
    cfg : PismConfig
        Loaded config, whose ``[campaign]`` section may carry ``init_start``
        and ``init_end``.
    config_cli : dict or None
        Command-line overrides; ``init_start``/``init_end`` win over the config.

    Returns
    -------
    tuple of (str or None, str or None)
        ``(init_start, init_end)``; ``None`` where neither source sets one.

    Raises
    ------
    SystemExit
        If the command line gives one bound and nothing supplies the other:
        the init leg would silently not be rendered.
    """
    config_cli = config_cli or {}
    init_start = config_cli.get("init_start") or cfg.campaign.init_start
    init_end = config_cli.get("init_end") or cfg.campaign.init_end
    given = [name for name in ("init_start", "init_end") if config_cli.get(name)]
    if given and not (init_start and init_end):
        missing = "init_end" if init_start else "init_start"
        raise SystemExit(
            f"--{given[0].replace('_', '-')} needs --{missing.replace('_', '-')} as well "
            f"(or [campaign] {missing} in the config): an init leg has both a start and an end."
        )
    return init_start, init_end


def _init_surface_keys(cfg) -> set[str]:
    """
    List the options of the init leg's own surface model.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration.

    Returns
    -------
    set of str
        The dotted PISM flags of ``[surface.options.<init_surface_model>]``;
        empty when ``campaign.init_surface_model`` is unset or names no table.
    """
    init_surface_model = cfg.campaign.init_surface_model
    if not init_surface_model:
        return set()
    return set(cfg.surface.options.get(init_surface_model) or ())


def _build_init_leg(
    cfg,
    run: Mapping[str, object],
    *,
    rgi_id: str,
    init_start: str,
    init_end: str,
    resolution: str,
    name_options: str,
    init_climate_file: str | Path | None,
    init_surface_model: str | None = None,
    overrides: Mapping[str, object] | None = None,
    state_path: Path,
    scalar_path: Path,
    spatial_path: Path,
    pism_config_cdl: str | Path | None,
) -> tuple[str, Path, str]:
    """
    Build the optional init leg that the main run restarts from.

    A short bootstrap run over ``campaign.init_start``..``campaign.init_end``,
    letting the geometry and thermal state settle before the run of interest.
    ``campaign.init_climate`` optionally swaps the forcing for this leg only —
    typically a monthly climatology, which PISM cycles, so the spin-up is not
    tied to a particular stretch of the historical record. The leg runs on a
    365-day calendar counted from year 1 (:data:`INIT_TIME_OPTIONS`), the time
    axis such a climatology is written on; the main leg keeps the config's.
    ``campaign.init_spatial_times`` sets this leg's ``output.spatial.times``.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration: the surface option tables and the
        ``[campaign]`` keys of the init leg.
    run : Mapping[str, object]
        The fully assembled main-leg option dict. Copied, then re-timed and
        re-pointed at the init outputs; nothing is mutated in place.
    rgi_id : str
        Glacier identifier, for the output filenames.
    init_start, init_end : str
        Time bounds of the init leg as ``YYYY-MM-DD``.
    resolution : str
        Grid resolution tag (e.g. ``"500m"``), for filenames.
    name_options : str
        Filename stem chunk shared with the main leg (``id_<sample>`` or the
        descriptive fallback).
    init_climate_file : str or pathlib.Path or None
        Forcing staged for ``campaign.init_climate``. When ``None`` the init
        leg keeps the main leg's climate.
    init_surface_model : str or None, optional
        Key of ``cfg.surface.options`` selecting a surface model for this leg
        only, from ``campaign.init_surface_model``. When ``None`` the init leg
        keeps the main leg's surface model.
    overrides : Mapping[str, object] or None, optional
        The staged files and UQ samples (dotted PISM flags) the main leg was
        built with, before they were filtered against its options. Those that
        name an option of the init surface model are applied to it, so a file
        only that model reads (``surface.force_to_thickness.file`` when the
        main leg runs without forcing) is still filled in.
    state_path, scalar_path, spatial_path : pathlib.Path
        Output directories.
    pism_config_cdl : str or pathlib.Path or None
        Optional PISM CDL master config for option validation.

    Returns
    -------
    tuple of (str, pathlib.Path, str)
        ``(run_init_str, state_init, init_tag)`` — the rendered command line,
        the state file the next leg restarts from, and the
        ``g<res>_<rgi_id>_<opts>_<init_start>_<init_end>`` filename tag (used
        e.g. to name the inversion output).

    Raises
    ------
    ValueError
        If ``init_surface_model`` names no ``[surface.options.*]`` table.
    """
    run_init = dict(run)
    run_init.pop("time.start", None)
    run_init.pop("time.end", None)
    run_init.update({"time.start": init_start, "time.end": init_end, **INIT_TIME_OPTIONS})

    if init_surface_model is not None:
        if init_surface_model not in cfg.surface.options:
            raise ValueError(
                f"campaign.init_surface_model = {init_surface_model!r} names no [surface.options.*] "
                f"table in the config; available: {sorted(cfg.surface.options)}"
            )
        # Drop the main leg's surface options wholesale, then lay down the init
        # model's. A bare ``"none"`` is the placeholder staging fills in, so
        # keep whatever the main leg resolved it to rather than reverting the
        # forcing files to unset.
        for option in cfg.surface.selected():
            run_init.pop(option, None)
        init_surface = dict(cfg.surface.options[init_surface_model])
        for option, value in init_surface.items():
            placeholder = isinstance(value, str) and value.strip().lower() == "none"
            if placeholder and option in run:
                init_surface[option] = run[option]
        # The main leg's overrides were filtered against the main leg's
        # options, which dropped every one that only this model knows. Apply
        # them here: without this the init leg ran with
        # ``surface.force_to_thickness.file none`` whenever the main leg had
        # no forcing, and with the config's value of any sampled parameter.
        init_overrides, _ = filter_overrides_by_config(dict(overrides or {}), init_surface.keys())
        init_surface.update(_fill_debris_placeholders(init_overrides, init_surface))
        run_init.update(init_surface)

    # A spin-up rarely needs the fields as often as the run of interest.
    if cfg.campaign.init_spatial_times is not None:
        run_init["output.spatial.times"] = cfg.campaign.init_spatial_times

    if init_climate_file is not None:
        # Only re-point the options the main leg actually carries: which of
        # them exist depends on the selected surface model.
        for option in CLIMATE_FILE_OPTIONS:
            if option in run_init:
                run_init[option] = init_climate_file

    init_tag = f"g{resolution}_{rgi_id}_{name_options}_{init_start}_{init_end}"
    state_init = state_path / Path(f"state_{init_tag}.nc")
    run_init.update(
        {
            "output.file": state_init.resolve(),
            "output.scalar.file": (scalar_path / Path(f"scalar_{init_tag}.nc")).resolve(),
            "output.spatial.file": (spatial_path / Path(f"spatial_{init_tag}.nc")).resolve(),
        }
    )
    add_profile_option(run_init, cfg.campaign.profile)

    if pism_config_cdl is not None:
        validate_pism_options(run_init, pism_config_cdl)

    return dict2str(sort_dict_by_key(run_init)), state_init, init_tag


def _render_inverse_run(
    rgi_id: str,
    config_file: str | Path,
    template_file: Path | str,
    outline_file: Path | str | None,
    path: str | Path = "result",
    config_cli: dict | None = None,
    debug: bool = False,
    *,
    uq: Mapping[str, object] | pd.Series | None = None,
    sample: int | None = None,
    init_climate_file: str | Path | None = None,
    pism_config_cdl: str | Path | None = None,
):
    """
    Configure and generate a chained PISM inverse job script for a single glacier (ensemble-ready).

    Reads a TOML configuration, merges optional ensemble overrides (``uq``),
    renders a submission script from a Jinja2 template, and writes both the
    script and a companion TOML describing the resolved run parameters.
    Also emits a command-line string of PISM flags derived from the config and
    overrides.

    The generated script runs three legs, in this order:

    1. **Init/prior** (``run_init_str``): a bootstrap forward run spanning
       ``campaign.init_start``..``campaign.init_end`` (required config
       fields), optionally forced by ``campaign.init_climate``, using the
       config's Mohr-Coulomb yield stress.
    2. **Inversion** (``inv_str``): the pismi call, restarting from the init
       leg's state file and writing the inverted ``tauc`` to
       ``output/inverse/``.
    3. **Main run** (``run_str``): the run of interest over
       ``time.start``..``time.end``, restarting from the init leg's state (no
       bootstrap), regridding ``tauc`` from the inversion output with
       ``basal_yield_stress.model = "constant"`` (the
       ``basal_yield_stress.mohr_coulomb.*`` options are dropped).

    Parameters
    ----------
    rgi_id : str
        Glacier identifier (e.g., ``"RGI2000-v7.0-C-01-04374"``). Used to build
        output directory and filenames.
    config_file : str or pathlib.Path
        Path to the PISM configuration TOML (contains ``run``, ``grid``,
        ``time``, ``surface``, ``energy``, ``stress_balance``, etc.).
    template_file : str or pathlib.Path
        Path to a Jinja2 submission template (e.g., SLURM/LSF script). The
        context is populated from validated ``RunConfig`` and ``JobConfig``.
    outline_file : str or pathlib.Path
        Path to a geopandas file with the glacier outline.
    path : str or pathlib.Path, optional
        Base output directory. A subfolder ``<path>/<rgi_id>`` is created with
        ``output/`` and ``run_scripts/`` subdirectories. Default is ``"result"``.
    config_cli : dict or None, optional
        CLI-side overrides applied after reading the config. Recognized keys:
        ``"resolution"`` (e.g. ``"200m"``), ``"nodes"`` (int), ``"ntasks"``
        (int), ``"tasks"`` (int, MPI tasks per node), ``"queue"`` (str),
        ``"walltime"`` (``HH:MM:SS``), ``"stress_balance"`` (sub-model name
        swap, e.g. ``"sia"``), and ``"start"`` / ``"end"`` (``YYYY-MM-DD``
        time bounds). Any value of ``None`` falls back to the config file.
        Default is ``None`` (no overrides).
    debug : bool, optional
        If ``True``, skip rendering the template (leave it empty) but still
        append the constructed PISM command line to the output script.
        Default is ``False``.
    uq : Mapping[str, object] or pandas.Series or None, optional
        Ensemble overrides. Keys are **dotted PISM flags** (e.g.,
        ``"surface.pdd.factor_ice"``, ``"input.file"``). Values are inserted into
        the run dictionary and thus into the generated command line. If ``uq``
        contains a key ``"sample"``, it is used (when ``sample`` is not provided)
        to suffix output filenames and scripts.
    sample : int or None, optional
        Ensemble member identifier. If not provided, and ``uq`` has
        ``"sample"``, that value is used. The value changes the filename
        stem used for outputs (e.g., ``..._s0042``). If neither is provided,
        filenames use a descriptive ``surface/energy/stress_balance`` suffix.
    init_climate_file : str or pathlib.Path or None, optional
        Forcing staged for ``campaign.init_climate``, used by the init leg
        only. When ``None`` the init leg keeps the main leg's climate.
    pism_config_cdl : str or Path or None, optional
        Path to a PISM CDL master config file. If provided, all run options
        are validated against it before generating the command line.

    Raises
    ------
    ValueError
        If configuration validation fails upstream (e.g., via Pydantic models),
        or if provided overrides are of incompatible types.
    SystemExit
        If ``campaign.init_start`` / ``campaign.init_end`` are missing — the
        inversion has no prior state to restart from without them.

    Notes
    -----
    - The Jinja2 context is populated from validated ``RunConfig`` and
      ``JobConfig`` (config values) plus any CLI overrides provided here
      for ``ntasks``, ``nodes``, ``queue``, ``walltime``.
    - ``uq`` overrides are merged **after** reading the config; they can set or
      replace any dotted PISM flag (e.g., swapping input or forcing files).
    - The function attempts to open NetCDF inputs referenced by keys ending
      with ``.file`` (excluding ``output.*``) using ``xarray.open_dataset`` and
      prints a ✓/✗ check; it does not stop the run on failure.

    Examples
    --------
    Basic use with config and template:

    >>> run_forward(
    ...     rgi_id="RGI2000-v7.0-C-01-04374",
    ...     config_file="config/init_stampede3.toml",
    ...     template_file="templates/stampede3.j2",
    ...     path="result",
    ... )

    Ensemble member with overrides from a pandas row (e.g., Latin Hypercube):

    >>> row = df_samples.loc[17]  # contains dotted keys + 'sample'
    >>> run_forward(
    ...     rgi_id="RGI2000-v7.0-C-01-04374",
    ...     config_file="config/init_stampede3.toml",
    ...     template_file="templates/stampede3.j2",
    ...     uq=row,             # dotted PISM flags to override
    ...     sample=None,        # will be inferred from row['sample'] if present
    ...     ntasks=112,         # optional template/run override
    ... )
    """

    outline_file = str(Path(outline_file).resolve()) if (outline_file is not None) else "none"
    # Derive the complex (-C) and glacier (-G) outline paths (co-located in the
    # staging dir) so postprocessing can clip to either. See stage.py.
    if outline_file != "none":
        _outline_dir = Path(outline_file).parent
        outline_c_file = str((_outline_dir / f"rgi_{rgi_id}-C.gpkg").resolve())
        outline_g_file = str((_outline_dir / f"rgi_{rgi_id}-G.gpkg").resolve())
    else:
        outline_c_file = outline_g_file = "none"
    cfg = load_config(config_file)

    # The inverse chain is init -> pismi -> main run: pismi inverts on the
    # init leg's state file, so the init bounds are required here (unlike the
    # forward chain, where the init leg is optional).
    config_cli = config_cli or {}
    init_start, init_end = _init_span(cfg, config_cli)
    if not init_start or not init_end:
        raise SystemExit(
            "run-inverse requires [campaign] init_start and init_end (e.g. "
            'init_start = "0001-01-01", init_end = "0021-01-01") to bound the '
            "init/prior leg the inversion restarts from; add them to the "
            "campaign section of the config TOML, or pass --init-start and --init-end."
        )

    resolution = config_cli.get("resolution")
    if resolution:
        resolution = re.sub(r"\s+", "", resolution)

        # update GridConfig and force dx/dy to be derived from the new resolution
        cfg.grid.resolution = resolution
        cfg.grid.dx = None
        cfg.grid.dy = None

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    glacier_path = path / Path(rgi_id)
    glacier_path.mkdir(parents=True, exist_ok=True)
    log_path = glacier_path / Path("logs")
    log_path.mkdir(parents=True, exist_ok=True)
    output_path = glacier_path / Path("output")
    output_path.mkdir(parents=True, exist_ok=True)
    scalar_path = output_path / Path("scalar")
    scalar_path.mkdir(parents=True, exist_ok=True)
    spatial_path = output_path / Path("spatial")
    spatial_path.mkdir(parents=True, exist_ok=True)
    state_path = output_path / Path("state")
    state_path.mkdir(parents=True, exist_ok=True)
    inv_path = output_path / Path("inverse")
    inv_path.mkdir(parents=True, exist_ok=True)

    # CLI override for the stress-balance model. Apply before assembling the
    # forward (``run``) and inverse (``inv``) option dicts so both pick up the
    # swapped model — otherwise the pismi call keeps the config's model.
    stress_balance_cli = config_cli.get("stress_balance")
    if stress_balance_cli is not None:
        cfg.stress_balance.model = stress_balance_cli
    if uq is not None:
        cfg.select_models(normalize_row(uq))

    run = {}
    for section in PASS_THROUGH_SECTIONS:
        run.update(getattr(cfg, section))
    run.update(cfg.stress_balance.selected())
    run.update(cfg.atmosphere.selected())
    run.update(cfg.ocean.selected())
    run.update(cfg.surface.selected())
    run.update(cfg.energy.selected())
    run.update(cfg.hydrology.selected())
    run.update(cfg.debris.selected())
    run.update(cfg.grid.as_params())
    run.update(cfg.run_info.as_params())
    run.update(cfg.time.as_params())
    # Forward solver knobs ([solver.forward]) drive the forward pism call.
    run.update(cfg.solver.get("forward", {}))

    inv = {}
    inv.update(getattr(cfg, "iceflow"))
    inv.update(getattr(cfg, "inverse"))
    # Inverse solver knobs ([solver.inverse]) drive the pismi call.
    inv.update(cfg.solver.get("inverse", {}))

    # cfg.stress_balance.selected() carries everything the forward run needs
    # (model options + PETSc solver knobs like bp_* / inv_adj_*). The pismi
    # call only needs the ``stress_balance.*`` dotted options; the solver
    # flags are picked up by the prior pism call (and inherited from the
    # state file). Filter so inv_str stays minimal.
    inv.update({k: v for k, v in cfg.stress_balance.selected().items() if k.startswith("stress_balance.")})

    # The energy block defines the ice rheology (``energy.model`` and the
    # ``flow_law``/ice-softness settings), which the Blatter forward and adjoint
    # solves in pismi depend on. It is pure physics (no PETSc solver knobs), so
    # forward it whole; without it the inverse run silently uses PISM's default
    # rheology instead of the configured one.
    inv.update(cfg.energy.selected())

    template_file = Path(template_file)
    env = Environment(loader=FileSystemLoader(template_file.parent))
    template = env.get_template(template_file.name)

    # CLI overrides for time bounds. ``cfg.time`` is a TimeConfig pydantic
    # model with field names ``time_start`` / ``time_end`` (aliased to the
    # dotted ``"time.start"`` / ``"time.end"``), so we set attributes, not
    # items. We drop the prior value from ``run`` first and re-apply via
    # ``as_params()`` so the dotted alias replaces cleanly.
    _start = config_cli.get("start")
    _end = config_cli.get("end")
    if _start is not None:
        run.pop("time.start", None)
        cfg.time.time_start = _start
        run.update(cfg.time.as_params())

    if _end is not None:
        run.pop("time.end", None)
        cfg.time.time_end = _end
        run.update(cfg.time.as_params())

    start = cfg.model_dump(by_alias=True)["time"]["time.start"]
    end = cfg.model_dump(by_alias=True)["time"]["time.end"]

    if resolution is None:
        resolution = cfg.model_dump(by_alias=True)["grid"]["resolution"]
    # ``cfg.stress_balance.model`` was already swapped (if requested) before the
    # option dicts were built, so the generated command(s) reflect the CLI choice.
    stress_balance = cfg.model_dump(by_alias=True)["stress_balance"]["model"]

    energy = cfg.model_dump(by_alias=True)["energy"]["model"]
    surface = cfg.model_dump(by_alias=True)["surface"]["model"]

    if sample is None:
        name_options = f"surface_{surface}_energy_{energy}_stress_balance_{stress_balance}"
    else:
        name_options = f"id_{sample}"

    uq_clean = normalize_row(uq) if uq is not None else {}
    # Prefer explicit `sample` arg; else default from uq['sample']
    if sample is None and "sample" in uq_clean:
        try:
            sample = int(uq_clean["sample"])
        except Exception:
            pass

    # Remove 'sample' from flag overrides; drop any key not in either the
    # ``run`` or ``inv`` dicts (e.g., surface.debm_simple.std_dev.file when
    # surface.model == "pdd"). ``inverse.*`` keys live in ``inv`` only, so
    # filtering against ``run.keys()`` alone would silently drop them — that
    # was the bug that kept ``inverse.file`` stuck at "none".
    all_overrides = {k: v for k, v in uq_clean.items() if k != "sample"}
    run_overrides, _ = filter_overrides_by_config(all_overrides, run.keys())
    inv_overrides, _ = filter_overrides_by_config(all_overrides, inv.keys())
    init_surface_keys = _init_surface_keys(cfg)
    skipped = [k for k in all_overrides if k not in run and k not in inv and k not in init_surface_keys]
    if skipped:
        print(f"Skipping uq overrides not in config: {skipped}")
    # Apply to both runtime dicts (these should be dotted PISM flags)
    run.update(_fill_debris_placeholders(run_overrides, run))
    inv.update(_fill_debris_placeholders(inv_overrides, inv))
    _require_debris_input(run)
    _require_spread_file(run)

    # The prior leg is the one that bootstraps, so an optional spin-up state
    # (``--regrid-file`` / ``campaign.regrid_file``) is regridded there; the
    # main leg below overwrites ``input.regrid.*`` with the inverted tauc.
    _apply_regrid(run, config_cli.get("regrid_file"))

    scalar_file = scalar_path / Path(f"scalar_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    spatial_file = spatial_path / Path(f"spatial_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    state_file = state_path / Path(f"state_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    run.update(
        {
            "output.file": state_file.resolve(),
            "output.scalar.file": scalar_file.resolve(),
            "output.spatial.file": spatial_file.resolve(),
        }
    )
    add_profile_option(run, cfg.campaign.profile)

    # Leg 1 (init/prior): a short bootstrap run over
    # ``campaign.init_start``..``campaign.init_end``. It is built from ``run``
    # *before* the tauc wiring below, so the prior is produced with the
    # config's Mohr-Coulomb yield stress. ``campaign.init_climate`` swaps the
    # forcing for that leg only — typically a climatology, which PISM cycles.
    # The chain is init -> pismi -> main run, so unlike the forward chain the
    # init leg is mandatory here: pismi needs a state file to invert on.
    run_init_str, state_init, init_tag = _build_init_leg(
        cfg,
        run,
        rgi_id=rgi_id,
        init_start=init_start,
        init_end=init_end,
        resolution=resolution,
        name_options=name_options,
        init_climate_file=init_climate_file,
        init_surface_model=cfg.campaign.init_surface_model,
        overrides=all_overrides,
        state_path=state_path,
        scalar_path=scalar_path,
        spatial_path=spatial_path,
        pism_config_cdl=pism_config_cdl,
    )

    # Leg 2 (inversion): pismi restarts from the init leg's state and writes
    # the inverted ``tauc``.
    inv_file = inv_path / Path(f"inv_{init_tag}.nc")
    inv.update({"input.file": state_init.resolve()})
    # inverse output file
    inv.update({"o": inv_file.resolve()})
    inv_str = dict2str(sort_dict_by_key(inv))

    # Leg 3 (main run): restart from the init state (no bootstrap) and regrid
    # exactly the fields the inversion wrote (tauc, hardav, or both for an
    # alternating inversion), held fixed. Applied after the uq overrides so
    # this wiring always wins; see pism_terra.inversion.forward_leg_from_inversion.
    run["input.file"] = state_init.resolve()
    run.pop("input.bootstrap", None)
    forward_leg_from_inversion(run, inv, inv_file.resolve())

    if pism_config_cdl is not None:
        validate_pism_options(run, pism_config_cdl)

    run_str = dict2str(sort_dict_by_key(run))

    job_opts = JobConfig(**cfg.job.model_dump())

    params = {
        **job_opts.model_dump(exclude_none=True, by_alias=True),
    }

    job_kwargs = {
        k: v
        for k, v in {
            "nodes": config_cli.get("nodes"),
            "ntasks": config_cli.get("ntasks"),
            "queue": config_cli.get("queue"),
            "output_path": log_path.resolve(),
            "tasks": config_cli.get("tasks"),
            "walltime": config_cli.get("walltime"),
        }.items()
        if v is not None
    }
    if job_kwargs:
        params.update(JobConfig(**job_kwargs).as_params())

    params.update({"run_init_str": run_init_str})
    params.update({"run_str": run_str})
    params.update({"inv_str": inv_str})
    params.update(
        {
            "post_process_str": _postprocess_commands(
                spatial_file, output_path, outline_c_file, outline_g_file, config_cli, rgi_id
            )
        }
    )
    params.update({"dh_str": _dh_command(spatial_file, output_path, rgi_id, name_options)})
    params.update({"stakes_str": _stakes_command(spatial_file)})
    # Jinja drops a variable the template never mentions, so a template
    # written for the other runner yields a script missing its main leg.
    check_template_legs(template_file, params)
    rendered_script = "" if debug else add_provenance(template.render(params))

    run_script_path = glacier_path / Path("run_scripts")
    run_script_path.mkdir(parents=True, exist_ok=True)

    run_script = run_script_path / Path(f"submit_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.sh")

    # Save or print the output
    run_script.write_text(rendered_script)

    print(f"\nSLURM script written to {run_script.resolve()}\n")


def _render_forward_run(
    rgi_id: str,
    config_file: str | Path,
    template_file: Path | str,
    outline_file: Path | str | None,
    path: str | Path = "result",
    config_cli: dict | None = None,
    debug: bool = False,
    *,
    uq: Mapping[str, object] | pd.Series | None = None,
    sample: int | None = None,
    init_climate_file: str | Path | None = None,
    pism_config_cdl: str | Path | None = None,
):
    """
    Configure and generate a PISM job script for a single glacier (ensemble-ready).

    Reads a TOML configuration, merges optional ensemble overrides (``uq``),
    renders a submission script from a Jinja2 template, and writes both the
    script and a companion TOML describing the resolved run parameters.
    Also emits a command-line string of PISM flags derived from the config and
    overrides.

    Parameters
    ----------
    rgi_id : str
        Glacier identifier (e.g., ``"RGI2000-v7.0-C-01-04374"``). Used to build
        output directory and filenames.
    config_file : str or pathlib.Path
        Path to the PISM configuration TOML (contains ``run``, ``grid``,
        ``time``, ``surface``, ``energy``, ``stress_balance``, etc.).
    template_file : str or pathlib.Path
        Path to a Jinja2 submission template (e.g., SLURM/LSF script). The
        context is populated from validated ``RunConfig`` and ``JobConfig``.
    outline_file : str or pathlib.Path
        Path to a geopandas file with the glacier outline.
    path : str or pathlib.Path, optional
        Base output directory. A subfolder ``<path>/<rgi_id>`` is created with
        ``output/`` and ``run_scripts/`` subdirectories. Default is ``"result"``.
    config_cli : dict or None, optional
        CLI-side overrides applied after reading the config. Recognized keys:
        ``"resolution"`` (e.g. ``"200m"``), ``"nodes"`` (int), ``"ntasks"``
        (int), ``"tasks"`` (int, MPI tasks per node), ``"queue"`` (str),
        ``"walltime"`` (``HH:MM:SS``), ``"stress_balance"`` (sub-model name
        swap, e.g. ``"sia"``), and ``"start"`` / ``"end"`` (``YYYY-MM-DD``
        time bounds). Any value of ``None`` falls back to the config file.
        Default is ``None`` (no overrides).
    debug : bool, optional
        If ``True``, skip rendering the template (leave it empty) but still
        append the constructed PISM command line to the output script.
        Default is ``False``.
    uq : Mapping[str, object] or pandas.Series or None, optional
        Ensemble overrides. Keys are **dotted PISM flags** (e.g.,
        ``"surface.pdd.factor_ice"``, ``"input.file"``). Values are inserted into
        the run dictionary and thus into the generated command line. If ``uq``
        contains a key ``"sample"``, it is used (when ``sample`` is not provided)
        to suffix output filenames and scripts.
    sample : int or None, optional
        Ensemble member identifier. If not provided, and ``uq`` has
        ``"sample"``, that value is used. The value changes the filename
        stem used for outputs (e.g., ``..._s0042``). If neither is provided,
        filenames use a descriptive ``surface/energy/stress_balance`` suffix.
    init_climate_file : str or pathlib.Path or None, optional
        Forcing staged for ``campaign.init_climate``, used by the init leg
        only. Ignored when the campaign config declares no init bounds.
    pism_config_cdl : str or Path or None, optional
        Path to a PISM CDL master config file. If provided, all run options
        are validated against it before generating the command line.

    Raises
    ------
    ValueError
        If configuration validation fails upstream (e.g., via Pydantic models),
        or if provided overrides are of incompatible types.

    Notes
    -----
    - The Jinja2 context is populated from validated ``RunConfig`` and
      ``JobConfig`` (config values) plus any CLI overrides provided here
      for ``ntasks``, ``nodes``, ``queue``, ``walltime``.
    - ``uq`` overrides are merged **after** reading the config; they can set or
      replace any dotted PISM flag (e.g., swapping input or forcing files).
    - The function attempts to open NetCDF inputs referenced by keys ending
      with ``.file`` (excluding ``output.*``) using ``xarray.open_dataset`` and
      prints a ✓/✗ check; it does not stop the run on failure.

    Examples
    --------
    Basic use with config and template:

    >>> run_forward(
    ...     rgi_id="RGI2000-v7.0-C-01-04374",
    ...     config_file="config/init_stampede3.toml",
    ...     template_file="templates/stampede3.j2",
    ...     path="result",
    ... )

    Ensemble member with overrides from a pandas row (e.g., Latin Hypercube):

    >>> row = df_samples.loc[17]  # contains dotted keys + 'sample'
    >>> run_forward(
    ...     rgi_id="RGI2000-v7.0-C-01-04374",
    ...     config_file="config/init_stampede3.toml",
    ...     template_file="templates/stampede3.j2",
    ...     uq=row,             # dotted PISM flags to override
    ...     sample=None,        # will be inferred from row['sample'] if present
    ...     ntasks=112,         # optional template/run override
    ... )
    """

    outline_file = str(Path(outline_file).resolve()) if (outline_file is not None) else "none"
    # Derive the complex (-C) and glacier (-G) outline paths (co-located in the
    # staging dir) so postprocessing can clip to either. See stage.py.
    if outline_file != "none":
        _outline_dir = Path(outline_file).parent
        outline_c_file = str((_outline_dir / f"rgi_{rgi_id}-C.gpkg").resolve())
        outline_g_file = str((_outline_dir / f"rgi_{rgi_id}-G.gpkg").resolve())
    else:
        outline_c_file = outline_g_file = "none"
    cfg = load_config(config_file)

    config_cli = config_cli or {}
    resolution = config_cli.get("resolution")
    if resolution:
        resolution = re.sub(r"\s+", "", resolution)

        # update GridConfig and force dx/dy to be derived from the new resolution
        cfg.grid.resolution = resolution
        cfg.grid.dx = None
        cfg.grid.dy = None

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    glacier_path = path / Path(rgi_id)
    glacier_path.mkdir(parents=True, exist_ok=True)
    log_path = glacier_path / Path("logs")
    log_path.mkdir(parents=True, exist_ok=True)
    output_path = glacier_path / Path("output")
    output_path.mkdir(parents=True, exist_ok=True)
    scalar_path = output_path / Path("scalar")
    scalar_path.mkdir(parents=True, exist_ok=True)
    spatial_path = output_path / Path("spatial")
    spatial_path.mkdir(parents=True, exist_ok=True)
    state_path = output_path / Path("state")
    state_path.mkdir(parents=True, exist_ok=True)

    # CLI override for the stress-balance model. Apply before assembling the
    # ``run`` option dict so it picks up the swapped model.
    stress_balance_cli = config_cli.get("stress_balance")
    if stress_balance_cli is not None:
        cfg.stress_balance.model = stress_balance_cli
    if uq is not None:
        cfg.select_models(normalize_row(uq))

    run = {}
    for section in (*PASS_THROUGH_SECTIONS, "inverse"):
        run.update(getattr(cfg, section))
    run.update(cfg.stress_balance.selected())
    run.update(cfg.atmosphere.selected())
    run.update(cfg.ocean.selected())
    run.update(cfg.surface.selected())
    run.update(cfg.energy.selected())
    run.update(cfg.hydrology.selected())
    run.update(cfg.debris.selected())
    run.update(cfg.grid.as_params())
    run.update(cfg.run_info.as_params())
    run.update(cfg.time.as_params())
    # Forward solver knobs ([solver.forward]) drive the forward pism call.
    run.update(cfg.solver.get("forward", {}))

    template_file = Path(template_file)
    env = Environment(loader=FileSystemLoader(template_file.parent))
    template = env.get_template(template_file.name)

    # CLI overrides for time bounds. ``cfg.time`` is a TimeConfig pydantic
    # model with field names ``time_start`` / ``time_end`` (aliased to the
    # dotted ``"time.start"`` / ``"time.end"``), so we set attributes, not
    # items. We drop the prior value from ``run`` first and re-apply via
    # ``as_params()`` so the dotted alias replaces cleanly.
    _start = config_cli.get("start")
    _end = config_cli.get("end")
    if _start is not None:
        run.pop("time.start", None)
        cfg.time.time_start = _start
        run.update(cfg.time.as_params())

    if _end is not None:
        run.pop("time.end", None)
        cfg.time.time_end = _end
        run.update(cfg.time.as_params())

    start = cfg.model_dump(by_alias=True)["time"]["time.start"]
    end = cfg.model_dump(by_alias=True)["time"]["time.end"]

    if resolution is None:
        resolution = cfg.model_dump(by_alias=True)["grid"]["resolution"]
    # ``cfg.stress_balance.model`` was already swapped (if requested) before the
    # option dicts were built, so the generated command(s) reflect the CLI choice.
    stress_balance = cfg.model_dump(by_alias=True)["stress_balance"]["model"]

    energy = cfg.model_dump(by_alias=True)["energy"]["model"]
    surface = cfg.model_dump(by_alias=True)["surface"]["model"]

    if sample is None:
        name_options = f"surface_{surface}_energy_{energy}_stress_balance_{stress_balance}"
    else:
        name_options = f"id_{sample}"

    uq_clean = normalize_row(uq) if uq is not None else {}
    # Prefer explicit `sample` arg; else default from uq['sample']
    if sample is None and "sample" in uq_clean:
        try:
            sample = int(uq_clean["sample"])
        except Exception:
            pass

    # Remove 'sample' from flag overrides; drop any key not in the config-derived
    # run dict (e.g., surface.debm_simple.std_dev.file when surface.model == "pdd").
    all_overrides = {k: v for k, v in uq_clean.items() if k != "sample"}
    overrides, skipped = filter_overrides_by_config(all_overrides, run.keys())
    # Options only the init leg's surface model knows are applied there.
    init_surface_keys = _init_surface_keys(cfg)
    skipped = [k for k in skipped if k not in init_surface_keys]
    if skipped:
        print(f"Skipping uq overrides not in config: {skipped}")
    # Apply to runtime dict (these should be dotted PISM flags)
    run.update(_fill_debris_placeholders(overrides, run))
    _require_debris_input(run)
    _require_spread_file(run)

    # Optional spin-up state to regrid from (``--regrid-file`` /
    # ``campaign.regrid_file``). Applied before the init leg is split off so
    # whichever leg bootstraps carries it; the main leg drops it again below.
    _apply_regrid(run, config_cli.get("regrid_file"))

    scalar_file = scalar_path / Path(f"scalar_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    spatial_file = spatial_path / Path(f"spatial_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    state_file = state_path / Path(f"state_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.nc")
    run.update(
        {
            "output.file": state_file.resolve(),
            "output.scalar.file": scalar_file.resolve(),
            "output.spatial.file": spatial_file.resolve(),
        }
    )
    add_profile_option(run, cfg.campaign.profile)

    # Optional init leg: when the campaign config carries init_start/init_end
    # (or --init-start/--init-end give them), render a short bootstrap run
    # first and start the main leg from its state instead of from the boot
    # file. The legs run on different calendars, so the main leg bootstraps
    # from that state and regrids the rest of it (_bootstrap_from_init_state). ``campaign.init_climate`` swaps the forcing for that leg only
    # — typically a climatology, which PISM cycles. Without the bounds the
    # main leg bootstraps as before.
    init_start, init_end = _init_span(cfg, config_cli)
    run_init_str = ""
    if init_start and init_end:
        run_init_str, state_init, _ = _build_init_leg(
            cfg,
            run,
            rgi_id=rgi_id,
            init_start=init_start,
            init_end=init_end,
            resolution=resolution,
            name_options=name_options,
            init_climate_file=init_climate_file,
            init_surface_model=cfg.campaign.init_surface_model,
            overrides=all_overrides,
            state_path=state_path,
            scalar_path=scalar_path,
            spatial_path=spatial_path,
            pism_config_cdl=pism_config_cdl,
        )
        _bootstrap_from_init_state(cfg, run, state_init)

    if pism_config_cdl is not None:
        validate_pism_options(run, pism_config_cdl)

    run_str = dict2str(sort_dict_by_key(run))

    job_opts = JobConfig(**cfg.job.model_dump())

    params = {
        **job_opts.model_dump(exclude_none=True, by_alias=True),
    }

    job_kwargs = {
        k: v
        for k, v in {
            "nodes": config_cli.get("nodes"),
            "ntasks": config_cli.get("ntasks"),
            "queue": config_cli.get("queue"),
            "output_path": log_path.resolve(),
            "tasks": config_cli.get("tasks"),
            "walltime": config_cli.get("walltime"),
        }.items()
        if v is not None
    }
    if job_kwargs:
        params.update(JobConfig(**job_kwargs).as_params())

    params.update({"run_init_str": run_init_str})
    params.update({"run_str": run_str})
    params.update(
        {
            "post_process_str": _postprocess_commands(
                spatial_file, output_path, outline_c_file, outline_g_file, config_cli, rgi_id
            )
        }
    )
    params.update({"dh_str": _dh_command(spatial_file, output_path, rgi_id, name_options)})
    params.update({"stakes_str": _stakes_command(spatial_file)})
    # Jinja drops a variable the template never mentions, so a template
    # written for the other runner yields a script missing its main leg.
    check_template_legs(template_file, params)
    rendered_script = "" if debug else add_provenance(template.render(params))

    run_script_path = glacier_path / Path("run_scripts")
    run_script_path.mkdir(parents=True, exist_ok=True)

    run_script = run_script_path / Path(f"submit_g{resolution}_{rgi_id}_{name_options}_{start}_{end}.sh")

    # Save or print the output
    run_script.write_text(rendered_script)

    print(f"\nSLURM script written to {run_script.resolve()}\n")


def _nullable_string(argument_string: str) -> str | None:
    """
    Handle null/None CLI parameters from HyP3.

    There's no way in AWS Batch to selectively include parameters, so HyP3 needs
    special handling for optional (nullable) API parameters. In the docker run command,
    null arguments will appear as the string `None`. This argparse type ensures all `None`
    strings are accurately represented as `None` objects in Python.

    Parameters
    ----------
    argument_string : str
        Argument string to parse.

    Returns
    -------
    str | None
        The parsed argument string.
    """
    if argument_string.strip().lower() == "none":
        return None

    return argument_string


def _build_cli_parser(description: str, *, supports_execute: bool) -> ArgumentParser:
    """
    Build the argparse parser shared by ``run_forward`` and ``run_inverse``.

    ``UQ_FILE`` is exposed as an *optional* positional: omit it to render one
    job script (single mode), supply it to render an ensemble.

    Parameters
    ----------
    description : str
        Parser description shown in ``--help``.
    supports_execute : bool
        Whether to add the ``--execute`` flag. Forward runs accept it (the
        first generated script is launched in-process); inverse runs may
        also accept it.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser.
    """
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.description = description
    parser.add_argument("--bucket", help="AWS S3 Bucket to upload output files to")
    parser.add_argument(
        "--bucket-prefix",
        help="AWS prefix (location in bucket) to add to product files",
        default="",
    )
    parser.add_argument(
        "--output-path",
        help="Base path to save all files to. Files will be saved in `f'{output_path}/{RGI_ID}/output/'`.",
        type=str,
        default=".",
    )
    parser.add_argument(
        "--data-path",
        help="Shared base directory for staged input data (reused across runs). "
        "Per-glacier input/staging go under <data-path>/<RGI_ID>/. Defaults to <output-path>.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--force-overwrite",
        help="Force downloading all files.",
        action="store_true",
        default=False,
    )
    parser.add_argument("--queue", type=str, default=None, help="Overrides queue in config file.")
    parser.add_argument("--ntasks", type=int, default=None, help="Numbers of cores.")
    parser.add_argument("--tasks", type=int, default=None, help="Cores per node.")
    parser.add_argument("--nodes", type=int, default=None, help="Overrides nodes in config file.")
    parser.add_argument("--walltime", type=str, default=None, help="Overrides walltime in config file.")
    parser.add_argument(
        "--resolution", type=_nullable_string, default=None, help="Override horizontal grid resolution."
    )
    parser.add_argument(
        "--stress-balance",
        type=_nullable_string,
        default=None,
        help="Override the [stress_balance].model selection (e.g. 'sia', 'blatter').",
    )
    parser.add_argument("--start", type=_nullable_string, default=None, help="Override the time.start selection.")
    parser.add_argument("--end", type=_nullable_string, default=None, help="Override the time.end selection.")
    parser.add_argument(
        "--init-start",
        type=_nullable_string,
        default=None,
        help="Override campaign.init_start, the start of the init leg.",
    )
    parser.add_argument(
        "--init-end",
        type=_nullable_string,
        default=None,
        help="Override campaign.init_end, the end of the init leg.",
    )
    parser.add_argument(
        "--posterior-file",
        type=_nullable_string,
        default=None,
        help="CSV file of posterior parameter distributions to sample from (ensemble mode only).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override the number of samples in the UQ file (ensemble mode only).",
    )
    parser.add_argument(
        "--regrid-file",
        type=_nullable_string,
        default=None,
        help="PISM state file to regrid input.regrid.vars from while bootstrapping "
        "(e.g. a spin-up state at another resolution). Overrides campaign.regrid_file.",
    )
    if supports_execute:
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Execute the first generated run script in-process. Ignored in ensemble mode or with --debug.",
        )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Debug or testing mode, do not write template, just the run command.",
    )
    parser.add_argument(
        "--pism-config-cdl",
        type=_nullable_string,
        default=None,
        help="Path to PISM CDL config file for option validation.",
    )
    parser.add_argument("RGI_ID", help="RGI ID.")
    parser.add_argument("CONFIG_FILE", help="CONFIG TOML.")
    parser.add_argument("TEMPLATE_FILE", help="TEMPLATE J2.")
    parser.add_argument(
        "UQ_FILE",
        nargs="?",
        default=None,
        type=_nullable_string,
        help="UQ TOML (optional). Supply to render an ensemble; omit for a single-glacier run.",
    )
    return parser


def _build_ensemble_df(
    df: pd.DataFrame,
    uq_file: Path,
    output_path: Path,
    posterior_file: str | Path | None,
    seed: int = 42,
    samples: int | None = None,
) -> pd.DataFrame:
    """
    Build the per-member DataFrame for an ensemble run.

    Samples the UQ specification, optionally folds in a posterior CSV, then
    cross-joins with the staged glacier DataFrame ``df`` and assigns a
    composite ``sample`` ID per row.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`pism_terra.glacier.stage.stage_glacier` (one row
        per staged ``boot``/``grid``/``climate`` tuple).
    uq_file : Path
        Path to the UQ TOML.
    output_path : Path
        Directory under which the realised sample CSV is persisted.
    posterior_file : str or Path or None
        Optional CSV of posterior parameter draws to override / extend the
        UQ samples with.
    seed : int, default 42
        Seed for sampling (and posterior row choice).
    samples : int or None, optional
        Number of ensemble members to draw; overrides the ``samples`` entry
        of the UQ file when given.

    Returns
    -------
    pandas.DataFrame
        Per-ensemble-member DataFrame with all columns from ``df`` plus the
        sampled UQ columns and a composite string ``sample`` column.
    """
    rng = np.random.default_rng(seed=seed)
    uq = load_uq(uq_file)
    uq.reject_linked("glacier")
    n_samples = samples if samples is not None else uq.samples

    uq_df = generate_samples(uq.to_flat(), n_samples=n_samples, method=uq.method, seed=seed)

    if posterior_file is not None:
        posterior_df = pd.read_csv(posterior_file).drop(columns=["Unnamed: 0", "exp_id"], errors="ignore")
        choice_indices = rng.choice(range(len(posterior_df)), n_samples)
        posterior_sampled_df = posterior_df.iloc[choice_indices].reset_index(drop=True)
        duplicate_cols = list(set(uq_df.columns) & set(posterior_sampled_df.columns) - {"sample"})
        if duplicate_cols:
            print(f"WARNING: posterior overrides UQ for columns: {sorted(duplicate_cols)}")
            uq_df = uq_df.drop(columns=duplicate_cols)
        uq_df = pd.concat([uq_df, posterior_sampled_df], axis=1)

    # Derived parameters follow whatever their base ended up as, so resolve
    # them after the posterior has had its say.
    overwritten = sorted(set(uq.derived) & set(uq_df.columns))
    if overwritten:
        print(f"WARNING: derived parameters override sampled/posterior columns: {overwritten}")
    uq_df = uq.apply_derived(uq_df)

    uq_df.rename(columns={"sample": "uq"}).to_csv(output_path / "uq.csv", index=False)

    if uq.mapping:
        uq_df = apply_choice_mapping(uq_df, df, uq.mapping)

    merged_df = df.merge(uq_df, how="cross", suffixes=("_df", "_uq"))
    merged_df["sample"] = merged_df["sample_df"].astype(str) + "_uq_" + merged_df["sample_uq"].astype(int).astype(str)
    merged_df = merged_df.drop(columns=["sample_df", "sample_uq"])
    return merged_df


def _run(*, kind: str) -> None:
    """
    Shared CLI body for forward and inverse runs.

    Parses arguments, stages inputs, optionally builds an ensemble, then
    renders one run script per member by calling ``_render_<kind>_run``.
    The two CLI entry points :func:`run_forward` and :func:`run_inverse` are
    one-line wrappers around this function.

    Parameters
    ----------
    kind : {"forward", "inverse"}
        Which run script template to render. Selects the per-row worker
        and decides whether to include ``inverse.file`` in the UQ dict.
    """
    if kind not in ("forward", "inverse"):
        raise ValueError(f"kind must be 'forward' or 'inverse', got {kind!r}")
    render = _render_forward_run if kind == "forward" else _render_inverse_run

    parser = _build_cli_parser(
        description=f"Stage RGI Glacier and render a {kind} run script (ensemble if UQ_FILE is given).",
        supports_execute=True,
    )
    options = parser.parse_args()
    force_overwrite = options.force_overwrite

    path = Path(options.output_path)
    data_path = options.data_path
    rgi_id = options.RGI_ID
    glacier_path = path / rgi_id

    # Staged input data goes to a shared ``data_path`` when given (so several
    # experiment output dirs can reuse one staged copy), otherwise under the
    # output path. Output always stays under ``path``.
    in_base = Path(data_path) if data_path is not None else path
    glacier_in_path = in_base / rgi_id
    input_path = glacier_in_path / "input"
    input_path.mkdir(parents=True, exist_ok=True)
    staging_path = glacier_in_path / "staging"
    staging_path.mkdir(parents=True, exist_ok=True)
    output_path = glacier_path / "output"
    output_path.mkdir(parents=True, exist_ok=True)

    # Keep a copy of every file that shaped this experiment next to its
    # outputs; the run uses the copies so the scripts point at the snapshot.
    config_path, template_path, uq_path = path / "config", path / "templates", path / "uq"
    config_file = snapshot_project_file(file_localizer(options.CONFIG_FILE, config_path), config_path)
    pism_config_cdl = (
        snapshot_project_file(file_localizer(options.pism_config_cdl, config_path), config_path)
        if options.pism_config_cdl
        else None
    )
    template_file = snapshot_project_file(file_localizer(options.TEMPLATE_FILE, template_path), template_path)
    uq_file = snapshot_project_file(file_localizer(options.UQ_FILE, uq_path), uq_path) if options.UQ_FILE else None

    start_cli = options.start
    end_cli = options.end

    cfg = load_config(config_file)
    # ``years`` is derived from the *effective* run span: CLI overrides win
    # over the config's [time] section. Local Timestamps stay distinct from
    # the CLI string overrides (``start_cli`` / ``end_cli``) below.
    start_ts = pd.Timestamp(start_cli or cfg.time.time_start)
    end_ts = pd.Timestamp(end_cli or cfg.time.time_end)
    years = campaign_years(start_ts, end_ts)
    campaign_config = cfg.campaign.as_params()
    campaign_config["years"] = years
    # Resolved once here (not per member): every ensemble member regrids from
    # the same state, and a missing file should fail before staging starts.
    regrid_file = _resolve_regrid_file(options.regrid_file or cfg.campaign.regrid_file, input_path)

    df = stage_glacier(
        campaign_config,
        rgi_id,
        path=input_path,
        staging_path=staging_path,
        force_overwrite=force_overwrite,
        # One copy of the project's RGI outlines for every glacier staged
        # under this data path, not one per glacier.
        rgi_cache_path=in_base,
    )
    place_observations(campaign_config, rgi_id, input_path, staging_path, glacier_path)

    if uq_file is not None:
        rows_df = _build_ensemble_df(df, uq_file, output_path, options.posterior_file, samples=options.samples)
        header = f"Generate Ensemble Runs for Glacier {rgi_id}"
    else:
        rows_df = df
        header = f"Generate Run for Glacier {rgi_id}"
    is_ensemble = uq_file is not None

    f = Figlet(font="standard")
    banner = f.renderText("pism-terra")
    print("=" * 120)
    print(banner)
    print("=" * 120)
    print(header)
    print("-" * 120)

    config_cli = {
        "resolution": options.resolution,
        "nodes": options.nodes,
        "ntasks": options.ntasks,
        "tasks": options.tasks,
        "queue": options.queue,
        "walltime": options.walltime,
        "stress_balance": options.stress_balance,
        "start": start_cli,
        "end": end_cli,
        "init_start": options.init_start,
        "init_end": options.init_end,
        # Bypasses the uq-override filter on purpose: ``input.regrid.*`` need
        # not be declared in the config's ['input'] table.
        "regrid_file": regrid_file,
    }

    for idx, row in rows_df.iterrows():
        if is_ensemble:
            # Drop the staged-glacier columns and the composite sample id;
            # whatever remains is a row of UQ overrides to forward to PISM.
            uq_overrides = row.drop(labels=list(df.columns) + ["sample"]).to_dict()
        else:
            uq_overrides = {}

        uq_overrides.update(
            {
                "input.file": row["boot_file"],
                "grid.file": row["grid_file"],
                "atmosphere.elevation_change.file": row["climate_file"],
                "atmosphere.given.file": row["climate_file"],
                "energy.bedrock_thermal.file": row["heatflux_file"],
                "surface.debm_simple.albedo_input.file": row["climate_file"],
                "surface.force_to_thickness.file": row["boot_file"],
            }
        )
        if kind == "inverse":
            uq_overrides["inverse.file"] = row["obs_file"]
        # The staged debris file carries the debris input rate; configs
        # without a [debris] section skip the override.
        debris_file = row["debris_file"] if "debris_file" in row else None
        # It also holds ``debris_thickness`` and ``ice_melt_scaling_factor``,
        # either of which the PDD and debm_simple models read to scale ice
        # melt under debris; each config's "none" placeholder picks one.
        if isinstance(debris_file, (str, Path)) and str(debris_file).strip():
            uq_overrides["debris.transport.input.file"] = debris_file
            for option in DEBRIS_SURFACE_FILE_OPTIONS:
                uq_overrides[option] = debris_file

        outline_file = row["outline_file"] if "outline_file" in row else None
        # Keep numeric sample ids as ints (``id_0``) but preserve string period
        # tags such as ``snap_1920_1949`` (``id_snap_1920_1949``).
        if is_ensemble or "sample" not in row:
            sample = row["sample"] if is_ensemble else idx
        else:
            try:
                sample = int(row["sample"])
            except (ValueError, TypeError):
                sample = row["sample"]
        render(
            rgi_id,
            config_file,
            template_file,
            outline_file,
            path=path,
            config_cli=config_cli,
            debug=options.debug,
            uq=uq_overrides,
            sample=sample,
            init_climate_file=row["init_climate_file"] if "init_climate_file" in row else None,
            pism_config_cdl=pism_config_cdl,
        )

    # ``--execute`` only fires the *first* generated script. Use it for the
    # single-glacier mode; ignore it for ensembles (would only run member 0).
    if not is_ensemble and getattr(options, "execute", False) and not options.debug:
        find_first_and_execute(path / rgi_id)

    if options.bucket:
        prefix = f"{options.bucket_prefix}/{rgi_id}" if options.bucket_prefix else rgi_id
        local_to_s3(glacier_path, bucket=options.bucket, prefix=prefix)


def run_forward() -> None:
    """
    CLI entry point for forward runs (single or ensemble).

    Behaves as a single-glacier run when no ``UQ_FILE`` positional is
    supplied, and as a UQ ensemble when one is. The argument schema and
    output layout are otherwise identical.
    """
    _run(kind="forward")


def run_inverse() -> None:
    """
    CLI entry point for inverse runs (single or ensemble).

    Behaves as a single-glacier inverse run when no ``UQ_FILE`` positional
    is supplied, and as a UQ ensemble when one is. The per-row UQ dict
    additionally maps ``inverse.file`` to the staged observation file.
    """
    _run(kind="inverse")


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    run_forward()
