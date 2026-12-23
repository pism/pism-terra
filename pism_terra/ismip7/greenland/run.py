# Copyright (C) 2025, 2026 Andy Aschwanden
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
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pyfiglet import Figlet

from pism_terra.aws import local_to_s3
from pism_terra.config import PASS_THROUGH_SECTIONS, JobConfig, load_config, load_uq
from pism_terra.download import file_localizer
from pism_terra.glacier.run import snapshot_project_file
from pism_terra.inversion import forward_leg_from_inversion
from pism_terra.ismip7.experiments import resolve_counter
from pism_terra.ismip7.greenland.observations import prepare_observations
from pism_terra.ismip7.greenland.stage import (
    place_dh_observations,
    place_outline,
    retreat_disabled,
    stage,
)
from pism_terra.ismip7.naming import (
    UQ_SEPARATOR,
    ISMIP7Names,
    member_ids,
    split_sample_id,
)
from pism_terra.ismip7.ppe_table import (  # noqa: F401  # re-exported
    MEMBER_ID_COLUMNS,
    MEMBERS_CSV,
)
from pism_terra.sampling import generate_samples
from pism_terra.structure import ensure_local_structure
from pism_terra.workflow import (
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


# Upper bound on Dask workers for the per-basin post-processing step. The run's
# ``ntasks`` sizes the PISM *MPI* decomposition (40+ on Chinook); handing that
# straight to Dask spawns one worker process per task, and each nanny needs
# several file descriptors, so a large run dies with
# ``OSError: [Errno 24] Too many open files`` before any work starts. The
# post-processing is a per-basin clip + field sum, so a handful of workers is
# plenty regardless of how wide the PISM run was.
#: PISM options of the prescribed front retreat, left out of a leg that has no mask.
RETREAT_OPTIONS = ("geometry.front_retreat.prescribed.file", "geometry.front_retreat.prescribed.periodic")


def without_unset_retreat(options: dict) -> dict:
    """
    Drop the prescribed-retreat options when no retreat mask is set.

    ``campaign.retreat_file = "none"`` stages no mask and leaves the file
    option at ``"none"``. PISM turns the prescribed retreat off only when the
    option is empty, its default, and would try to open a file called
    ``none``, so the options are left out of the command instead.

    Parameters
    ----------
    options : dict
        PISM options of one leg.

    Returns
    -------
    dict
        ``options`` itself when a mask is set, otherwise a copy without the
        :data:`RETREAT_OPTIONS`.
    """
    if RETREAT_OPTIONS[0] not in options or not retreat_disabled(str(options[RETREAT_OPTIONS[0]])):
        return options
    return {key: value for key, value in options.items() if key not in RETREAT_OPTIONS}


def _base_run_dict(cfg) -> dict:
    """
    Merge the config sections shared by every forward PISM invocation.

    Every leg gets the same ``[bed_deformation]`` model. The init leg used to
    omit it, but the main legs *restart* from the init state and the
    Lingle-Clark model reads its ``viscous_bed_displacement`` /
    ``elastic_bed_displacement`` from the restart file rather than
    bootstrapping them, so an init state written without the model cannot be
    continued with it ("Can't find 'viscous_bed_displacement'").

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration.

    Returns
    -------
    dict
        Dotted PISM flags for one forward run, including the
        ``[solver.forward]`` PETSc/blatter knobs.
    """
    run: dict = {}
    for section in PASS_THROUGH_SECTIONS:
        run.update(getattr(cfg, section))
    run.update(cfg.atmosphere.selected())
    run.update(cfg.bed_deformation.selected())
    run.update(cfg.energy.selected())
    run.update(cfg.ocean.selected())
    run.update(cfg.frontal_melt.selected())
    run.update(cfg.grid.as_params())
    run.update(cfg.hydrology.selected())
    run.update(cfg.run_info.as_params())
    run.update(cfg.surface.selected())
    run.update(cfg.stress_balance.selected())
    run.update(cfg.time.as_params())
    # PETSc / blatter solver knobs from [solver.forward]. Matches what the
    # inverse runner does for the prior pism call; see also pism_terra.glacier.run.
    run.update(cfg.solver.get("forward", {}))
    return run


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


def _build_init_leg(
    cfg,
    *,
    init_start: str,
    init_end: str,
    init_surface_model: str | None = None,
    resolution: str,
    name_options_init: str,
    overrides: Mapping[str, object],
    state_path: Path,
    scalar_path: Path,
    spatial_path: Path,
    pism_config_cdl: str | Path | None,
) -> tuple[str, Path, str]:
    """
    Build the short init/prior leg shared by the forward and inverse chains.

    A bootstrap run (staged regrid of ``litho_temp,enthalpy,age,tillwat``)
    spanning ``campaign.init_start``..``campaign.init_end`` with flat output
    names carrying the init range. The follow-on legs restart from the
    returned state file.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration (CLI mutations such as ``--stress-balance``
        must already be applied).
    init_start, init_end : str
        Time bounds of the init leg as ``YYYY-MM-DD``.
    init_surface_model : str or None, optional
        Key of ``cfg.surface.options`` selecting a surface model for this
        leg only, from ``campaign.init_surface_model`` (e.g. an
        ``ismip7_forcing`` table adding force-to-thickness nudging). When
        ``None`` the init leg keeps the main leg's surface model.
    resolution : str
        Grid resolution tag (e.g. ``"900m"``), for filenames.
    name_options_init : str
        Filename stem chunk for the init products (``id_<sample>`` or the
        descriptive fallback; no experiment id — the init leg is never an
        ISMIP7 product).
    overrides : Mapping[str, object]
        UQ / staged-file overrides (dotted PISM flags). Filtered against
        the init dict's keys before being applied.
    state_path, scalar_path, spatial_path : pathlib.Path
        Output directories (see :func:`ensure_local_structure`).
    pism_config_cdl : str or pathlib.Path or None
        Optional PISM CDL master config for option validation.

    Returns
    -------
    tuple of (str, pathlib.Path, str)
        ``(run_init_str, state_init, init_tag)`` — the rendered command
        line, the absolute state-file path the next leg restarts from, and
        the ``g<res>_<opts>_<start>_<end>`` filename tag (used e.g. for the
        inversion output).

    Raises
    ------
    ValueError
        If ``init_surface_model`` names no ``[surface.options.*]`` table.
    """
    run_init = _base_run_dict(cfg)
    run_init.pop("time.start", None)
    run_init.pop("time.end", None)
    run_init.update({"time.start": init_start, "time.end": init_end})

    if init_surface_model is not None:
        if init_surface_model not in cfg.surface.options:
            raise ValueError(
                f"campaign.init_surface_model = {init_surface_model!r} names no [surface.options.*] "
                f"table in the config; available: {sorted(cfg.surface.options)}"
            )
        # Swap the main leg's surface model for this leg only: drop the
        # selected model's options wholesale, then lay down the init model's.
        # File-path placeholders ("none") are resolved by the staged-file /
        # UQ overrides below — they are filtered against the *swapped* key
        # set, so e.g. surface.force_to_thickness.file survives here even
        # though the forward legs drop it.
        for option in cfg.surface.selected():
            run_init.pop(option, None)
        run_init.update(cfg.surface.options[init_surface_model])

    init_overrides, _ = filter_overrides_by_config(dict(overrides), run_init.keys())
    run_init.update(init_overrides)

    # A spin-up rarely needs the fields as often as the run of interest.
    if cfg.campaign.init_spatial_times is not None:
        run_init["output.spatial.times"] = cfg.campaign.init_spatial_times

    init_tag = f"g{resolution}_{name_options_init}_{init_start}_{init_end}"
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

    return dict2str(sort_dict_by_key(without_unset_retreat(run_init))), state_init, init_tag


def is_ismip7_run(cfg) -> bool:
    """
    Whether this run writes ISMIP7-named output.

    A config can drive PISM through this module without being an ISMIP7
    submission -- a plain OCX run, say -- in which case it has no ``set_id``
    to derive member ids from and nothing to record in the member table.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration.

    Returns
    -------
    bool
        ``True`` when ``output.ISMIP`` is on and a set is declared.
    """
    flag = str(cfg.reporting.get("output.ISMIP", "no")).strip().strip("\"'").lower()
    return flag in ("yes", "true", "1") and bool(cfg.run_info.set_id)


def ismip7_identity(cfg, sample: int | str | None, run_index: int | None = None) -> dict[str, object]:
    """
    Resolve the ISMIP7 member ids for one run.

    The forcing and the parameter draw arrive composed in one ``sample`` id
    and mean different things: the forcing is the ``ESM_id`` field, the draw
    picks ``ISM_member_id``. ``set_counter`` is a third number again -- it
    counts runs, and one draw is run under every ESM and scenario.

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration.
    sample : int or str or None
        Ensemble sample id, composite (``"CESM2-WACCM_uq_3"``) or plain.
    run_index : int or None, optional
        0-based position of this run within the invocation.

    Returns
    -------
    dict
        ``set_counter``, ``ism_member_id``, ``forcing_member_id``,
        ``esm_id``, ``experiment_id``, ``set_id`` and ``uq_draw``.
    """
    gcms = cfg.campaign.as_params().get("gcms") or []
    if sample is None:
        esm_id, draw = (gcms[0] if gcms else "none"), None
    else:
        esm_id, draw = split_sample_id(sample)
    member_index = draw if draw is not None else (gcms.index(esm_id) if esm_id in gcms else 0)
    counter_index = None
    if run_index is not None:
        counter_index = int(cfg.campaign.set_counter_start) - 1 + int(run_index)
    set_id = str(cfg.run_info.set_id)
    set_counter, ism_member, forcing_member = member_ids(set_id, member_index, counter_index)
    # A Core counter names itself.
    if cfg.run_info.counter:
        set_counter = str(cfg.run_info.counter)
    return {
        "set_counter": set_counter,
        "ism_member_id": ism_member,
        "forcing_member_id": forcing_member,
        "esm_id": esm_id,
        "experiment_id": str(cfg.run_info.experiment) if cfg.run_info.experiment else "",
        "set_id": set_id,
        "uq_draw": draw,
    }


def record_member(output_path: Path | str, identity: dict, parameters: Mapping[str, object]) -> Path:
    """
    Append one run to the set's member table, keyed by ``set_counter``.

    Accumulates rather than overwrites: an ISMIP7 set is submitted as several
    invocations -- one per scenario -- and the table describes the whole set.
    A ``set_counter`` seen again replaces its earlier row, so re-rendering a
    scenario does not duplicate it.

    Parameters
    ----------
    output_path : Path or str
        Directory to write :data:`MEMBERS_CSV` into.
    identity : dict
        Output of :func:`ismip7_identity`.
    parameters : Mapping
        The sampled parameter values for this run, without the staged file
        paths.

    Returns
    -------
    pathlib.Path
        The written table.
    """
    path = Path(output_path) / MEMBERS_CSV
    row = {**identity, **{k: v for k, v in dict(parameters).items() if k != "sample"}}
    frame = pd.DataFrame([row])
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(subset=["set_counter"], keep="last")
    ordered = [c for c in MEMBER_ID_COLUMNS if c in frame.columns]
    frame = frame[ordered + sorted(c for c in frame.columns if c not in ordered)]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values("set_counter").to_csv(path, index=False)
    return path


def _build_forward_legs(
    cfg,
    run_hist: dict,
    *,
    start: str,
    end: str,
    resolution: str,
    name_options: str,
    sample: int | str | None,
    output_path: Path,
    state_path: Path,
    spatial_path: Path,
    scalar_path: Path,
    outline_file: str,
    config_cli: dict,
    proj_overrides: Mapping[str, object] | None,
    pism_config_cdl: str | Path | None,
    run_index: int | None = None,
    init_leg: tuple[str, Path] | None = None,
) -> dict[str, str | list[str]]:
    """
    Build the forward leg command line(s) and post-processing strings.

    Owns the single-leg vs counter-driven two-leg (historical ->
    projection) split — a counter whose ``single_forward_leg`` is set (OCX)
    takes the single-leg path while keeping its ISMIP7 identity — plus
    ISMIP7 submission naming and product-leg gating,
    and the generation of the checker / scalar-splitter / per-basin
    post-processing commands. Shared by the forward renderer (where
    ``run_hist`` is the bootstrap run) and the inverse renderer (where
    ``run_hist`` restarts from the init leg's state with the inverted
    ``tauc`` regridded in).

    Parameters
    ----------
    cfg : PismConfig
        Loaded configuration (consulted for counter, pathway, run_info
        and campaign fields).
    run_hist : dict
        Fully-populated run dict for the first forward leg. Mutated in
        place: ``time.end``, ``run_info.experiment`` and the ``output.*``
        files are (re)set here.
    start, end : str
        Time bounds (``YYYY-MM-DD``) of the forward span. ``end`` is used
        verbatim for single-leg runs — including OCX (C011), whose counter
        sets ``single_forward_leg``; every other counter-driven historical
        leg stops at 2015-01-01 and its projection leg runs to ``end``.
    resolution : str
        Grid resolution tag (e.g. ``"900m"``), for filenames.
    name_options : str
        Filename stem chunk (``id_<sample>_<experiment>`` or the
        descriptive fallback).
    sample : int or str or None
        Ensemble member identifier (GCM name for ISMIP7 staging).
    output_path, state_path, spatial_path, scalar_path : pathlib.Path
        Output directories (see :func:`ensure_local_structure`).
    outline_file : str
        Resolved basin outline path or the literal ``"none"``.
    config_cli : dict
        CLI overrides; consulted for the post-processing ``--ntasks`` clamp.
    proj_overrides : Mapping or None
        Projection-epoch file overrides applied to the projection leg only.
    pism_config_cdl : str or pathlib.Path or None
        Optional PISM CDL master config for option validation.
    run_index : int or None, optional
        0-based position of this run within the invocation. Offset by
        ``campaign.set_counter_start`` it becomes ``set_counter``, which the
        protocol increments per *run* rather than per member.
    init_leg : tuple of (str, pathlib.Path) or None, optional
        Start date and spatial file of the init leg in front of these legs.
        It is then reduced to regions like they are, and the joined record
        starts with it.

    Returns
    -------
    dict of str to str
        Template context: ``run_hist_str``, ``run_proj_str``,
        ``post_process_str``, ``ism_checker_str``, ``post_scalar_str``.
    """
    # A counter drives the full ISMIP7 two-leg protocol (historical -> 2015 ->
    # projection end). Without a counter the config describes a *single* forcing
    # leg named by ``campaign.pathway`` that must span the TOML
    # ``time.start``..``time.end`` verbatim and be emitted into the matching
    # template slot (``run_hist_str`` for a historical pathway, ``run_proj_str``
    # for a projection pathway).
    counter = cfg.run_info.counter
    spec = resolve_counter(counter) if counter else None
    pathway = (cfg.campaign.pathway or "").strip().lower()
    # A CORE counter says for itself whether it splits: OCX (C011) is
    # counter-driven but has no 2015 split, because its reanalysis forcing is
    # one unbroken record. Without a counter the campaign says -- the PPE and
    # ESM sets run the protocol's two legs but have no counter to resolve, and
    # a single leg would hand a 2015-2300 forcing file to a run starting in
    # 1985.
    single_leg = not cfg.campaign.two_leg if spec is None else spec.single_forward_leg
    single_is_historical = pathway in ("", "historical")

    run_hist.pop("time.end", None)
    # Single-leg runs respect the config end; the counter-driven historical leg
    # always stops at the ISMIP7 historical/projection split (2015-01-01).
    run_hist.update({"time.end": end if single_leg else "2015-01-01"})
    # Match InfoConfig._quote()'s output shape so both hist and proj write
    # ``run_info.experiment`` the same way (see run_proj below).
    # A counter-driven single leg carries the counter's ``experiment_id``
    # (``"OCX"``), not the pathway its forcing was staged under.
    if single_leg and spec is not None:
        hist_experiment = spec.experiment_id
    elif single_leg and not single_is_historical:
        hist_experiment = pathway
    else:
        hist_experiment = "historical"
    run_hist.update({"run_info.experiment": f'"{hist_experiment}"'})

    # ISMIP7 submission naming (conventions doc section 8): when output.ISMIP is
    # set, write the spatial/scalar outputs into the
    # <domain>/<source>/<ism>/<set>/<set_counter>/ tree with conforming names.
    # PISM expands the {var} placeholder, so the spatial output is already one
    # conforming file per variable. The scalar time series stays a single file
    # (its per-variable split is deferred to post-processing). The state/restart
    # file is not an ISMIP7 product, so it stays in state/.
    #
    # The forward call splits into an ``hist`` PISM invocation and a follow-on
    # ``proj`` invocation; each needs its own conforming filenames because the
    # ``experiment_id`` and ``time_range`` differ. Precompute the parts that
    # only depend on the ensemble member (gcm / ism member / set counter) and
    # then generate the two file triples via ``_output_files``.
    # ISMIP7 Core Experiment counter (e.g. "C003"), if this run is counter-driven.
    # It fixes the ISMIP7 ``set_counter`` and selects which of the two forward legs
    # is the submission product (the other leg gets flat filenames). ``None`` keeps
    # the legacy behavior: both legs use ISMIP7 names when ``output.ISMIP`` is set.
    product_leg: str | None = None
    if spec is not None:
        product_leg = spec.product_leg

    use_ismip = str(run_hist.get("output.ISMIP", "no")).strip().strip("\"'").lower() in ("yes", "true", "1")
    ismip7_ctx: dict | None = None
    if use_ismip:
        ri = cfg.run_info
        missing = [a for a in ("domain", "group", "ism", "set_id", "experiment") if not getattr(ri, a)]
        if missing:
            raise SystemExit(f"output.ISMIP requires run_info fields: {', '.join(f'run_info.{m}' for m in missing)}")
        identity = ismip7_identity(cfg, sample, run_index)
        esm_id = str(identity["esm_id"])
        set_counter = str(identity["set_counter"])
        ism_member = str(identity["ism_member_id"])
        forcing_member = str(identity["forcing_member_id"])
        ismip7_ctx = {
            "domain_id": str(ri.domain),
            "source_id": str(ri.group),
            "ism_id": str(ri.ism),
            "ism_member_id": ism_member,
            "esm_id": esm_id,
            "forcing_member_id": forcing_member,
            "set_id": str(ri.set_id),
            "set_counter": set_counter,
        }

    # Per-region output, for every kind of run. It stays out of the submission
    # directory: everything under that is checked for ISMIP7 conformance, and
    # a per-region file is not a submission product. It sits beside scalar/,
    # i.e. under output/<counter>/ for a counter-driven run, because the init
    # leg's files are named after the forcing GCM, which counters share.
    regions_path = scalar_path.resolve().parent / "regions"

    def _region_file(spatial: Path) -> Path:
        """
        Name the per-region file of a combined spatial file.

        Parameters
        ----------
        spatial : pathlib.Path
            A leg's ``spatial_<tag>.nc``.

        Returns
        -------
        pathlib.Path
            The file the post-processing step writes for it.
        """
        return regions_path / f"region_{spatial.name.removeprefix('spatial_')}"

    def _output_files(
        experiment_id: str, start_str: str, end_str: str, *, ismip7: bool
    ) -> tuple[Path, Path, Path, Path]:
        """
        Build the (state, spatial, scalar, basin) file tuple for one PISM invocation.

        Uses ISMIP7-conforming names under ``<domain>/<source>/…`` when
        ``output.ISMIP`` is enabled; falls back to the flat
        ``g<res>_<opts>_<start>_<end>`` layout under the usual ``scalar/`` /
        ``spatial/`` / ``state/`` subdirectories otherwise. The state file
        always stays in ``state/`` (not an ISMIP7 product).

        Parameters
        ----------
        experiment_id : str
            ISMIP7 experiment identifier (e.g. ``"historical"`` or
            ``"ssp370"``). Only used when ``output.ISMIP`` is enabled; feeds
            into both the directory tree and the encoded filename stem.
        start_str : str
            Start of the simulated interval as ``YYYY-MM-DD``. Contributes
            the leading year of the ``time_range`` in the ISMIP7 stem, and
            appears verbatim in the flat-layout fallback filename.
        end_str : str
            End of the simulated interval as ``YYYY-MM-DD``. Contributes
            the trailing year of ``time_range`` (with a ``-1`` correction
            when the timestamp lands exactly on Jan 1 so the range reads
            inclusive on the source-year side).
        ismip7 : bool
            Whether *this* leg is the ISMIP7 submission product. When ``False``
            (or ``output.ISMIP`` is off) the flat ``spatial_``/``scalar_`` layout
            is used even if ``ismip7_ctx`` is populated, so the non-product leg of
            a counter-driven run does not land in the submission tree.

        Returns
        -------
        tuple of pathlib.Path
            ``(state, spatial, scalar, basin)`` — absolute paths for PISM's
            ``output.file``, ``output.spatial.file``, ``output.scalar.file``,
            and the per-region file the post-processing step writes for this
            leg, ``regions/region_<tag>.nc``.
            The ISMIP7-tree ``spatial`` carries a ``{var}`` placeholder that
            PISM fills in per variable (one conforming file per variable); the
            flat ``spatial`` is a single combined file so it can be fed to
            ``pism-ismip7-greenland-postprocess`` as one input.
        """
        tag = f"g{resolution}_{name_options}_{start_str}_{end_str}"
        state = state_path / Path(f"state_{tag}.nc")
        if ismip7_ctx is None or not ismip7:
            spatial = spatial_path / Path(f"spatial_g{resolution}_{name_options}_{start_str}_{end_str}.nc")
            scalar = scalar_path / Path(f"scalar_g{resolution}_{name_options}_{start_str}_{end_str}.nc")
            basin = _region_file(spatial)
            return state, spatial, scalar, basin
        end_ts = pd.Timestamp(end_str)
        last_year = end_ts.year - 1 if (end_ts.month == 1 and end_ts.day == 1) else end_ts.year
        time_range = f"{pd.Timestamp(start_str).year}-{last_year}"
        names = ISMIP7Names(experiment_id=experiment_id, time_range=time_range, **ismip7_ctx)
        ismip7_dir = names.directory(output_path)
        ismip7_dir.mkdir(parents=True, exist_ok=True)
        spatial = ismip7_dir / names.filename("{var}")
        scalar = ismip7_dir / f"scalar_{names.stem()}.nc"
        basin = regions_path / f"region_{names.stem()}.nc"
        return state, spatial, scalar, basin

    # Which leg is the ISMIP7 submission product: for a counter-driven run only the
    # designated leg gets ISMIP7 names (the other is an internal continuation with
    # flat names); legacy runs (product_leg is None) keep both legs on ISMIP7 names.
    hist_ismip7 = product_leg in (None, "historical")
    proj_ismip7 = product_leg in (None, "projection")

    # (spatial, region) file of every leg, in the order they run; the
    # per-region post-processing below is built from it.
    legs: list[tuple[Path, Path]] = []
    if init_leg is not None:
        legs.append((init_leg[1], _region_file(init_leg[1])))

    if single_leg:
        # --- Single-pathway run (no ISMIP7 counter) ---
        # Emit exactly one PISM invocation, spanning the config's
        # time.start..time.end, into the template slot that matches
        # campaign.pathway. ``run_hist`` already carries the common sections,
        # bootstrap, and (historical) forcing overrides applied above.
        experiment_id = spec.experiment_id if spec is not None else ("historical" if single_is_historical else pathway)
        proj_experiment = experiment_id
        run_projection = False
        state_one, spatial_one, scalar_one, basin_one = _output_files(experiment_id, start, end, ismip7=True)
        run_one = run_hist
        run_one.update(
            {
                "output.file": state_one.resolve(),
                "output.spatial.file": spatial_one.resolve(),
                "output.scalar.file": scalar_one.resolve(),
            }
        )
        add_profile_option(run_one, cfg.campaign.profile)
        # A projection pathway swaps the historical forcing (applied via ``uq``)
        # for the projection-epoch files ``_run`` passes on ``proj_overrides``.
        if not single_is_historical and proj_overrides:
            proj_clean = {k: v for k, v in dict(proj_overrides).items() if k != "sample"}
            proj_clean, proj_skipped = filter_overrides_by_config(proj_clean, run_one.keys())
            if proj_skipped:
                print(f"Skipping proj overrides not in config: {proj_skipped}")
            run_one.update(proj_clean)
        if pism_config_cdl is not None:
            validate_pism_options(run_one, pism_config_cdl)
        one_str = dict2str(sort_dict_by_key(without_unset_retreat(run_one)))
        # Route to the matching slot; the other stays empty so the template omits it.
        run_hist_str = one_str if single_is_historical else ""
        run_proj_str = "" if single_is_historical else one_str
        # The single leg is the product; expose its scalar under the name the
        # post-processing block below expects (scalar_hist, gated by hist_ismip7).
        scalar_hist = scalar_one
        scalar_proj = None
        legs.append((spatial_one, basin_one))
        last_leg = (experiment_id, True)
    else:
        # --- Counter-driven ISMIP7 two-leg run (historical -> projection) ---
        # Historical experiments (C001/C002) are historical-only: skip the projection
        # continuation (and its forcing) entirely (product_leg == "historical").
        run_projection = product_leg != "historical"
        state_hist, spatial_hist, scalar_hist, basin_hist = _output_files(
            "historical", start, "2015-01-01", ismip7=hist_ismip7
        )
        legs.append((spatial_hist, basin_hist))
        last_leg = ("historical", hist_ismip7)
        proj_experiment = str(cfg.run_info.experiment) if cfg.run_info.experiment else "none"

        run_hist.update(
            {
                "output.file": state_hist.resolve(),
                "output.spatial.file": spatial_hist.resolve(),
                "output.scalar.file": scalar_hist.resolve(),
            }
        )
        add_profile_option(run_hist, cfg.campaign.profile)

        if pism_config_cdl is not None:
            validate_pism_options(run_hist, pism_config_cdl)

        run_hist_str = dict2str(sort_dict_by_key(without_unset_retreat(run_hist)))

        # Projection continuation leg. Skipped entirely for historical-only
        # experiments (C001/C002), whose projection forcing is neither staged nor run;
        # ``run_proj_str`` stays empty so the template omits the projection invocation.
        run_proj_str = ""
        scalar_proj = None
        if run_projection:
            # Projection end comes from the config (time.end), which the counter
            # resolver sets to January 1 after the Core Experiment's proj_end_year
            # (2100 or 2300), the last year of the forcing.
            state_proj, spatial_proj, scalar_proj, basin_proj = _output_files(
                proj_experiment, "2015-01-01", end, ismip7=proj_ismip7
            )
            legs.append((spatial_proj, basin_proj))
            last_leg = (proj_experiment, proj_ismip7)

            run_proj = run_hist.copy()
            # Restore run_info.experiment to the projection value (run_hist has it
            # forced to "historical"); the rest of run_info survives the copy.
            # ``InfoConfig.as_params()`` deliberately drops the ISMIP7 naming-only
            # fields (domain / set / ism / experiment) so they don't leak into the
            # PISM command; we want ``run_info.experiment`` to survive, so bypass
            # the filter with a direct assignment, quoted the same way as_params()
            # would if it emitted the field.
            run_proj.update(cfg.run_info.as_params())
            if cfg.run_info.experiment:
                run_proj["run_info.experiment"] = f'"{cfg.run_info.experiment}"'
            run_proj.update({"input.file": state_hist.resolve()})
            run_proj.pop("time.start", None)
            run_proj.update({"time.start": "2015-01-01"})
            run_proj.pop("time.end", None)
            run_proj.update({"time.end": end})
            run_proj.pop("input.bootstrap", None)
            run_proj.pop("input.regrid.file", None)
            run_proj.pop("input.regrid.vars", None)
            run_proj.update(
                {
                    "output.file": state_proj.resolve(),
                    "output.spatial.file": spatial_proj.resolve(),
                    "output.scalar.file": scalar_proj.resolve(),
                }
            )
            add_profile_option(run_proj, cfg.campaign.profile)
            # Projection-epoch file paths supplied by ``_run()`` (climate / ocean
            # / gradient) — filtered against ``run_proj`` so a mis-typed key from
            # the caller doesn't silently vanish.
            if proj_overrides:
                proj_clean = {k: v for k, v in dict(proj_overrides).items() if k != "sample"}
                proj_clean, proj_skipped = filter_overrides_by_config(proj_clean, run_proj.keys())
                if proj_skipped:
                    print(f"Skipping proj overrides not in config: {proj_skipped}")
                run_proj.update(proj_clean)
            run_proj_str = dict2str(sort_dict_by_key(without_unset_retreat(run_proj)))

    # Point the compliance checker at this run's actual ISMIP7 submission
    # directory (output/<domain>/<source>/<ism>/<set>/<set_counter>/) rather than a
    # hardcoded path. The directory depends only on the ismip7_ctx identity fields
    # (experiment_id/time_range don't affect it), and both forward legs write into
    # it. When ISMIP7 naming is off there is no submission tree, so leave it empty.
    submission_dir: Path | None = None
    if ismip7_ctx is not None:
        submission_dir = ISMIP7Names(experiment_id=proj_experiment, time_range="", **ismip7_ctx).directory(
            output_path.resolve()
        )
        ism_checker_str = f"ismip7-compliance-checker --source-path {submission_dir}/ --variable-list ismip7"
        # Split each ISMIP7 product scalar file into per-variable diagnostics via
        # the packaged post-processing script. The product leg's scalar is used:
        # scalar_hist for historical experiments (C001/C002), scalar_proj for the
        # projection experiments; a legacy non-counter run treats both legs as
        # products (hist_ismip7 and proj_ismip7 both True) and post-processes both.
        post_script = Path(__file__).resolve().parents[2] / "data" / "postprocess_ismip7_scalar.sh"
        post_scalars = []
        if hist_ismip7:
            post_scalars.append(scalar_hist)
        if run_projection and proj_ismip7 and scalar_proj is not None:
            post_scalars.append(scalar_proj)
        post_scalar_str = "\n".join(f"bash {post_script} {s.resolve()}" for s in post_scalars)
    else:
        ism_checker_str = ""
        post_scalar_str = ""

    # Reduce every leg to regions, then join the legs into one record spanning
    # the whole run, from the start of the first leg to the end of the last.
    post_process_str = ""
    if outline_file != "none":
        span_start = init_leg[0] if init_leg is not None else start
        span_end = end if single_leg or run_projection else "2015-01-01"
        joined = _output_files(last_leg[0], span_start, span_end, ismip7=last_leg[1])[3]
        post_process_str = _region_commands(
            legs,
            joined,
            outline_file,
            submission_dir=submission_dir,
            options=f"--dim-name region --total-name GIS_GIS{postprocess_ntasks(config_cli)}",
        )

    return {
        "run_hist_str": run_hist_str,
        "run_proj_str": run_proj_str,
        "post_process_str": post_process_str,
        "ism_checker_str": ism_checker_str,
        "post_scalar_str": post_scalar_str,
        "output_dirs": run_directories(output_path),
    }


def _region_commands(
    legs: list[tuple[Path, Path]],
    joined: Path,
    outline_file: str,
    *,
    submission_dir: Path | None,
    options: str,
) -> str:
    """
    Build the commands that reduce a run to regions, one line per command.

    One reduction per leg, then ``pism-postprocess-join`` when there is more
    than one leg. The submitted legs of an ISMIP7 run come first and take one
    command together: their ``output.spatial.file`` is a ``{var}`` pattern
    PISM expands into one file per variable, so there is no file to name and
    the flux step walks the submission directory instead.

    Parameters
    ----------
    legs : list of (pathlib.Path, pathlib.Path)
        Spatial file and per-region file of every leg.
    joined : pathlib.Path
        File the joined record is written to.
    outline_file : str
        Outlines to reduce over.
    submission_dir : pathlib.Path or None
        The run's ISMIP7 submission directory; ``None`` without ISMIP7 naming.
    options : str
        Options shared by the reductions.

    Returns
    -------
    str
        The commands, newline-separated.
    """
    commands = []
    if submission_dir is not None:
        commands.append(f"pism-ismip7-postprocess-flux {submission_dir} {joined.parent} {outline_file} {options}")
    for spatial, region in legs:
        if "{var}" in spatial.name:
            continue
        if submission_dir is not None:
            commands.append(
                f"pism-ismip7-postprocess-flux {spatial.resolve()} {region.parent} {outline_file} {options}"
            )
        else:
            commands.append(f"pism-postprocess-scalar {spatial.resolve()} {region.resolve()} {outline_file} {options}")
    if len(legs) > 1:
        files = " ".join(str(region.resolve()) for _, region in legs)
        commands.append(f"pism-postprocess-join {joined.resolve()} {files}")
    return "\n".join(commands)


def run_directories(output_path: Path | str) -> list[str]:
    """
    List the directories a run writes into, for the script to create itself.

    The generator creates every output directory as it names the files --
    the per-leg ``state``, ``scalar`` and ``spatial`` directories, the ISMIP7
    submission tree, the profile directory -- but a run staged through S3
    arrives without them: a bucket keeps no empty directories, and PISM does
    not create the directory of a file it opens for writing. The rendered
    script therefore carries a ``mkdir -p`` of everything that exists under
    the output tree at render time, plus the log directory beside it.

    Parameters
    ----------
    output_path : Path or str
        The run's ``output/`` directory.

    Returns
    -------
    list of str
        Absolute directories, sorted; ``mkdir -p`` on an existing one is a no-op.
    """
    root = Path(output_path).resolve()
    dirs = {root} | {p.resolve() for p in root.rglob("*") if p.is_dir()}
    logs = root.parent / "logs"
    if logs.is_dir():
        dirs.add(logs.resolve())
    return [str(d) for d in sorted(dirs)]


def _render_forward_run(
    config_file: str | Path,
    template_file: Path | str,
    outline_file: Path | str | None,
    paths: dict[str, Path],
    config_cli: dict | None = None,
    debug: bool = False,
    *,
    uq: Mapping[str, object] | pd.Series | None = None,
    sample: int | str | None = None,
    pism_config_cdl: str | Path | None = None,
    proj_overrides: Mapping[str, object] | None = None,
    run_index: int | None = None,
):
    """
    Configure and generate a PISM forward job script for ISMIP7 Greenland (ensemble-ready).

    Reads a TOML configuration, merges optional ensemble overrides (``uq``),
    renders a submission script from a Jinja2 template, and writes both the
    script and a companion TOML describing the resolved run parameters. Also
    emits a command-line string of PISM flags derived from the config and
    overrides.

    When the campaign config defines ``init_start``/``init_end``, a short
    init/prior leg (``run_init_str``) is rendered first — the same leg 1 the
    inverse workflow uses — and the forward leg(s) restart from its state
    file instead of bootstrapping. ``campaign.init_surface_model`` optionally
    swaps the surface model for that leg only (e.g. ``ismip7_forcing``, which
    adds force-to-thickness nudging toward the boot geometry). Without the
    init bounds the forward leg bootstraps directly, as before.

    Parameters
    ----------
    config_file : str or pathlib.Path
        Path to the PISM configuration TOML (contains ``run``, ``grid``,
        ``time``, ``surface``, ``energy``, ``stress_balance``, etc.).
    template_file : str or pathlib.Path
        Path to a Jinja2 submission template (e.g., SLURM/LSF script). The
        context is populated from validated ``RunConfig`` and ``JobConfig``.
    outline_file : str or pathlib.Path or None
        Path to a geopandas file with the basin outline used by
        post-processing. Pass ``None`` to record it as the literal string
        ``"none"``.
    paths : dict[str, pathlib.Path]
        Mapping of the pism-terra directory structure (see :func:`ensure_local_structure`).
        Expects keys ``"output"`` and ``"run_scripts"``.
    config_cli : dict or None, optional
        CLI-side overrides applied after reading the config. Recognized keys:
        ``"resolution"`` (e.g. ``"500m"``), ``"nodes"`` (int), ``"ntasks"``
        (int), ``"tasks"`` (int, MPI tasks per node), ``"queue"`` (str),
        ``"walltime"`` (``HH:MM:SS``), ``"stress_balance"`` (sub-model name
        swap, e.g. ``"sia"``), and ``"start"`` / ``"end"`` (``YYYY-MM-DD``
        time bounds). Any value of ``None`` falls back to the config file.
        Default is ``None`` (no overrides).
    debug : bool, optional
        If ``True``, skip rendering the template (leave it empty) but still
        write the resolved post-processing TOML. Default is ``False``.
    uq : Mapping[str, object] or pandas.Series or None, optional
        Ensemble overrides. Keys are **dotted PISM flags** (e.g.,
        ``"surface.pdd.factor_ice"``, ``"input.file"``). Values are inserted
        into the run dictionary and thus into the generated command line. If
        ``uq`` contains a key ``"sample"``, it is used (when ``sample`` is
        not provided) to suffix output filenames and scripts.
    sample : int or str or None, optional
        Ensemble member identifier. If not provided, and ``uq`` has
        ``"sample"``, that value is used. The value changes the filename
        stem used for outputs (e.g., ``..._id_0042``). If neither is
        provided, filenames use a descriptive
        ``surface/energy/stress_balance`` suffix.
    pism_config_cdl : str or Path or None, optional
        Path to a PISM CDL master config file. If provided, all run options
        are validated against it before generating the command line.
    proj_overrides : Mapping[str, object] or None, optional
        Projection-only overrides applied to ``run_proj`` after it is
        copied from ``run_hist``. Same schema as ``uq`` (dotted PISM
        flags). Used to point ``atmosphere.given.file`` etc. at the
        projection-epoch forcing file while ``run_hist`` keeps the
        historical file. Default is ``None`` (no proj-only overrides).
    run_index : int or None, optional
        0-based position of this run within the invocation; see
        :func:`_build_forward_legs`.

    Raises
    ------
    ValueError
        If configuration validation fails upstream (e.g., via Pydantic models),
        or if provided overrides are of incompatible types.
    """

    outline_file = str(Path(outline_file).resolve()) if (outline_file is not None) else "none"
    cfg = load_config(config_file)

    config_cli = config_cli or {}
    resolution = config_cli.get("resolution")
    if resolution:
        resolution = re.sub(r"\s+", "", resolution)

        # update GridConfig and force dx/dy to be derived from the new resolution
        cfg.grid.resolution = resolution
        cfg.grid.dx = None
        cfg.grid.dy = None

    log_path = paths["logs"]
    output_path = paths["output"]
    scalar_path = paths["scalar"]
    spatial_path = paths["spatial"]
    state_path = paths["state"]

    # CLI override for the stress-balance model, then the models a UQ row
    # selects (``<section>.model``), both applied to ``cfg`` before any run
    # dict is built so the init leg and the forward leg agree and no stale
    # option keys of the previous model leak into the run.
    stress_balance = config_cli.get("stress_balance")
    if stress_balance is not None:
        cfg.stress_balance.model = stress_balance
    if uq is not None:
        cfg.select_models(normalize_row(uq))

    run_hist = _base_run_dict(cfg)

    template_file = Path(template_file)
    env = Environment(loader=FileSystemLoader(template_file.parent))
    template = env.get_template(template_file.name)

    # CLI overrides for time bounds. ``cfg.time`` is a TimeConfig pydantic
    # model with field names ``time_start`` / ``time_end`` (aliased to the
    # dotted ``"time.start"`` / ``"time.end"``), so attribute assignment is
    # required. Drop the prior dotted entry from ``run_hist`` and re-apply via
    # ``as_params()`` so the new value lands cleanly.
    _start = config_cli.get("start")
    _end = config_cli.get("end")
    if _start is not None:
        run_hist.pop("time.start", None)
        cfg.time.time_start = _start
        run_hist.update(cfg.time.as_params())
    if _end is not None:
        run_hist.pop("time.end", None)
        cfg.time.time_end = _end
        run_hist.update(cfg.time.as_params())

    start = cfg.model_dump(by_alias=True)["time"]["time.start"]
    end = cfg.model_dump(by_alias=True)["time"]["time.end"]

    if resolution is None:
        resolution = cfg.model_dump(by_alias=True)["grid"]["resolution"]
    stress_balance = cfg.model_dump(by_alias=True)["stress_balance"]["model"]

    energy = cfg.model_dump(by_alias=True)["energy"]["model"]
    surface = cfg.model_dump(by_alias=True)["surface"]["model"]

    # ``InfoConfig.as_params()`` deliberately drops the ISMIP7 naming-only
    # fields (see ``_PISM_FIELDS`` in config.py) — grab ``experiment`` off
    # the pydantic model directly.
    experiment = cfg.run_info.experiment or "none"
    if sample is None:
        name_options = f"surface_{surface}_energy_{energy}_stress_balance_{stress_balance}"
    else:
        # A counter-driven run *is* one Core experiment, so name it after its
        # counter: the run script and the flat (non-ISMIP7) outputs then carry
        # the same C-code as the CORE/<counter>/ submission tree and the
        # ismip7_greenland_<counter>.toml that configured them, rather than
        # the (gcm, experiment_id) pair the counter happens to resolve to.
        # The init leg is tagged separately, below, and stays keyed on the GCM
        # alone so counters sharing a forcing GCM reuse one init state.
        # An ensemble runs the counter once per UQ draw, so the draw joins the
        # name; without it every member would write the same script and outputs.
        counter = cfg.run_info.counter
        if counter:
            _, draw = split_sample_id(sample)
            name_options = f"id_{counter}" if draw is None else f"id_{counter}{UQ_SEPARATOR}{draw}"
        else:
            name_options = f"id_{sample}_{experiment}"

    uq_clean = normalize_row(uq) if uq is not None else {}
    # Prefer explicit `sample` arg; else default from uq['sample']
    if sample is None and "sample" in uq_clean:
        try:
            sample = int(uq_clean["sample"])
        except Exception:
            pass

    # Remove 'sample' from flag overrides; drop any key not in the config-derived
    # run_hist dict (e.g., surface.debm_simple.std_dev.file when surface.model == "pdd").
    all_overrides = {k: v for k, v in uq_clean.items() if k != "sample"}
    # The init leg may run a different surface model
    # (campaign.init_surface_model), so overrides only its option table knows
    # (e.g. surface.force_to_thickness.file) are not "skipped" —
    # _build_init_leg filters them against the swapped key set itself.
    init_surface_model = cfg.campaign.init_surface_model
    init_surface_keys = set(cfg.surface.options.get(init_surface_model) or ()) if init_surface_model else set()
    overrides, skipped = filter_overrides_by_config(all_overrides, run_hist.keys())
    skipped = [k for k in skipped if k not in init_surface_keys]
    if skipped:
        print(f"WARNING: UQ overrides not in the selected config sections, NOT passed to PISM: {skipped}")
    # Apply to runtime dict (these should be dotted PISM flags)
    run_hist.update(overrides)

    # Optional init/prior leg: when the campaign config carries
    # init_start/init_end, render the short bootstrap leg first (mirroring
    # the inverse workflow's leg 1, minus the inversion) and restart the
    # forward leg(s) from its state instead of bootstrapping them directly.
    # Without the campaign fields (or --init-start/--init-end) the forward leg
    # bootstraps as before.
    init_start, init_end = _init_span(cfg, config_cli)
    run_init_str = ""
    init_leg = None
    if init_start and init_end:
        name_options_init = f"id_{sample}" if sample is not None else name_options
        run_init_str, state_init, init_tag = _build_init_leg(
            cfg,
            init_start=init_start,
            init_end=init_end,
            init_surface_model=init_surface_model,
            resolution=resolution,
            name_options_init=name_options_init,
            overrides=all_overrides,
            state_path=state_path,
            scalar_path=scalar_path,
            spatial_path=spatial_path,
            pism_config_cdl=pism_config_cdl,
        )
        init_leg = (init_start, spatial_path / f"spatial_{init_tag}.nc")
        run_hist.update({"input.file": state_init.resolve()})
        run_hist.pop("input.bootstrap", None)
        run_hist.pop("input.regrid.file", None)
        run_hist.pop("input.regrid.vars", None)

    # Single-leg vs counter-driven two-leg split, ISMIP7 naming, and the
    # post-processing command strings all live in the shared helper.
    leg_params = _build_forward_legs(
        cfg,
        run_hist,
        start=start,
        end=end,
        resolution=resolution,
        name_options=name_options,
        sample=sample,
        output_path=output_path,
        state_path=state_path,
        spatial_path=spatial_path,
        scalar_path=scalar_path,
        outline_file=outline_file,
        config_cli=config_cli,
        proj_overrides=proj_overrides,
        pism_config_cdl=pism_config_cdl,
        run_index=run_index,
        init_leg=init_leg,
    )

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

    # Empty when the campaign config has no init bounds; the templates guard
    # the slot so the script shape is unchanged in that case.
    params.update({"run_init_str": run_init_str})
    params.update(leg_params)

    # Jinja drops a variable the template never mentions, so a template
    # written for the other runner yields a script missing its main leg.
    check_template_legs(template_file, params)
    rendered_script = "" if debug else add_provenance(template.render(params))

    run_script_path = paths["run_scripts"]
    run_script = run_script_path / Path(f"submit_g{resolution}_{name_options}.sh")

    # Save or print the output
    run_script.write_text(rendered_script)

    print(f"\nJob script written to {run_script.resolve()}\n")


def _render_inverse_run(
    config_file: str | Path,
    template_file: str | Path,
    outline_file: str | Path | None,
    paths: dict[str, Path],
    config_cli: dict | None = None,
    debug: bool = False,
    *,
    uq: Mapping[str, object] | pd.Series | None = None,
    sample: int | str | None = None,
    pism_config_cdl: str | Path | None = None,
    proj_overrides: Mapping[str, object] | None = None,
    run_index: int | None = None,
):
    """
    Configure and generate a chained PISM inverse job script for ISMIP7 Greenland.

    The generated script runs three (or four) legs:

    1. **Init/prior** (``run_init_str``): the bootstrap forward run, spanning
       ``campaign.init_start``..``campaign.init_end`` (required config
       fields), regridding ``litho_temp,enthalpy,age,tillwat`` from the
       staged regrid file.
    2. **Inversion** (``inv_str``): the pismi call, restarting from the init
       leg's state file and writing the inverted ``tauc`` to
       ``output/inverse/``.
    3. **Forward** (``run_hist_str``): a forward run restarting from the init
       leg's state (no bootstrap), regridding ``tauc`` from the inversion
       output, with ``basal_yield_stress.model = "constant"`` (the
       ``basal_yield_stress.mohr_coulomb.*`` options are dropped). For a
       config without an ISMIP7 counter — or one whose counter sets
       ``single_forward_leg`` (OCX) — this single leg spans the config's
       ``time.start``..``time.end``.
    4. **Projection** (``run_proj_str``): for the counter-driven ISMIP7
       configs that split — the forward leg stops at 2015-01-01 and this continuation runs
       to ``time.end``, with the projection-epoch forcing from
       ``proj_overrides``; ISMIP7 submission naming, product-leg gating and
       post-processing match :func:`_render_forward_run` exactly.

    Parameters
    ----------
    config_file : str or pathlib.Path
        Path to the PISM configuration TOML (contains ``run``, ``grid``,
        ``time``, ``surface``, ``energy``, ``stress_balance``, ``inverse``;
        the ``[campaign]`` section must carry ``init_start``/``init_end``).
    template_file : str or pathlib.Path
        Path to a Jinja2 submission template. The context includes
        ``run_init_str`` (init pism call), ``inv_str`` (pismi call), and
        the forward-leg slots ``run_hist_str``/``run_proj_str`` plus the
        post-processing strings shared with the forward template. There is
        no ``run_str`` slot: use an ISMIP7 inverse template (e.g.
        ``debug-ismip7-inverse.j2``), not the generic glacier one.
    outline_file : str or pathlib.Path or None
        Path to a geopandas file with the basin outline used by
        post-processing. Pass ``None`` to record it as the literal string
        ``"none"``.
    paths : dict[str, pathlib.Path]
        Mapping of the pism-terra directory structure (see :func:`ensure_local_structure`).
         Expects keys ``"output"``, ``"inverse"`` and ``"run_scripts"``.
    config_cli : dict or None, optional
        CLI-side overrides applied after reading the config. See
        :func:`_render_forward_run` for the recognized keys. ``"start"`` /
        ``"end"`` apply to the *forward* legs only; the init leg is always
        bounded by ``campaign.init_start``/``init_end``. Default is
        ``None`` (no overrides).
    debug : bool, optional
        If ``True``, skip rendering the template (leave it empty) but still
        write the resolved post-processing TOML. Default is ``False``.
    uq : Mapping[str, object] or pandas.Series or None, optional
        Ensemble overrides. Keys are dotted PISM flags routed to whichever
        of the init (``run_init``), inversion (``inv``) or forward
        (``run_fwd``) dicts own them; e.g. ``inverse.file`` propagates into
        ``inv_str`` only, while historical forcing files reach both the
        init and forward legs.
    sample : int or str or None, optional
        Ensemble member identifier. If not provided, and ``uq`` has
        ``"sample"``, that value is used. Changes the filename stem used
        for outputs (e.g., ``..._id_0042``).
    pism_config_cdl : str or pathlib.Path or None, optional
        Path to a PISM CDL master config file. If provided, all forward
        run options are validated against it before generating the
        command line.
    proj_overrides : Mapping[str, object] or None, optional
        Projection-only overrides applied to the projection continuation
        leg (dotted PISM flags, same schema as in
        :func:`_render_forward_run`). Default is ``None``.
    run_index : int or None, optional
        0-based position of this run within the invocation; see
        :func:`_build_forward_legs`.

    Raises
    ------
    SystemExit
        If ``campaign.init_start`` / ``campaign.init_end`` are missing.
    """

    outline_file = str(Path(outline_file).resolve()) if (outline_file is not None) else "none"
    cfg = load_config(config_file)

    config_cli = config_cli or {}
    init_start, init_end = _init_span(cfg, config_cli)
    if not init_start or not init_end:
        raise SystemExit(
            "run-inverse requires [campaign] init_start and init_end (e.g. "
            'init_start = "2006-01-01", init_end = "2007-01-01") to bound the '
            "init/prior leg; add them to the campaign section of the config TOML, "
            "or pass --init-start and --init-end."
        )

    resolution = config_cli.get("resolution")
    if resolution:
        resolution = re.sub(r"\s+", "", resolution)

        # update GridConfig and force dx/dy to be derived from the new resolution
        cfg.grid.resolution = resolution
        cfg.grid.dx = None
        cfg.grid.dy = None

    log_path = paths["logs"]
    output_path = paths["output"]
    scalar_path = paths["scalar"]
    spatial_path = paths["spatial"]
    state_path = paths["state"]
    inv_path = paths["inverse"]

    # CLI override for the stress-balance model, applied to ``cfg`` *before*
    # any run dict is built so the init leg, the pismi call and the forward
    # legs all agree on the model (no stale-key cleanup needed).
    stress_balance = config_cli.get("stress_balance")
    if stress_balance is not None:
        cfg.stress_balance.model = stress_balance
    # Models a UQ row selects (``<section>.model``) swap the whole option
    # table, for the same reason and at the same point as the CLI override.
    if uq is not None:
        cfg.select_models(normalize_row(uq))
    stress_balance = cfg.model_dump(by_alias=True)["stress_balance"]["model"]

    # CLI overrides for time bounds apply to the *forward* legs only; the
    # init leg is always bounded by campaign.init_start/init_end. ``cfg.time``
    # is a TimeConfig pydantic model with field names ``time_start`` /
    # ``time_end`` (aliased to the dotted keys), so set attributes.
    _start = config_cli.get("start")
    _end = config_cli.get("end")
    if _start is not None:
        cfg.time.time_start = _start
    if _end is not None:
        cfg.time.time_end = _end

    start = cfg.model_dump(by_alias=True)["time"]["time.start"]
    end = cfg.model_dump(by_alias=True)["time"]["time.end"]

    if resolution is None:
        resolution = cfg.model_dump(by_alias=True)["grid"]["resolution"]

    # Leg 2 (inversion): pismi flags.
    inv: dict = {}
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

    # pismi runs the (Blatter) stress balance during the inversion, so it needs the
    # same energy model and flow law as the forward prior. These live in
    # cfg.energy.selected() (e.g. energy.model and stress_balance.*.flow_law =
    # gpbld); without them pismi would silently fall back to PISM's default flow
    # law, making the inversion inconsistent with the forward runs.
    inv.update(cfg.energy.selected())

    # Legs 3/4 base (forward with inverted tauc), spanning time.start..time.end.
    run_fwd = _base_run_dict(cfg)

    template_file = Path(template_file)
    env = Environment(loader=FileSystemLoader(template_file.parent))
    template = env.get_template(template_file.name)

    energy = cfg.model_dump(by_alias=True)["energy"]["model"]
    surface = cfg.model_dump(by_alias=True)["surface"]["model"]

    uq_clean = normalize_row(uq) if uq is not None else {}
    # Prefer explicit `sample` arg; else default from uq['sample']
    if sample is None and "sample" in uq_clean:
        try:
            sample = int(uq_clean["sample"])
        except Exception:
            pass

    # ``InfoConfig.as_params()`` deliberately drops the ISMIP7 naming-only
    # fields — grab ``experiment`` off the pydantic model directly. Legs 1/2
    # use flat non-ISMIP7 names without the experiment (matching the historical
    # inverse behavior); the forward legs use the forward naming convention.
    experiment = cfg.run_info.experiment or "none"
    if sample is None:
        name_options_init = f"surface_{surface}_energy_{energy}_stress_balance_{stress_balance}"
        name_options_fwd = name_options_init
    else:
        name_options_init = f"id_{sample}"
        name_options_fwd = f"id_{sample}_{experiment}"

    # Route each uq key to whichever dict(s) own it: pismi call and/or the
    # forward legs (the init leg filters the same overrides internally, and
    # its keys are a subset of ``run_fwd``'s). A key is "skipped" only if
    # nobody knows it (e.g. surface.debm_simple.std_dev.file when
    # surface.model == "pdd").
    all_overrides = {k: v for k, v in uq_clean.items() if k != "sample"}
    # Keys only the init leg's surface model knows (campaign.init_surface_model)
    # are consumed by _build_init_leg below, so they are not "skipped".
    init_surface_model = cfg.campaign.init_surface_model
    init_surface_keys = set(cfg.surface.options.get(init_surface_model) or ()) if init_surface_model else set()
    inv_overrides, _ = filter_overrides_by_config(all_overrides, inv.keys())
    fwd_overrides, _ = filter_overrides_by_config(all_overrides, run_fwd.keys())
    skipped = [k for k in all_overrides if k not in inv and k not in run_fwd and k not in init_surface_keys]
    if skipped:
        print(f"WARNING: UQ overrides not in the selected config sections, NOT passed to PISM: {skipped}")
    inv.update(inv_overrides)
    run_fwd.update(fwd_overrides)

    # Leg 1 (init/prior): bootstrap + staged regrid over init_start..init_end.
    run_init_str, state_init, init_tag = _build_init_leg(
        cfg,
        init_start=init_start,
        init_end=init_end,
        init_surface_model=init_surface_model,
        resolution=resolution,
        name_options_init=name_options_init,
        overrides=all_overrides,
        state_path=state_path,
        scalar_path=scalar_path,
        spatial_path=spatial_path,
        pism_config_cdl=pism_config_cdl,
    )

    inv_file = inv_path / Path(f"inv_{init_tag}.nc")
    # Feed the init leg's state file into pismi as its input.
    inv.update({"input.file": state_init.resolve()})
    inv.update({"o": inv_file.resolve()})
    inv_str = dict2str(sort_dict_by_key(without_unset_retreat(inv)))

    # Leg-3 wiring, applied AFTER the uq overrides so it always wins: restart
    # from the init state (no bootstrap) and regrid exactly the fields the
    # inversion wrote (tauc, hardav, or both), held fixed; see
    # pism_terra.inversion.forward_leg_from_inversion.
    run_fwd.update({"input.file": state_init.resolve()})
    run_fwd.pop("input.bootstrap", None)
    forward_leg_from_inversion(run_fwd, inv, inv_file.resolve())

    leg_params = _build_forward_legs(
        cfg,
        run_fwd,
        start=start,
        end=end,
        resolution=resolution,
        name_options=name_options_fwd,
        sample=sample,
        output_path=output_path,
        state_path=state_path,
        spatial_path=spatial_path,
        scalar_path=scalar_path,
        outline_file=outline_file,
        config_cli=config_cli,
        proj_overrides=proj_overrides,
        pism_config_cdl=pism_config_cdl,
        run_index=run_index,
    )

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
    params.update({"inv_str": inv_str})
    # ``run_hist_str`` / ``run_proj_str`` and the post-processing strings now
    # carry the forward (tauc) legs, matching the forward template semantics.
    params.update(leg_params)

    # Jinja drops a variable the template never mentions, so a template
    # written for the other runner yields a script missing its main leg.
    check_template_legs(template_file, params)
    rendered_script = "" if debug else add_provenance(template.render(params))

    run_script_path = paths["run_scripts"]
    run_script = run_script_path / Path(f"submit_g{resolution}_{name_options_fwd}.sh")

    run_script.write_text(rendered_script)

    print(f"\nJob script written to {run_script.resolve()}\n")


def _nullable_string(argument_string: str) -> str | None:
    """
    Treat the literal CLI argument ``"none"`` as Python ``None``.

    Lets job submission systems that can't omit arguments pass a sentinel
    string instead of dropping the flag. Mirrors
    :func:`pism_terra.glacier.run._nullable_string`.

    Parameters
    ----------
    argument_string : str
        Argument string to parse.

    Returns
    -------
    str or None
        ``None`` if the argument is the case-insensitive literal ``"none"``,
        otherwise the argument unchanged.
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
        Whether to add the ``--execute`` flag. Currently a placeholder for
        symmetry with the glacier CLI; ISMIP7 templates are normally
        submitted via SLURM rather than executed in-process.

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
        help="Base path to save all files to.",
        type=str,
        default="data",
    )
    parser.add_argument(
        "--data-path",
        help="Shared directory for staged input data (reused across runs). Defaults to <output-path>/input.",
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
        "--dataset-version",
        type=str,
        default=None,
        help="Overrides campaign.version, the S3 subdirectory (<prefix>/<version>/) the staged inputs are fetched from.",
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
    if supports_execute:
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Reserved for parity with the glacier CLI; currently a no-op for ISMIP7.",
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
    parser.add_argument("CONFIG_FILE", help="CONFIG TOML.")
    parser.add_argument("TEMPLATE_FILE", help="TEMPLATE J2.")
    parser.add_argument(
        "UQ_FILE",
        nargs="?",
        default=None,
        type=_nullable_string,
        help="UQ TOML (optional). Supply to render an ensemble; omit for a single run.",
    )
    return parser


def _build_ensemble_df(
    df: pd.DataFrame,
    uq_file: Path,
    output_path: Path,
    posterior_file: str | Path | None,
    seed: int = 42,
    samples: int | None = None,
    input_path: Path | None = None,
) -> pd.DataFrame:
    """
    Build the per-member DataFrame for an ensemble run.

    Samples the UQ specification, optionally folds in a posterior CSV, then
    cross-joins with the staged DataFrame ``df`` and assigns a composite
    ``sample`` ID per row.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of :func:`pism_terra.ismip7.greenland.stage.stage` (one row
        per staged forcing tuple).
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
    input_path : Path or None, optional
        Directory of the staged inputs. Required when the UQ file has linked
        choices, whose files replace the staged ones member by member.

    Returns
    -------
    pandas.DataFrame
        Per-ensemble-member DataFrame with all columns from ``df`` plus the
        sampled UQ columns and a composite string ``sample`` column.

    Raises
    ------
    ValueError
        If the UQ file has linked choices and ``input_path`` is not given.
    """
    rng = np.random.default_rng(seed=seed)
    uq = load_uq(uq_file)
    if uq.linked() and input_path is None:
        raise ValueError("linked choices need input_path, the directory their files are staged into")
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
    merged_df["sample"] = (
        merged_df["sample_df"].astype(str) + UQ_SEPARATOR + merged_df["sample_uq"].astype(int).astype(str)
    )
    merged_df = merged_df.drop(columns=["sample_df", "sample_uq"])
    if input_path is not None:
        merged_df = uq.apply_linked(merged_df, input_path)
    return merged_df


def _run(*, kind: str) -> None:
    """
    Shared CLI body for ISMIP7 Greenland forward and inverse runs.

    Parses arguments, stages inputs, optionally builds an ensemble, then
    renders one run script per member by calling ``_render_<kind>_run``.
    The two CLI entry points :func:`run_forward` and :func:`run_inverse`
    are one-line wrappers around this function.

    Parameters
    ----------
    kind : {"forward", "inverse"}
        Which run script template to render. Selects the per-row worker
        and decides whether to forward ``inverse.file`` to PISM.
    """
    if kind not in ("forward", "inverse"):
        raise ValueError(f"kind must be 'forward' or 'inverse', got {kind!r}")
    render = _render_forward_run if kind == "forward" else _render_inverse_run

    parser = _build_cli_parser(
        description=f"Stage ISMIP7 Greenland and render a {kind} run script (ensemble if UQ_FILE is given).",
        supports_execute=False,
    )
    options = parser.parse_args()
    force_overwrite = options.force_overwrite

    # load config first thing so we have all the info we need to create the local directory structure
    config_path = Path(options.output_path) / "config"
    config_file = snapshot_project_file(file_localizer(options.CONFIG_FILE, config_path), config_path)
    cfg = load_config(config_file)

    counter = cfg.run_info.counter
    paths = ensure_local_structure(work_dir=options.output_path, input_dir=options.data_path, counter=counter)

    path = paths["work"]
    input_path = paths["input"]
    output_path = paths["output"]

    # Remote (s3:// or https://) project files are downloaded first: handed to
    # ``Path`` as they are, an S3 URI collapses to ``s3:/bucket/...`` and is
    # then looked up on the local disk. As in the glacier runner, a copy of
    # every file that shaped this experiment is kept next to its outputs and
    # the run uses the copies, so the scripts point at the snapshot.
    pism_config_cdl = (
        snapshot_project_file(file_localizer(options.pism_config_cdl, config_path), config_path)
        if options.pism_config_cdl
        else None
    )
    template_file = snapshot_project_file(file_localizer(options.TEMPLATE_FILE, paths["templates"]), paths["templates"])
    uq_file = (
        snapshot_project_file(file_localizer(options.UQ_FILE, paths["uq"]), paths["uq"]) if options.UQ_FILE else None
    )

    # Applied before as_params(): the campaign dict is a plain snapshot, so a
    # later assignment would not reach the value stage() actually reads. Only
    # staging consults it -- the rendered run scripts reference staged files by
    # name, not by the directory they came from.
    if options.dataset_version is not None:
        cfg.campaign.version = options.dataset_version
    campaign_config = cfg.campaign.as_params()

    # Skip staging the (large) projection forcing when it isn't used.
    # Historical experiments (C001/C002, product_leg == "historical") are
    # historical-only and run no projection continuation. Both the forward and
    # the (chained) inverse workflows end in the same forward legs, so the
    # rules are identical for both kinds.
    pathway = str(campaign_config.get("pathway") or "").strip().lower()
    if counter:
        # Counter-driven ISMIP7 protocol run: historical experiments (C001/C002)
        # are historical-only; the rest continue into a projection leg. OCX
        # (C011) runs a projection leg but has no separate projection forcing —
        # its single historical-epoch reanalysis file drives both legs, so
        # nothing extra is staged (and run_proj reuses the historical files).
        spec = resolve_counter(counter)
        include_projection = spec.product_leg != "historical" and spec.has_projection_forcing
    else:
        # Single-pathway run: only stage projection forcing when the pathway is
        # itself a projection (a historical run needs no projection continuation).
        include_projection = pathway != "historical"

    # A linked choice draws a label that stands for several input files; every
    # choice is staged, and the label itself is no PISM option.
    uq = load_uq(uq_file) if uq_file is not None else None
    linked_parameters = list(uq.linked()) if uq is not None else []

    df = stage(
        campaign_config,
        paths=paths,
        force_overwrite=force_overwrite,
        include_projection=include_projection,
        # The front-retreat mask is per grid; stage the one this run's
        # resolution was built for (see stage.select_retreat_file).
        resolution=options.resolution or cfg.grid.resolution,
        extra_files=uq.linked_files() if uq is not None else (),
    )

    # The observed mass balance the run is validated against, staged into
    # <output-path>/output/observations exactly as pism-ismip7-greenland-stage
    # does it. The cache sits beside the shared inputs so the ~500 MB GSFC file
    # is fetched once per campaign. Failures are logged, not raised: these are
    # validation data, not run inputs, and GRACE Tellus needs an Earthdata login.
    place_dh_observations(campaign_config, input_path, path)
    # The basin outline the per-region post-processing reduces over, so the
    # regions can be recomputed from the submission tree alone.
    place_outline(campaign_config, input_path, path)
    if not options.no_observations:
        prepare_observations(
            path,
            cache_path=input_path / Path("observations"),
            force_overwrite=force_overwrite,
            skip_errors=True,
        )

    if uq_file is not None:
        rows_df = _build_ensemble_df(
            df, uq_file, output_path, options.posterior_file, samples=options.samples, input_path=input_path
        )
        header = f"Generate Ensemble {kind.capitalize()} Runs for ISMIP7 Greenland"
    else:
        rows_df = df
        header = f"Generate {kind.capitalize()} Run for ISMIP7 Greenland"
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
        "start": options.start,
        "end": options.end,
        "init_start": options.init_start,
        "init_end": options.init_end,
    }

    for run_index, (idx, row) in enumerate(rows_df.iterrows()):
        if is_ensemble:
            # Drop the staged columns and the composite sample id; whatever
            # remains is a row of UQ overrides to forward to PISM.
            uq_overrides = row.drop(labels=list(df.columns) + ["sample"]).to_dict()
        else:
            uq_overrides = {}
        # Captured before the staged file paths are merged in below, so the
        # member table records the sampled parameters and not a row of paths.
        sampled_parameters = dict(uq_overrides)
        for name in linked_parameters:
            uq_overrides.pop(name, None)

        # File paths from the staging table override UQ-supplied paths for the
        # same flag (matches the glacier behavior). ``uq_overrides`` carries
        # the *historical*-epoch paths (which populate ``run_hist``); the
        # projection paths ride on ``proj_overrides`` and only touch
        # ``run_proj``.
        uq_overrides.update(
            {
                "input.file": row["boot_file"],
                "input.regrid.file": row["regrid_file"],
                "geometry.front_retreat.prescribed.file": row["retreat_file"],
                "grid.file": row["grid_file"],
                "energy.bedrock_thermal.file": row["heatflux_file"],
                "surface.ismip7.reference.file": row["boot_file"],
                "surface.force_to_thickness.file": row["boot_file"],
                "atmosphere.given.file": row["climate_hist_file"],
                "surface.given.file": row["climate_hist_file"],
                "surface.ismip7.file": row["climate_hist_file"],
                "surface.ismip7.gradient.file": row["climate_gradient_hist_file"],
                "ocean.pico.file": row["ocean_hist_file"],
                "ocean.plume.file": row["ocean_hist_file"],
                "ocean.th.file": row["ocean_hist_file"],
                "frontal_melt.routing.file": row["ocean_hist_file"],
            }
        )
        # Projection-epoch overrides only exist when the projection forcing was
        # staged. Historical(-only) runs — pathway == "historical" or the C001/
        # C002 experiments — skip it, so the ``*_proj_file`` columns are absent
        # from the row (see ``include_projection`` above /
        # stage(..., include_projection=...)).
        proj_overrides = None
        if include_projection:
            proj_overrides = {
                "atmosphere.given.file": row["climate_proj_file"],
                "geometry.front_retreat.prescribed.file": row["retreat_file"],
                "surface.given.file": row["climate_proj_file"],
                "surface.ismip7.file": row["climate_proj_file"],
                "surface.ismip7.gradient.file": row["climate_gradient_proj_file"],
                "ocean.pico.file": row["ocean_proj_file"],
                "ocean.plume.file": row["ocean_proj_file"],
                "ocean.th.file": row["ocean_proj_file"],
                "frontal_melt.routing.file": row["ocean_proj_file"],
            }
        # Wire the inverse observation file only when the stage produced one
        # (campaign config can opt in via an ``obs_file`` key); otherwise
        # rely on whatever ``inverse.file`` the UQ supplied.
        if kind == "inverse" and "obs_file" in row and pd.notna(row["obs_file"]):
            uq_overrides["inverse.file"] = row["obs_file"]

        outline_file = row["outline_file"] if "outline_file" in row else None
        # ISMIP7 staging uses the GCM name (a string like "CESM2-WACCM") as
        # the sample id, so don't try to coerce to int the way the glacier
        # CLI does.
        sample: int = row["sample"] if "sample" in row else idx
        render(
            config_file,
            template_file,
            outline_file,
            paths=paths,
            config_cli=config_cli,
            debug=options.debug,
            uq=uq_overrides,
            sample=sample,
            pism_config_cdl=pism_config_cdl,
            proj_overrides=proj_overrides,
            run_index=run_index,
        )
        # What each set_counter was: the protocol's counter "links to entries
        # in a spreadsheet specifying parameter and modelling choices for this
        # particular experiment", and nothing else records the mapping -- it
        # would otherwise live only in the order this loop happened to run.
        # Only for runs that are ISMIP7 products: a config can drive PISM
        # through this module without being a submission, and those have no
        # set to derive member ids from.
        if is_ismip7_run(cfg):
            record_member(path, ismip7_identity(cfg, sample, run_index), sampled_parameters)

    # Ship the whole output tree (run scripts, config/template/uq snapshots,
    # members table) to S3; PISM-Cloud reads the run scripts back from
    # ``{bucket_prefix}/run_scripts/`` to launch the execute jobs.
    if options.bucket:
        local_to_s3(path, bucket=options.bucket, prefix=options.bucket_prefix)


def run_forward() -> None:
    """
    CLI entry point for ISMIP7 Greenland forward runs (single or ensemble).

    When the campaign config defines ``init_start``/``init_end``, a short
    init/prior leg runs first and the forward leg(s) restart from its state
    (see :func:`_render_forward_run`); otherwise the forward leg bootstraps
    directly.

    Behaves as a single run when no ``UQ_FILE`` positional is supplied, and
    as a UQ ensemble when one is. The argument schema and output layout are
    otherwise identical.
    """
    _run(kind="forward")


def run_inverse() -> None:
    """
    CLI entry point for ISMIP7 Greenland inverse runs (single or ensemble).

    Renders a chained script: init/prior run over
    ``campaign.init_start``..``init_end``, a pismi inversion, and the
    forward leg(s) restarting from the init state with the inverted
    ``tauc`` regridded in (see :func:`_render_inverse_run`).

    Behaves as a single inverse run when no ``UQ_FILE`` positional is
    supplied, and as a UQ ensemble when one is. When the staged row
    includes an ``obs_file`` column (set by the campaign config), it is
    wired through as ``inverse.file``; otherwise the user can pass
    ``inverse.file`` via the UQ TOML.
    """
    _run(kind="inverse")


if __name__ == "__main__":
    __spec__ = None  # type: ignore
    run_forward()
