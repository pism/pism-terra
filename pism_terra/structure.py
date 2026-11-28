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
Structure.
"""

from pathlib import Path


def ensure_local_structure(
    work_dir: str | Path, input_dir: str | Path | None = None, counter: str | None = None
) -> dict[str, Path]:
    """
    Create the directory tree expected by pism-terra and return the paths.

    Parameters
    ----------
    work_dir : str or pathlib.Path
        Base pism-terra working directory.
    input_dir : str or pathlib.Path or None, optional
        Shared directory for staged input data (reused across runs). Defaults to <output-path>/input.
    counter : str or None, optional
        ISMIP7 Core counter, e.g. ``"C003"``. When given, the per-leg
        directories move under ``output/<counter>/``, so that counters run
        concurrently cannot write each other's files: every counter runs its
        own init leg, and that leg's state is named for the forcing GCM
        rather than the counter, so all five counters sharing a GCM would
        otherwise write one path at once. ``output`` itself does not move —
        it roots the ISMIP7 submission tree, which is already keyed by
        counter one level down.

    Returns
    -------
    dict[str, pathlib.Path]
        Keys ``"work"``, ``"config"``, ``"input"``, ``"logs"``, ``"output"``,
        ``"run_scripts"``, ``"templates"``, ``"uq"``, ``"inverse"``, ``"post_processing"``,
        ``"scalar"``, ``"spatial"``, and ``"state"``.
    """
    work_dir = Path(work_dir)

    config_dir = work_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    if input_dir is None:
        input_dir = work_dir / "input"
    else:
        input_dir = Path(input_dir)

    input_dir.mkdir(parents=True, exist_ok=True)

    log_dir = work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    output_dir = work_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_scripts = work_dir / "run_scripts"
    run_scripts.mkdir(parents=True, exist_ok=True)

    templates_dir = work_dir / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    uq_dir = work_dir / "uq"
    uq_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "work": work_dir,
        "config": config_dir,
        "input": input_dir,
        "logs": log_dir,
        "output": output_dir,
        "run_scripts": run_scripts,
        "templates": templates_dir,
        "uq": uq_dir,
    }

    for subdir in ["inverse", "post_processing", "scalar", "spatial", "state"]:
        if counter is None:
            paths[subdir] = output_dir / subdir
        else:
            paths[subdir] = output_dir / counter / subdir

        paths[subdir].mkdir(parents=True, exist_ok=True)

    return paths


def determine_s3_structure(script_uri: str, run_name: str = "") -> tuple[str, str, str]:
    """
    Determine how the pism-terra files are structured in an S3 bucket.

    Parameters
    ----------
    script_uri : str
        URI to a pism-terra run script.
    run_name : str, optional
        Name used to identify a pism-terra run (e.g., a RGI ID for glacier runs, an ice sheet name, or any arbitrary string).

    Returns
    -------
    tuple[str, str, str]
        The bucket and prefix containing the pism-terra files, and a relative path to the run script from prefix.
    """
    if not script_uri.startswith("s3://"):
        raise ValueError(f"{script_uri} should be an S3 URI")

    parts = script_uri.replace("s3://", "").split("/")
    assert parts[-1].endswith(".sh")
    assert parts[-2] == "run_scripts"

    if run_name:
        assert len(parts) >= 4  # must at least be s3://bucket/run_name/runs_scripts/script.sh
        script_path_start = -3
        assert parts[script_path_start] == run_name
    else:
        assert len(parts) >= 3  # must at least be s3://bucket/runs_scripts/script.sh
        script_path_start = -2

    bucket = parts[0]
    prefix = "/".join(parts[1:script_path_start])
    rel_script_path = "/".join(parts[script_path_start:])

    return bucket, prefix, rel_script_path
