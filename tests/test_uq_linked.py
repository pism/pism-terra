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
Tests for linked UQ choices: one drawn label that sets several campaign files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
import toml
import xarray as xr
from pydantic import ValidationError

from pism_terra.calibration import plot_parameter_histograms
from pism_terra.config import UQConfig, load_config
from pism_terra.glacier import run as glacier_run
from pism_terra.ismip7.greenland import importance_sampling_flux
from pism_terra.ismip7.greenland import run as ismip7_run
from pism_terra.ismip7.greenland import stage as stage_module
from pism_terra.ismip7.ppe_table import MEMBERS_CSV, build_table
from pism_terra.sampling import generate_samples
from pism_terra.sensitivity import numeric_parameters, sensitivity_indices
from pism_terra.structure import ensure_local_structure

PACKAGE = Path(ismip7_run.__file__).parents[2]
CONFIG = PACKAGE / "config" / "ismip7_greenland_ocx_1985.toml"
TEMPLATE = PACKAGE / "templates" / "debug-ismip7.j2"

LINKED = """
samples = 6

[initial_state]
distribution = "choices"

[initial_state.choices.grimp]
boot_file = "boot_grimp.nc"
obs_file = "obs_grimp.nc"
regrid_file = "state_grimp.nc"

[initial_state.choices.pohle]
boot_file = "boot_pohle.nc"
obs_file = "obs_pohle.nc"
regrid_file = "state_pohle.nc"

['calving.vonmises_calving.sigma_max']
distribution = "uniform"
loc = 350000
scale = 400000
"""


def uq_from(body: str) -> UQConfig:
    """
    Validate a UQ specification written as TOML.

    Parameters
    ----------
    body : str
        TOML text.

    Returns
    -------
    UQConfig
        The validated specification.
    """
    return UQConfig.model_validate(toml.loads(body))


@pytest.fixture(name="uq_file")
def fixture_uq_file(tmp_path: Path) -> Path:
    """
    Write the linked specification to a file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.

    Returns
    -------
    pathlib.Path
        The UQ TOML.
    """
    path = tmp_path / "linked.toml"
    path.write_text(LINKED)
    return path


def staged_row() -> pd.DataFrame:
    """
    A staging table of one forcing, as the ISMIP7 stage returns it.

    Returns
    -------
    pandas.DataFrame
        One row of file paths.
    """
    names = ["boot", "obs", "regrid", "retreat", "grid", "heatflux", "outline"]
    names += [f"{f}_{e}" for f in ("climate", "climate_gradient", "ocean") for e in ("hist", "proj")]
    return pd.DataFrame([{**{f"{n}_file": f"/in/{n}.nc" for n in names}, "sample": "OCX"}])


def test_labels_are_sampled_evenly():
    """The label is what is drawn, balanced like any other categorical."""
    uq = uq_from(LINKED)
    df = generate_samples(uq.to_flat(), n_samples=6, seed=1)
    assert df["initial_state"].value_counts().to_dict() == {"grimp": 3, "pohle": 3}
    grid = generate_samples(uq.to_flat(), n_samples=2, method="factorial")
    assert grid["initial_state"].tolist() == ["grimp", "grimp", "pohle", "pohle"]


def test_weights_follow_the_declaration_order():
    """A label of weight zero is never drawn."""
    uq = uq_from(LINKED.replace('distribution = "choices"', 'distribution = "choices"\nweights = [0, 1]'))
    assert set(generate_samples(uq.to_flat(), n_samples=6, seed=1)["initial_state"]) == {"pohle"}


def test_files_never_mix_between_states(uq_file, tmp_path):
    """
    Every member gets the files of its own label, and the table keeps the label.

    Parameters
    ----------
    uq_file : pathlib.Path
        The linked specification.
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    build = ismip7_run._build_ensemble_df  # pylint: disable=protected-access
    rows = build(staged_row(), uq_file, tmp_path, None, input_path=tmp_path)
    assert set(rows["initial_state"]) == {"grimp", "pohle"}
    for _, row in rows.iterrows():
        label = row["initial_state"]
        assert row["boot_file"] == (tmp_path / f"boot_{label}.nc").resolve()
        assert row["obs_file"] == (tmp_path / f"obs_{label}.nc").resolve()
        assert row["regrid_file"] == (tmp_path / f"state_{label}.nc").resolve()
        assert row["heatflux_file"] == "/in/heatflux.nc"
    assert pd.read_csv(tmp_path / "uq.csv")["initial_state"].tolist() == rows["initial_state"].tolist()
    with pytest.raises(ValueError, match="input_path"):
        build(staged_row(), uq_file, tmp_path, None)


def test_a_posterior_may_carry_the_label(tmp_path):
    """
    A numeric label read back from CSV is recognised; an unknown one is an error.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    uq = uq_from(LINKED.replace("choices.grimp", "choices.1985"))
    out = uq.apply_linked(pd.DataFrame({"initial_state": [1985, 1985]}), tmp_path)
    assert {p.name for p in out["boot_file"]} == {"boot_grimp.nc"}
    with pytest.raises(ValueError, match="no choice"):
        uq.apply_linked(pd.DataFrame({"initial_state": ["other"]}), tmp_path)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('obs_file = "obs_pohle.nc"\n', "", "same keys"),
        ('obs_file = "obs_pohle.nc"', 'retreat_file = "r.nc"', "can be linked"),
        ('"obs_pohle.nc"', "3", "file name"),
        ("choices.pohle]", "choices.pohle.v2]", "can be linked"),
    ],
    ids=["missing-key", "unknown-key", "not-a-name", "dotted-label"],
)
def test_malformed_choices_are_rejected(old, new, message):
    """
    Report mistakes when the file is loaded.

    Parameters
    ----------
    old : str
        Text of the valid specification to replace.
    new : str
        Its replacement.
    message : str
        Expected error.
    """
    with pytest.raises(ValidationError, match=message):
        uq_from(LINKED.replace(old, new))


def test_competing_and_derived_choices_are_rejected():
    """Two parameters cannot set one file, and a label has no arithmetic."""
    other = '\n[other]\ndistribution = "choices"\n[other.choices.a]\nboot_file = "a.nc"\n'
    with pytest.raises(ValidationError, match="two linked choices"):
        uq_from(LINKED + other)
    with pytest.raises(ValidationError, match="labels"):
        uq_from(LINKED + "\n['a.b']\nderived_from = \"initial_state\"\noffset = 1\n")


def test_the_glacier_runner_refuses_linked_choices(uq_file, tmp_path):
    """
    A runner that does not stage the files says so rather than ignore the choice.

    Parameters
    ----------
    uq_file : pathlib.Path
        The linked specification.
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    with pytest.raises(ValueError, match="do not support linked"):
        glacier_run._build_ensemble_df(  # pylint: disable=protected-access
            pd.DataFrame({"sample": [0]}), uq_file, tmp_path, None
        )


@pytest.mark.parametrize("kind", ["forward", "inverse"])
def test_rendered_scripts_use_the_files_of_one_state(kind, uq_file, tmp_path, monkeypatch, capsys):
    """
    Render an ensemble end to end and read the options back from the scripts.

    Parameters
    ----------
    kind : str
        Runner kind.
    uq_file : pathlib.Path
        The linked specification.
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Stubs staging and the observations.
    capsys : pytest.CaptureFixture
        Captures the warnings printed while rendering.
    """
    staged: dict = {}

    def fake_stage(*_args, **kwargs):
        """
        Record the request and return a staging table.

        Parameters
        ----------
        *_args : tuple
            Ignored.
        **kwargs : dict
            Recorded.

        Returns
        -------
        pandas.DataFrame
            One row of file paths.
        """
        staged.update(kwargs)
        return staged_row()

    monkeypatch.setattr(ismip7_run, "stage", fake_stage)
    for name in ("prepare_observations", "place_dh_observations", "place_outline"):
        monkeypatch.setattr(ismip7_run, name, lambda *a, **k: None)
    out, data = tmp_path / "out", tmp_path / "data"
    argv = ["run", "--output-path", str(out), "--data-path", str(data), str(CONFIG), str(TEMPLATE), str(uq_file)]
    monkeypatch.setattr("sys.argv", argv)
    ismip7_run._run(kind=kind)  # pylint: disable=protected-access

    assert len(staged["extra_files"]) == 6
    labels = pd.read_csv(out / "output" / "uq.csv")["initial_state"]
    scripts = sorted((out / "run_scripts").glob("*.sh"))
    assert len(scripts) == len(labels) == 6
    for member, label in labels.items():
        (script,) = [s for s in scripts if f"_uq_{member}_" in s.name or s.stem.endswith(f"_uq_{member}")]
        text = script.read_text()
        other = {"grimp": "pohle", "pohle": "grimp"}[label]
        assert f"-input.file {data.resolve()}/boot_{label}.nc" in text
        assert f"-input.regrid.file {data.resolve()}/state_{label}.nc" in text
        assert f"-surface.ismip7.reference.file {data.resolve()}/boot_{label}.nc" in text
        if kind == "inverse":
            assert f"-inverse.file {data.resolve()}/obs_{label}.nc" in text
        assert f"_{other}.nc" not in text
        assert "-initial_state" not in text
    assert "'initial_state'" not in capsys.readouterr().out


def test_every_choice_is_staged_once(tmp_path, monkeypatch):
    """
    Extra files are fetched, not twice when configured too, and must arrive.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Records the S3 keys instead of fetching them.
    """
    requested: list[str] = []
    monkeypatch.setattr(stage_module, "download_from_s3", lambda uri, dest, **_k: requested.append(uri))
    monkeypatch.setattr(stage_module, "s3_key_exists", lambda *a, **k: False)
    monkeypatch.setattr(stage_module, "list_s3_keys", lambda *a, **k: [])
    config = load_config(CONFIG).campaign.as_params()
    with pytest.raises(FileNotFoundError, match="boot_pohle.nc"):
        stage_module.stage(
            config,
            paths=ensure_local_structure(work_dir=tmp_path),
            include_projection=False,
            extra_files=[config["boot_file"], "boot_pohle.nc"],
        )
    names = [uri.rsplit("/", 1)[-1] for uri in requested]
    assert names.count(config["boot_file"]) == names.count("boot_pohle.nc") == 1


def test_sensitivity_takes_text_parameters():
    """A response that follows the label is attributed to it."""
    rng = np.random.default_rng(0)
    ids = [str(i) for i in range(80)]
    label = np.where(rng.random(80) < 0.5, "grimp", "pohle")
    uq = pd.DataFrame({"initial_state": label, "a.b": rng.random(80)}, index=pd.Index(ids, name="uq_id"))
    response = xr.DataArray(
        np.where(label == "pohle", 5.0, 0.0)[:, None] + 0.1 * rng.normal(size=(80, 1)),
        dims=["uq_id", "time"],
        coords={"uq_id": ids, "time": [0]},
    )
    ds = sensitivity_indices(response, uq, num_resamples=10, n_jobs=1)
    s1 = ds["S1"].isel(time=0)
    assert float(s1.sel(uq_var="initial_state")) > 0.6
    assert float(s1.sel(uq_var="a.b")) < 0.2
    assert ds.attrs["labels"] == "initial_state: grimp, pohle"

    coded, labels = numeric_parameters(pd.DataFrame({"x": ["b", None, "a"], "y": [1, 2, 3]}))
    assert coded["x"].tolist()[::2] == [1.0, 0.0] and np.isnan(coded["x"][1])
    assert labels == {"x": ["a", "b"]}


def test_text_parameters_are_plotted_and_written(tmp_path):
    """
    The posterior histogram accepts a label column.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    csv = tmp_path / "uq.csv"
    pd.DataFrame({"uq": [0, 1, 2], "initial_state": ["grimp", "pohle", "grimp"], "a": [1.0, 2.0, 3.0]}).to_csv(
        csv, index=False
    )
    uq = pd.read_csv(csv).set_index("uq")
    plot_parameter_histograms(
        uq, {"initial_state": "state", "a": "a"}, pd.Series([5, 0, 1]), tmp_path / "hist.png", prior=True
    )
    assert (tmp_path / "hist.png").stat().st_size > 0


def test_the_weights_file_holds_the_labels(tmp_path, monkeypatch):
    """
    The flux importance sampling writes a label column read from CSV to NetCDF.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Leaves out the flux figure.
    """
    monkeypatch.setattr(importance_sampling_flux, "plot_fluxes", lambda *a, **k: None)
    csv = tmp_path / "uq.csv"
    csv.write_text("uq,initial_state,a\n0,grimp,1\n1,pohle,2\n")
    uq = importance_sampling_flux.load_uq_parameters(tmp_path, csv)
    ids = {"uq_id": ["0", "1"]}
    per_factor = {
        name: (("fudge_factor", "uq_id"), [values])
        for name, values in {"weights": [0.8, 0.2], "counts": [8, 2], "log_likelihood": [-1.0, -2.0]}.items()
    }
    weighted = xr.Dataset({**per_factor, "ess": ("fudge_factor", [1.5])}, coords={**ids, "fudge_factor": [1.0]})
    stats = xr.Dataset({"rmse": ("uq_id", [1.0, 2.0]), "n_instants": ("uq_id", [3, 3])}, coords=ids)
    importance_sampling_flux.write_region(
        "GIS",
        xr.Dataset(),
        xr.Dataset(),
        weighted,
        stats,
        uq_df=uq,
        variable="v",
        output_dir=tmp_path,
        window=(pd.Timestamp("2000-01-01"), pd.Timestamp("2001-01-01")),
    )
    with xr.open_dataset(tmp_path / "importance_sampling_v.nc") as ds:
        assert ds["initial_state"].values.tolist() == ["grimp", "pohle"]


def test_the_appendix_table_names_the_labels(tmp_path):
    """
    The workbook shows the label per member and the files behind each label.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    """
    root = tmp_path / "ppe"
    (root / "config").mkdir(parents=True)
    (root / "config" / "run.toml").write_text(CONFIG.read_text())
    (root / "uq").mkdir()
    (root / "uq" / "uq.toml").write_text(LINKED)
    pd.DataFrame(
        {
            "set_counter": ["P001", "P002"],
            "ism_member_id": ["m001", "m002"],
            "forcing_member_id": "f001",
            "esm_id": "OCX",
            "experiment_id": "ocx",
            "set_id": "PPE",
            "uq_draw": [0, 1],
            "initial_state": ["grimp", "pohle"],
            "calving.vonmises_calving.sigma_max": [4e5, 5e5],
        }
    ).to_csv(root / MEMBERS_CSV, index=False)
    posterior = tmp_path / "posterior.csv"
    pd.DataFrame({"x": [1.0]}).to_csv(posterior)
    book = openpyxl.load_workbook(build_table(root, tmp_path / "t.xlsx", posterior_file=posterior))
    members = [cell for row in book["Members"].iter_rows(values_only=True) for cell in row]
    assert "grimp" in members and "pohle" in members
    (prior,) = [r for r in book["Priors"].iter_rows(values_only=True) if r[0] == "initial_state"]
    assert prior[1] == "choice that sets boot_file, obs_file, regrid_file together"
    assert "pohle: boot_file=boot_pohle.nc" in prior[6]
    assert prior[12] is None
