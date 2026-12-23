# Command-line interface

Every CLI is installed as a console script by `pip install -e .` and is also
runnable as `python -m <module>`. The full list lives in
`pyproject.toml`'s `[project.scripts]`.

## Glacier

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `pism-glacier-prepare`
  - Bootstrap a glacier study (RGI download, complex IDs, base inputs). Takes
    an optional list of glacier-ID CSVs to scope the run to a study area.
* - `pism-glacier-stage`
  - Stage all PISM inputs for one RGI ID.
* - `pism-glacier-run-forward`
  - Stage inputs and render a forward run script.
* - `pism-glacier-run-inverse`
  - Stage inputs and render an inverse run script (init → inversion → main
    run, see below).
* - `pism-glacier-execute`
  - Execute a pre-rendered run script.
* - `pism-glacier-postprocess`
  - Clip and aggregate spatial output (TOML-driven, legacy — the run scripts
    now emit `pism-postprocess-scalar` instead).
* - `pism-glacier-mip4`
  - Build the per-region `RGI7_NN` aggregate complexes and shared inputs for
    GlacierMIP4.
* - `pism-glacier-importance-sampling`
  - Weigh every glacier UQ ensemble of a project against its observed
    elevation change (`dh_*.nc` against the staged `obs_<rgi_id>.nc`):
    Gaussian likelihood weights, resampling counts and effective sample
    size per fudge factor, a plain and a block-bootstrap RMSE ranking with
    the members tied with the best, and posterior histograms of the UQ
    parameters from the run's `uq.csv`. Per-glacier outputs go to
    `<rgi_id>/`, the joint posterior over all glaciers (summed
    log-likelihoods of the shared members) to `joint/`, summary tables to
    the top level. `--variable SIM:OBS[:OBS_STD]` selects other fields;
    `--reduction blocks|mean|sum` sets how the likelihood collapses the
    cells (one independent sample per decorrelation-length block by default)
    and `--acf-threshold` the autocorrelation level that sets the block side.
* - `pism-glacier-sensitivity-indices`
  - First-order Sobol and Borgonovo delta sensitivity indices of a scalar
    time series (`--target`, default `ice_mass`) to the UQ parameters, for
    every glacier complex of a project with processed `scalar_C_*` and
    `scalar_G_*` files: one set per complex and one per glacier of the
    complex, at every instant of the yearly-averaged series, with bootstrap
    confidence bands, computed on a process pool. Outputs go to `<rgi_id>/`
    (NetCDF, CSV, one figure per glacier) plus a top-level summary.
* - `pism-sensitivity-indices`
  - The same analysis for one set of processed scalar files given on the
    command line, with the run's `uq.csv` found above the files or given
    with `--uq-csv`.
* - `pism-profile-analysis`
  - Cost of the Blatter solve next to PISM's other components, and its breakdown
    into Newton-step phases and linear-algebra kernels, with the load balance
    across ranks, from the `profile_*.py` files written with `campaign.profile`.
    Takes profile files or run directories; writes CSVs, figures and `summary.md`.
* - `pism-s4f-report`
  - Run `pism-glacier-importance-sampling`, `pism-glacier-sensitivity-indices`,
    `pism-glacier-usgs-benchmark-glaciers` and `pism-glacier-usgs-benchmark-stakes`
    on a project, each into a
    sub-directory of `--output-path`, and write an HTML report in the layout
    of these docs with the Snow4Flow logo: `index.html` with one card per
    tool and a page per tool with its summary tables and every glacier's
    figures. A failing tool is reported with its traceback; `--skip` leaves
    one out and `--no-run` renders from outputs already on disk.
* - `pism-glacier-usgs-benchmark-glaciers`
  - Download the USGS benchmark-glacier mass balances, match each glacier to
    its RGI v7 ID, convert to Gt/yr and plot against any `scalar_G_*.nc`
    found under a run directory. Monthly model output additionally gives
    modelled winter and summer balances, integrated over the release's own
    measured season dates. Outputs go to `<rgi_id>/` sub-directories.
* - `pism-glacier-usgs-benchmark-stakes`
  - Compare the release's stake measurements (`bw`, `ba`, sub-seasonal `db`)
    with the surface mass balance PISM's monthly `spatial_*.nc` output gives at
    each stake's location: one multi-panel figure, a modelled-vs-observed
    scatter, balance-elevation gradient plots per season with two-piece fits
    hinged at the ELA, and a NetCDF per glacier under `<rgi_id>/`, plus
    per-site and pooled skill scores.
* - `pism-glacier-usgs-benchmark-annual`
  - Plot the release's annual glacier-wide balances as bars with the
    cumulative balance and the latest year's rank and percentile, one figure
    per glacier (Fig. 2 of the USGS Benchmark Glaciers Executive Summary),
    plus a summary table. Observations only; no RGI matching.
* - `pism-glacier-usgs-generate-geopackage`
  - Write the USGS benchmark-glacier stake measurements (m w.e., typed
    dates) to a GeoPackage with `sites`, `stakes` and `subseasonal` layers.
```

The four USGS commands are described in {doc}`../features/usgs_benchmark`.

Both run commands take `RGI_ID CONFIG_FILE TEMPLATE_FILE` plus an *optional*
`UQ_FILE` positional: omit it for a single run, supply it to render one script
per ensemble member. `--data-path` points at a shared staging tree so several
experiments can reuse one staged copy of the inputs, while `--output-path`
keeps their outputs apart.

`pism-glacier-run-inverse` renders three PISM calls into one script:

1. the **init/prior** leg over `campaign.init_start`..`campaign.init_end` —
   required for an inverse run, since the inversion restarts from its state;
2. the **inversion** (`pismi`), writing the inverted `tauc` to
   `output/inverse/`;
3. the **main run** over the `[time]` span, restarting from the init state with
   that `tauc` regridded in and held fixed
   (`basal_yield_stress.model = "constant"`).

## Post-processing (all campaigns)

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `pism-postprocess-scalar`
  - Reduce a spatial file to per-region scalar sums.
* - `pism-postprocess-join`
  - Join the per-region files of a run's legs along time into one record:
    `pism-postprocess-join OUTFILE LEGFILE...`. See
    {doc}`../features/postprocessing`.
* - `pism-postprocess-spatial`
  - Extract per-region masked spatial fields, one file per region.
* - `pism-validate`
  - Sanity-check a staging directory's NetCDFs.
* - `pism-inverse-lcurve`
  - Plot the L-curve of a Tikhonov inversion ensemble and mark its corner,
    one curve per phase of an alternating co-inversion plus a combined
    figure. See {doc}`../greenland/inversion` for what the two axes mean.
* - `pism-inverse-plot`
  - Map an inversion ensemble field by field — the inverted field (`tauc` or
    `hardav`), the design variable `zeta`, and the velocity residual — one
    figure each, every member on one shared color scale. An alternating
    co-inversion gets a figure per phase.
```

## ISMIP7 Greenland

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `pism-ismip7-greenland-prepare`
  - One-time prep for ISMIP7 Greenland inputs (BedMachine, observations,
    forcing, and one regional grid per glacier in `input/grids/`).
* - `pism-ismip7-greenland-add-basins`
  - Stamp the GrIS basin mask onto existing ocean forcing files without
    regenerating them.
* - `pism-ismip7-greenland-stage`
  - Stage inputs for a Greenland sub-domain.
* - `pism-ismip7-greenland-run-forward`
  - Render a forward run script (init leg + historical/projection legs).
* - `pism-ismip7-greenland-run-inverse`
  - Render an inverse run script (init → inversion → forward legs). See
    {doc}`../greenland/inversion` for choosing the Tikhonov penalty weight.
* - `pism-ismip7-greenland-observations`
  - Stage the observed Greenland mass balance (GRACE Tellus and Mankoff et
    al. 2021, per basin) into `output/observations/` beside a run's output.
* - `pism-ismip7-greenland-importance-sampling-dh`
  - Weigh an ensemble's members against observed thickness change (the
    `dh_*.nc` files against a staged Smith or Khan product): Gaussian
    likelihood weights, counts and effective sample size per fudge factor,
    error statistics and a block-bootstrap RMSE ranking, with a joint
    posterior over the products.
* - `pism-ismip7-greenland-importance-sampling-flux`
  - Weigh the members on a per-basin flux series instead: the `region_*.nc`
    files of `pism-ismip7-postprocess-flux` against the staged Mankoff mass
    balance. Both records are averaged onto calendar bins (`--freq MS|ME|YS|YE`),
    the bins either only partly covers are dropped, and the Gaussian
    likelihood runs over the bins inside `--start`/`--end` on the flux chosen
    with `--variable` (`mass_balance` by default; `surface_mass_balance`,
    `grounding_line_flux`, `basal_mass_balance`), for every `--fudge-factors`
    value. Per region: a flux figure (observed, prior and posterior bands),
    a posterior histogram of the run's `uq.csv` parameters, tables and a
    NetCDF file in `<region>/`; the basins' log-likelihoods are summed into
    `joint/`, and the summary goes to the top level.
* - `pism-ismip7-greenland-mass-balance`
  - Regional mass balance of a submission tree against Mankoff et al.
    (2021): opens the per-counter `acabf`, `libmassbfgr` and `ligroundf`
    files as one lazy ensemble on `(gcm_id, ssp_id)`, integrates them over
    the Mouginot basins in a single Dask pass, sums them into a mass balance
    and accumulates it from `--reference-year`. `--root` is the run's
    `output` directory in the bucket (`s3://…`, read anonymously; the
    default is built from `--bucket/--name/--project`) or a local copy of
    it; a cloud project's per-job directories are collected with a wildcard
    for the job id, `--root 's3://…/<project>/*/output'`. Writes
    `regional_mass_balance.{nc,csv,png}`; `--regions-file`
    replots from an earlier run. The functions are importable for notebook
    use (`pism_terra.ismip7.greenland.mass_balance`).
```

## KITP

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `pism-kitp-prepare`
  - Build the grid and stage common inputs for KITP.
* - `pism-kitp-stage`
  - Stage per-run inputs.
* - `pism-kitp-run`
  - Render the run script.
* - `pism-kitp-run-ensemble`
  - Render ensemble run scripts.
* - `pism-kitp-calibrate`
  - Calibrate a KITP surface mass balance ensemble against observed fields:
    `--obs-path OBS.nc` and the members' spatial files as arguments.
* - `pism-kitp-analyze`
  - Post-process KITP Greenland output into figures.
* - `pism-kitp-adjust-timeseries`
  - Trim spin-up from a KITP scalar timeseries and normalise it to its first
    year.
```

## Snow 4 Flow (S4F)

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `pism-s4f-planning`
  - Stage candidate S4F glaciers for mission planning.
```

## Tools

```{list-table}
:header-rows: 1
:widths: 35 65

* - Command
  - Purpose
* - `combine-crameri-colormaps`
  - Bundle Crameri colormaps for plotting.
```

```{admonition} TODO
- Add `--help` output verbatim for each command.
- Cross-link to the relevant Feature page per CLI.
```
