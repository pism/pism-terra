"""
PISM-TERRA entrypoint dispatcher for PISM-Cloud.
"""

import argparse
import os
import sys
import warnings
from importlib.metadata import entry_points
from netrc import netrc
from pathlib import Path


def main():
    """
    PISM-TERRA entrypoint dispatcher for PISM-Cloud.
    """
    # Derive the allowed processes from the package's actual console_scripts
    # entries so this dispatcher stays in sync when scripts are renamed/added
    # in pyproject.toml.
    eps = entry_points(group="console_scripts")
    pism_processes = sorted(
        {ep.name for ep in eps if ep.name.startswith("pism-") or ep.name == "combine-crameri-colormaps"}
    )

    parser = argparse.ArgumentParser(prefix_chars="+", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "++process",
        choices=pism_processes,
        help="Select the console_script entrypoint to use",  # as specified in `pyproject.toml`
    )
    process_builder = parser.add_argument_group(
        "PISM run selector", "Select a matching PISM process using the run domain and direction."
    )
    process_builder.add_argument("++domain")
    process_builder.add_argument("++direction")
    process_builder.add_argument("++run-name")

    args, unknowns = parser.parse_known_args()

    _has_process = args.process is not None
    _has_domain_direction = args.domain is not None and args.direction is not None

    # Exclusive or
    if (_has_process and _has_domain_direction) or (not _has_process and not _has_domain_direction):
        parser.error("Either ++process OR both ++domain and ++direction must be provided.")

    # partial input
    if not _has_domain_direction and (args.domain is not None or args.direction is not None):
        parser.error("Either ++domain or ++direction must be provided together.")

    if not _has_process:
        args.process = f"pism-{args.domain}-run-{args.direction}"

    if args.process not in pism_processes:
        parser.error(f" argument ++process invalid choice: {args.process} (choose from {pism_processes})")

    # Hand off credentials to ecmwf-datastores-client. It accepts either env
    # vars (ECMWF_DATASTORES_URL / ECMWF_DATASTORES_KEY) or ~/.ecmwfdatastoresrc.
    # We accept either CDS_API_* (legacy) or ECMWF_DATASTORES_* and write the
    # config file when the rc file isn't already present.
    cds_url = os.environ.get("ECMWF_DATASTORES_URL") or os.environ.get("CDS_API_URL")
    cds_key = os.environ.get("ECMWF_DATASTORES_KEY") or os.environ.get("CDS_API_KEY")
    if (cds_rc_file := Path.home() / ".ecmwfdatastoresrc").exists():
        if cds_url or cds_key:
            warnings.warn(
                "ECMWF Data Stores credentials provided in both environment variables "
                "and the `~/.ecmwfdatastoresrc` file. Preferring file."
            )
    elif cds_url and cds_key:
        cds_rc_file.write_text(f"url: {cds_url}\nkey: {cds_key}\n")

    netrc_file = Path.home() / ".netrc"
    netrc_file.touch(exist_ok=True)
    netrc_file.chmod(0o600)
    try:
        earthdata_host = "urs.earthdata.nasa.gov"
        if earthdata_host not in netrc(netrc_file).hosts:
            with netrc_file.open("a", encoding="utf-8") as nrc:
                nrc.write(
                    f"machine {earthdata_host} login {os.environ['EARTHDATA_USERNAME']} password {os.environ['EARTHDATA_PASSWORD']}\n"
                )
    except KeyError:
        print("Earthdata Login credentials must be provided in either the `~/.netrc` file or in environment variables.")
        raise

    (process_entry_point,) = {process for process in eps if process.name == args.process}

    # FIXME: This shouldn't be needed; need to reworks run + execute CLI  # pylint: disable=fixme
    if args.process.startswith("pism-glacier-run"):
        sys.argv = [args.process, args.run_name, *unknowns]
    elif args.process.startswith("pism-execute"):
        sys.argv = [args.process, *unknowns, "--run-name", args.run_name]
    else:
        warnings.warn(f"{args.process} doesn't support a run-name argument; ignoring")
        sys.argv = [args.process, *unknowns]

    print(f"sys.argv:: {sys.argv}")
    sys.exit(process_entry_point.load()())


if __name__ == "__main__":
    main()
