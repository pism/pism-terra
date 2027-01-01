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
Run EBM-Firn at mass-balance stakes of Wolverine Glacier with the USGS station weather.

The work is done by :mod:`pism_terra.glacier.ebm_firn_stakes`, which says how
the weather of the two stations is moved to a stake. Example::

    python scripts/ebm_firn_wolverine_stakes.py --stakes N C --year 2018 --output-dir ebm_firn_wolverine

``--help`` lists the options; ``--weather`` is the folder with the stations'
files, by default ``usgs_benchmark/weather/wolverine``.
"""

from pism_terra.glacier.ebm_firn_stakes import WOLVERINE, main

if __name__ == "__main__":
    main(WOLVERINE)
