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
Run EBM-Firn over the summer at mass-balance stakes of Storglaciaren, Sweden.

The weather is that of the station on the glacier, run by Tarfala Research
Station from spring to autumn, and the stakes are those of the WGMS
database; ``scripts/ebm_firn_download_storglaciaren.py`` fetches both. Each run
starts on the stake's spring date with its measured winter snow and ends on
its fall date; see :mod:`pism_terra.glacier.ebm_firn_wgms_stakes`. Example::

    python scripts/ebm_firn_storglaciaren_stakes.py --stakes 15C 15S1 --year 2020

Stake 15C stands at the weather station. Winter balances are in the database
from 2020; for an earlier year give one with ``--winter-balance``.
"""

from pism_terra.glacier.ebm_firn_wgms_stakes import STORGLACIAREN, main

if __name__ == "__main__":
    main(STORGLACIAREN)
