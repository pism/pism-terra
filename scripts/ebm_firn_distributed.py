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
Run EBM-Firn on every ice cell of a glacier's grid with daily CARRA2.

See :mod:`pism_terra.glacier.ebm_firn_distributed`. Example::

    python scripts/ebm_firn_distributed.py carra2_daily_<rgi_id>_2003_2004.nc \
        bootfile_forcing_mask_all_<rgi_id>.nc --start 2003-10-01 --end 2004-10-01
"""

from pism_terra.glacier.ebm_firn_distributed import main

if __name__ == "__main__":
    main()
