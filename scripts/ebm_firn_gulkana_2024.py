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
Run EBM-Firn at site B of Gulkana Glacier over the 2024 melt season.

The forcing and the measurements are those Wilson et al. (2026) validate
PEBSI with; ``scripts/ebm_firn_download_gulkana_2024.py`` fetches them, and
``scripts/ebm_firn_download_usgs.py`` the stake balance. See
:mod:`pism_terra.glacier.ebm_firn_gulkana_2024`. Example::

    python scripts/ebm_firn_gulkana_2024.py --measured-albedo
"""

from pism_terra.glacier.ebm_firn_gulkana_2024 import main

if __name__ == "__main__":
    main()
