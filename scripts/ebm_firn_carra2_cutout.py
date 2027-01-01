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
Cut daily CARRA2 out around the glaciers EBM-Firn is run at.

Reads the yearly pan-Arctic files of ``pism-download`` and writes one small
NetCDF per RGI7 complex, over the domain ``pism-glacier-stage`` gives it.
See :mod:`pism_terra.glacier.ebm_firn_carra2`. Run it where the downloads are::

    python scripts/ebm_firn_carra2_cutout.py --years 2003 2004 ~/storstrommen/terra/s4f-data/carra2/daily
"""

from pism_terra.glacier.ebm_firn_carra2 import main

if __name__ == "__main__":
    main()
