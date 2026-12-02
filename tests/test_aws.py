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
Tests for :func:`pism_terra.aws.local_to_s3`.
"""

from __future__ import annotations

from pism_terra import aws


class FakeS3:
    """
    Record uploads to an empty bucket.
    """

    class exceptions:  # pylint: disable=invalid-name,too-few-public-methods
        """
        Stand-in for the client's exception namespace.
        """

        NoSuchKey = KeyError

    def __init__(self):
        """
        Start with no uploads.
        """
        self.uploaded: list[str] = []

    def get_paginator(self, _name):
        """
        Page through no objects.

        Parameters
        ----------
        _name : str
            Paginator name, ignored.

        Returns
        -------
        FakeS3
            Itself, whose ``paginate`` yields one empty page.
        """
        return self

    def paginate(self, **_kwargs):
        """
        Yield one empty page.

        Parameters
        ----------
        **_kwargs
            Bucket and prefix, ignored.

        Returns
        -------
        list of dict
            One page with no contents.
        """
        return [{}]

    def head_object(self, **_kwargs):
        """
        Find nothing.

        Parameters
        ----------
        **_kwargs
            Bucket and key, ignored.

        Raises
        ------
        KeyError
            Always, as the bucket is empty.
        """
        raise KeyError

    def upload_file(self, _path, _bucket, key, **_kwargs):
        """
        Record the key.

        Parameters
        ----------
        _path : str
            Local file, ignored.
        _bucket : str
            Bucket, ignored.
        key : str
            Destination key.
        **_kwargs
            Transfer config and extra args, ignored.
        """
        self.uploaded.append(key)


def test_raw_debris_tiles_are_not_uploaded(tmp_path, monkeypatch):
    """
    Upload the staged files but not the raw debris tiles cached beside them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest-provided scratch directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces the boto3 client.
    """
    glacier = tmp_path / "RGI2000-v7.0-C-01-04374"
    for rel in (
        "staging/debris/HMA_DTE_1.15149_hdts_m.tif",
        "staging/glo_90.nc",
        "input/debris_RGI2000-v7.0-C-01-04374.nc",
        "run_scripts/submit.sh",
    ):
        (glacier / rel).parent.mkdir(parents=True, exist_ok=True)
        (glacier / rel).write_text("x")
    fake = FakeS3()
    monkeypatch.setattr(aws.boto3, "client", lambda *args, **kwargs: fake)

    aws.local_to_s3(glacier, "bucket", "prefix")
    assert sorted(fake.uploaded) == [
        "prefix/input/debris_RGI2000-v7.0-C-01-04374.nc",
        "prefix/run_scripts/submit.sh",
        "prefix/staging/glo_90.nc",
    ]

    # Uploading the work directory above it leaves them out too.
    fake.uploaded.clear()
    aws.local_to_s3(tmp_path, "bucket", "prefix")
    assert not any("staging/debris" in key for key in fake.uploaded) and len(fake.uploaded) == 3
