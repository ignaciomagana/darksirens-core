"""Inference-time loading of standardized pixelated galaxy catalogs.

Raw survey ingestion, masks, depth-map construction, survey-column semantics,
and selection-function fitting belong to ``darksirens-surveys``. This module
consumes only the frozen standardized HDF5 representation used by inference.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .types import GalaxyCatalog, check_survey_depth, row_blocks, validate_catalog


@dataclass(frozen=True)
class CatalogStore:
    """Standardized catalog plus structural metadata needed for model assembly."""

    path: str
    nside: int
    z_depth: float | None
    catalog: GalaxyCatalog


def _row_z_sort_order(zgals, ngals):
    z = np.asarray(zgals)
    ng = np.asarray(ngals)
    real = np.arange(z.shape[1])[None, :] < ng[:, None]
    key = np.where(real, z, np.inf)
    return np.argsort(key, axis=1, kind="stable")


def _sort_rows_by_z(zgals, dzgals, wgals, ngals):
    order = _row_z_sort_order(zgals, ngals)

    def take(array):
        return np.take_along_axis(np.asarray(array), order, axis=1)

    z_sorted = take(zgals)
    ng = np.asarray(ngals)
    cols = np.arange(1, z_sorted.shape[1])[None, :]
    ok = (np.diff(z_sorted, axis=1) >= 0) | (cols >= ng[:, None])
    if not bool(np.all(ok)):
        raise AssertionError(
            "row z-sort invariant violated after sorting (NaN redshifts or "
            "real galaxies outside the ngal prefix?)"
        )
    return z_sorted, take(dzgals), take(wgals), ng


def _require_file_contract(path, nside, zgals, dzgals, wgals, ngals, pixel_ids=None):
    """Refuse a file whose rows cannot be the HEALPix pixels its ``nside`` names.

    Row ``r`` of the file is RING pixel ``r``, so the file may hold at most
    ``12 * nside**2`` rows. More rows mean a wrong ``nside`` attribute (the
    samples would be matched to the wrong rows) or rows nothing can read. A
    file with fewer rows covers only the first pixels of its sky and binds
    only when no sample falls beyond them, so it is accepted with a warning.
    With ``pixel_ids`` row ``r`` is pixel ``pixel_ids[r]`` instead: the ids
    must be distinct integers in ``[0, 12 * nside**2)``, and a subset of the
    sky is the intent, so it does not warn.
    The arrays are then checked with :func:`validate_catalog`, the checks
    that do not depend on the model. A negative redshift of a real galaxy
    warns: the kernel is defined for it (it is truncated at zero) and
    blueshifted nearby galaxies are real, but it is more often a placeholder
    that was counted as a galaxy.
    """
    if nside < 1:
        raise ValueError(f"{path}: nside attribute must be a positive integer, got {nside}")
    try:
        validate_catalog(
            GalaxyCatalog(
                np.pi / (3.0 * nside * nside), zgals, dzgals, wgals, ngals, pixel_ids
            )
        )
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    n_rows = int(zgals.shape[0])
    n_pix = 12 * nside * nside
    if pixel_ids is not None and pixel_ids.size:
        lo, hi = int(pixel_ids.min()), int(pixel_ids.max())
        if lo < 0 or hi >= n_pix:
            raise ValueError(
                f"{path}: pixel_ids span [{lo}, {hi}] but nside={nside} has "
                f"pixels 0..{n_pix - 1}"
            )
    if n_rows > n_pix:
        raise ValueError(
            f"{path}: {n_rows} rows but nside={nside} has only {n_pix} pixels "
            "(row r is HEALPix RING pixel r); the nside attribute is wrong or "
            "the file holds surplus rows"
        )
    if pixel_ids is None and n_rows < n_pix:
        warnings.warn(
            f"{path}: {n_rows} rows for nside={nside} ({n_pix} pixels); the rows "
            f"are read as RING pixels 0..{n_rows - 1} and a GW sample in any other "
            "pixel fails at bind. Check the nside attribute if the file was meant "
            "to cover the sky.",
            UserWarning,
            stacklevel=3,
        )
    cols = np.arange(zgals.shape[1])[None, :]
    n_negative, z_min = 0, 0.0
    for rows in row_blocks(n_rows, zgals.shape[1]):
        z_real = zgals[rows][cols < ngals[rows, None]]
        negative = z_real[z_real < 0.0]
        if negative.size:
            n_negative += int(negative.size)
            z_min = min(z_min, float(negative.min()))
    if n_negative:
        warnings.warn(
            f"{path}: {n_negative} real galaxies have a negative redshift "
            f"(minimum {z_min:.6g}); each galaxy's redshift distribution is "
            "truncated at zero and renormalised, so one within a few kernel "
            "widths of zero stays a host near z = 0, while binding refuses one "
            "farther below (where the normalisation fails and its sky row would "
            "lose every host).",
            UserWarning,
            stacklevel=3,
        )


def load_catalog(path, *, sort_rows_by_z=True) -> CatalogStore:
    """Load the frozen standardized pixelated-catalog inference contract.

    The consumed HDF5 surface is intentionally small: ``nside``, optional
    ``z_depth``, the padded ``zgals``, ``dzgals``, ``wgals``, ``ngals``
    arrays and, for a pixel-subset catalog, an optional ``pixel_ids`` dataset
    giving each row's global HEALPix id (absent means row ``r`` is pixel
    ``r``). Rows are stably sorted over the real-galaxy prefix by default,
    matching the frozen inference loader. Arrays stay on the host; later model
    construction decides what is transferred to an accelerator.

    A ``ValueError`` is raised for a file with more rows than ``12 * nside**2``,
    for a ``z_depth`` attribute that is not a finite redshift above zero, and
    for arrays :func:`validate_catalog` refuses (duplicate ``pixel_ids``
    among them), and for ``pixel_ids`` outside the sky of ``nside``. Fewer rows
    than pixels without ``pixel_ids``, and a
    negative redshift of a real galaxy, emit a ``UserWarning``. The checks
    that depend on the model are made at bind, not here: a real galaxy beyond
    the redshift grid or too many kernel widths below zero, and a ``z_depth``
    beyond the grid, load without error and are refused by
    :func:`darksirens.runtime_binding.bind_analysis`.
    """
    path = Path(path)
    with h5py.File(path, "r") as handle:
        nside = int(handle.attrs["nside"])
        z_depth = (
            float(handle.attrs["z_depth"])
            if "z_depth" in handle.attrs
            else None
        )
        zgals = np.asarray(handle["zgals"])
        ngals = np.asarray(handle["ngals"])
        dzgals = np.asarray(handle["dzgals"])
        wgals = np.asarray(handle["wgals"])
        pixel_ids = np.asarray(handle["pixel_ids"]) if "pixel_ids" in handle else None

    try:
        z_depth = check_survey_depth(z_depth)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    _require_file_contract(path, nside, zgals, dzgals, wgals, ngals, pixel_ids)
    if pixel_ids is not None:
        pixel_ids = pixel_ids.astype(np.int64, copy=False)
    if sort_rows_by_z:
        zgals, dzgals, wgals, ngals = _sort_rows_by_z(
            zgals, dzgals, wgals, ngals
        )

    # HEALPix pixels all have area 4*pi/(12*nside^2). Avoid a runtime healpy
    # dependency in core for this geometry identity.
    apix = np.pi / (3.0 * nside * nside)
    catalog = GalaxyCatalog(
        apix=apix,
        zgals=zgals,
        dzgals=dzgals,
        wgals=wgals,
        ngals=ngals,
        unique_pixels=pixel_ids,
    )
    return CatalogStore(
        path=str(path),
        nside=nside,
        z_depth=z_depth,
        catalog=catalog,
    )
