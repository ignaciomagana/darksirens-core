"""Sky-averaged catalog-based n(z) to be used as the selection integral's redshift prior.

The prior is a histogram of the catalog's galaxies, each weighted by its share of
its pixel's weight, normalized on ``[0, z_max]``, and interpolated linearly between bin
centers. It optionally replaces the per-pixel catalog prior of the injections and does not
change with cosmology.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from darksirens.analysis import DEFAULT_CATALOG_NZ_DZ


class CatalogNz(NamedTuple):
    """Tabulated catalog n(z).

    Attributes
    ----------
    z_centers : ndarray
        Bin centers.
    density : ndarray
        Normalized density at each bin center.
    z_max : float
        Upper edge of the density's support.
    """

    z_centers: np.ndarray
    density: np.ndarray
    z_max: float


def catalog_nz_density(zgals, wgals, ngals, *, z_max, dz=DEFAULT_CATALOG_NZ_DZ) -> CatalogNz:
    """Build the normalized n(z) of a padded catalog on ``[0, z_max]``.

    Parameters
    ----------
    zgals, wgals : array_like
        Galaxy redshifts and weights, one padded row per pixel.
    ngals : array_like
        Number of real galaxies in each row.
    z_max : float
        Upper edge of the histogram.
    dz : float, optional
        Bin width. The histogram has ``round(z_max / dz)`` equal bins.

    Returns
    -------
    CatalogNz
        Density of the galaxies that are real entries of their row, have a
        positive weight, and lie at or below ``z_max``.

    Raises
    ------
    ValueError
        If ``z_max`` or ``dz`` is not a finite positive number, ``dz`` is
        wider than ``z_max``, or no galaxy weight lies in ``[0, z_max]``.
    """
    z_max = float(z_max)
    dz = float(dz)
    if not (np.isfinite(z_max) and z_max > 0.0):
        raise ValueError(f"z_max must be a finite redshift > 0, got {z_max}")
    if not (np.isfinite(dz) and dz > 0.0):
        raise ValueError(f"dz must be > 0, got {dz}")
    if dz > z_max:
        raise ValueError(f"dz={dz} is wider than z_max={z_max}")
    n_bins = round(z_max / dz)

    # Read in data
    z = np.asarray(zgals)
    w = np.asarray(wgals)
    n = np.asarray(ngals)
    # Mask for non-padded galaxy entries with positive weight
    real = (np.arange(z.shape[1])[None, :] < n[:, None]) & (w > 0)
    # Total weight of each row, over all its real galaxies
    w_row_tot = np.where(real, w, 0.0).sum(axis=1)
    # Build the histogram of each real galaxy's share of its row, up to z_max
    keep = real & (z <= z_max)
    share = (w / np.where(w_row_tot > 0.0, w_row_tot, 1.0)[:, None])[keep]
    edges = np.linspace(0.0, z_max, n_bins + 1)
    hist, _ = np.histogram(z[keep], bins=edges, weights=share)
    # Return the normalized density
    return _normalized_density(edges, hist, z_max)


def tabulated_nz_density(z_edges, counts, *, z_max) -> CatalogNz:
    """Build the normalized n(z) on ``[0, z_max]`` from a supplied histogram.

    This function can be useful when the user passes only a part of the sky as
    a catalog (usually for memory reasons), but still needs an all-sky-averaged
    n(z) for the selection integral.

    Parameters
    ----------
    z_edges : array_like
        Bin edges, starting at 0.
    counts : array_like
        Weighted galaxy count of each bin, each galaxy weighted by its weight
        divided by the total weight of its pixel, as in :func:`catalog_nz_density`.
    z_max : float
        Upper edge of the density. Must be one of ``z_edges``; the bins
        above it are dropped.

    Returns
    -------
    CatalogNz
        Density of the histogram on ``[0, z_max]``.

    Raises
    ------
    ValueError
        If ``z_max`` is not a finite positive bin edge, or the bins below it
        hold no weight.
    """
    z_max = float(z_max)
    edges = np.asarray(z_edges, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if not (np.isfinite(z_max) and z_max > 0.0):
        raise ValueError(f"z_max must be a finite redshift > 0, got {z_max}")
    last = int(np.argmin(np.abs(edges - z_max)))
    if last < 1 or abs(edges[last] - z_max) > 1e-9:
        raise ValueError(
            f"z_max={z_max} is not a bin edge of the n(z) table, "
            f"which spans [{edges[0]}, {edges[-1]}]"
        )
    return _normalized_density(edges[: last + 1], counts[:last], z_max)


def _normalized_density(edges, hist, z_max) -> CatalogNz:
    """Normalize a weighted histogram to a density at the bin centers.

    Parameters
    ----------
    edges : ndarray
        Bin edges.
    hist : ndarray
        Weight in each bin.
    z_max : float
        Upper edge of the density, recorded in the result.

    Returns
    -------
    CatalogNz
        Density at the bin centers.

    Raises
    ------
    ValueError
        If the histogram holds no weight.
    """
    total = hist.sum()
    if not total > 0.0:
        raise ValueError(f"the n(z) histogram holds no galaxy weight in [0, {z_max}]")
    density = hist / (total * np.diff(edges))
    centers = 0.5 * (edges[1:] + edges[:-1])
    return CatalogNz(centers, density, z_max)


def log_catalog_nz_prior(z, nz: CatalogNz):
    """Evaluate the log of the interpolated catalog n(z) at any given ``z``.

    Parameters
    ----------
    z : array
        Redshifts.
    nz : CatalogNz
        Tabulated density.

    Returns
    -------
    array
        Log of the density interpolated linearly between bin centers, ``-inf``
        where it is zero and above ``nz.z_max``.
    """
    density = jnp.interp(z, jnp.asarray(nz.z_centers), jnp.asarray(nz.density))
    inside = (z <= nz.z_max) & (density > 0.0)
    # The inner where keeps the gradient finite where the density is zero.
    return jnp.where(inside, jnp.log(jnp.where(inside, density, 1.0)), -jnp.inf)


__all__ = [
    "DEFAULT_CATALOG_NZ_DZ",
    "CatalogNz",
    "catalog_nz_density",
    "log_catalog_nz_prior",
    "tabulated_nz_density",
]
