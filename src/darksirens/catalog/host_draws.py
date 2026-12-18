"""Construct a fixed set of host draws for the host-sum PE estimator.

:mod:`darksirens.likelihood.host_sum` evaluates the draws.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np

from darksirens.cosmology import distances


class HostDraws(NamedTuple):
    """Hold the host draws of every event.

    Attributes
    ----------
    z : array, shape (n_events, n_draw)
        Redshift of each drawn host.
    log_w : array, shape (n_events, n_draw)
        Log of each drawn galaxy's share of its row's catalog weight, divided
        by its draw probability (see :func:`build_host_draws`); ``-inf`` for an
        event with no host in its window.
    row : array of int, shape (n_events, n_draw)
        Catalog row of each drawn host, numbered as the ``sample_to_row`` given
        to :func:`build_host_draws`.
    n_available : array, shape (n_events,)
        Number of catalog galaxies each event's hosts were drawn from.
    """

    z: np.ndarray
    log_w: np.ndarray
    row: np.ndarray
    n_available: np.ndarray


def _cosmo_bounds_corners(cosmo_bounds):
    """Return the corners of the sampled cosmology range.

    Parameters
    ----------
    cosmo_bounds : dict
        Range ``(lo, hi)`` of each of H0, Om0, w0, and wa, with ``lo == hi``
        for a fixed parameter.

    Returns
    -------
    list of dict
        One cosmology per corner, at most 16.
    """
    axes = [(lo,) if lo == hi else (lo, hi) for lo, hi in cosmo_bounds.values()]
    return [dict(zip(cosmo_bounds, c)) for c in itertools.product(*axes)]


def _corner_distance_tables(cosmo_bounds, n_z=30000):
    """Tabulate the luminosity distance on a redshift grid at every corner.

    Parameters
    ----------
    cosmo_bounds : dict
        Range ``(lo, hi)`` of each cosmology parameter (see :func:`_cosmo_bounds_corners`).
    n_z : int, default 30000
        Number of redshift grid points.

    Returns
    -------
    z : array, shape (n_z,)
        Redshift grid.
    corner_dL : list of array
        Luminosity distance on ``z`` at each corner.
    """
    z = np.linspace(1e-6, float(distances.zMax), n_z)
    return z, [
        np.asarray(distances.dL_of_z(z, c["H0"], c["Om0"], c["w0"], c["wa"]))
        for c in _cosmo_bounds_corners(cosmo_bounds)
    ]


def _host_z_window(dL_event, z, corner_dL, z_max=None, margin=0.0):
    """Calculate the redshift range one event's hosts are drawn from.

    Parameters
    ----------
    dL_event : array
        PE luminosity distances of the event.
    z : array
        Redshift grid of ``corner_dL``.
    corner_dL : list of array
        Luminosity distance on ``z`` at each corner of the cosmology range.
    z_max : float, optional
        Upper limit on the range.
    margin : float, default 0
        Distance added on each side of the range of PE distances.

    Returns
    -------
    z_lo, z_hi : float
        Lowest and highest redshift that the event's PE distances, widened by
        ``margin``, reach at any corner.
    """
    d_lo = float(np.min(dL_event)) - margin
    d_hi = float(np.max(dL_event)) + margin
    z_lo = min(float(np.interp(d_lo, dL, z)) for dL in corner_dL)
    z_hi = max(float(np.interp(d_hi, dL, z)) for dL in corner_dL)
    if z_max is not None:
        z_hi = min(z_hi, float(z_max))
    return max(0.0, z_lo), z_hi


def build_host_draws(
    zgals,
    wgals,
    ngals,
    sample_to_row,
    dL,
    cosmo_bounds,
    n_events,
    nsamp,
    *,
    n_draw=4000,
    z_max=None,
    seed=0,
    prior_wt=None,
    bandwidth=0.15,
) -> HostDraws:
    """Draw each event's hosts in proportion to sky posterior times catalog weight.

    Parameters
    ----------
    zgals, wgals : array, shape (n_rows, n_max)
        Redshift and weight of the galaxies in each catalog row (sky pixel),
        padded so that every pixel has the same number of elements.
    ngals : array, shape (n_rows,)
        Number of real (unpadded) galaxies in each row.
    sample_to_row : array, shape (n_events * nsamp,)
        Catalog row of each PE sample.
    dL : array, shape (n_events, nsamp) or flat
        PE luminosity distances.
    cosmo_bounds : dict
        Range ``(lo, hi)`` of each of H0, Om0, w0, and wa, with ``lo == hi``
        for a fixed parameter.
    n_events : int
        Number of events.
    nsamp : int
        Number of PE samples per event.
    n_draw : int, default 4000
        Number of hosts drawn per event.
    z_max : float, optional
        Upper limit on every event's redshift window, such as a population
        horizon.
    seed : int, default 0
        Random seed of the draws.
    prior_wt : array, shape (n_events * nsamp,), optional
        PE prior density at each PE sample. Defaults to a uniform prior.
    bandwidth : float, default 0.15
        KDE bandwidth of the host sum, as a fraction of the weighted standard
        deviation of the event's PE distances. Each event's window is widened
        by 4 kernel widths.

    Returns
    -------
    HostDraws
        Redshifts, log weights, catalog rows, and available-galaxy counts of
        the draws.
    """
    # Convert inputs to arrays and check them.
    zg = np.asarray(zgals)
    wg = np.asarray(wgals)
    ng = np.asarray(ngals, dtype=np.int64)
    s2r = np.asarray(sample_to_row, dtype=np.int64).reshape(n_events, nsamp)
    dL = np.asarray(dL, dtype=np.float64).reshape(n_events, nsamp)
    n_draw = int(n_draw)
    if n_draw < 1:
        raise ValueError(f"n_draw must be >= 1, got {n_draw}")
    # Uniform PE weight if none is given.
    if prior_wt is None:
        w_pe = np.ones((n_events, nsamp), dtype=np.float64)
    # Read in PE weight if given.
    else:
        p_pe = np.asarray(prior_wt, dtype=np.float64).reshape(n_events, nsamp)
        usable = p_pe > 0.0
        w_pe = np.where(usable, 1.0 / np.where(usable, p_pe, 1.0), 0.0)

    # Values for an event that gets no hosts.
    z_host = np.zeros((n_events, n_draw), dtype=np.float64)
    log_w_host = np.full((n_events, n_draw), -np.inf, dtype=np.float64)
    row_host = np.zeros((n_events, n_draw), dtype=np.int64)
    n_avail = np.zeros(n_events, dtype=np.int64)
    # Precompute the redshift grid and luminosity distances at the corners of the cosmology prior.
    z_tab, corner_dL = _corner_distance_tables(cosmo_bounds)

    rng = np.random.default_rng(seed)
    for i in range(n_events):
        # Catalog rows the event touches
        rows, inverse = np.unique(s2r[i], return_inverse=True)
        # The PE weight contained in each row.
        p_row = np.bincount(inverse.ravel(), weights=w_pe[i], minlength=rows.size)
        if not p_row.sum() > 0.0:
            continue
        p_row = p_row / p_row.sum()
        # Width of the host sum's distance kernel for this event.
        w = w_pe[i] / w_pe[i].sum()
        h = bandwidth * np.sqrt(np.sum(w * (dL[i] - np.sum(w * dL[i])) ** 2))
        # Redshift window that the PE distances reach anywhere in the cosmology prior,
        # widened by 4 kernel widths so that no host with kernel weight is left out.
        z_lo, z_hi = _host_z_window(dL[i], z_tab, corner_dL, z_max=z_max, margin=4.0 * h)
        if not z_hi > z_lo:
            continue
        zr = zg[rows]
        # Catalog weight w_gal of each real (unpadded) galaxy.
        real = np.arange(zr.shape[1])[None, :] < ng[rows][:, None]
        w_gal = np.where(real, np.maximum(wg[rows], 0.0), 0.0)
        # Total weight w_row_tot of each row.
        w_row_tot = w_gal.sum(axis=1)
        # Keep the galaxies in the window, in rows with PE weight.
        m = (zr >= z_lo) & (zr <= z_hi) & (w_gal > 0.0) & (p_row > 0.0)[:, None]
        if not m.any():
            continue
        # Draw probability of each galaxy before normalization: p_row * w_gal / w_row_tot.
        prob = (w_gal * (p_row / np.where(w_row_tot > 0.0, w_row_tot, 1.0))[:, None])[m]
        # In-window redshifts
        z_i = zr[m]
        # Index into rows of each in-window galaxy
        k_i = np.broadcast_to(np.arange(rows.size)[:, None], zr.shape)[m]
        n_avail[i] = z_i.size
        # Normalize over the window and draw with replacement.
        total = prob.sum()
        idx = rng.choice(z_i.size, size=n_draw, p=prob / total)
        z_host[i] = z_i[idx]
        row_host[i] = rows[k_i[idx]]
        # Divide out p_row from the importance weight since this will enter in the likelihood.
        # (We only used p_row to begin with for efficiency. It puts more draws in the rows
        # that hold most of the event's PE weight, which lowers the Monte Carlo noise.)
        log_w_host[i] = np.log(total / p_row[k_i[idx]])

    return HostDraws(z=z_host, log_w=log_w_host, row=row_host, n_available=n_avail)


__all__ = ["HostDraws", "build_host_draws"]
