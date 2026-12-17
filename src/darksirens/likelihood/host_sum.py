"""Host-sum PE estimator: Per-event evidences as a sum over drawn hosts.

The normal estimator averages over samples from the PE distribution and evaluates
the catalog prior at each sample's redshift. The host-sum method instead draws
sample redshifts from the catalog and evaluates the PE likelihood at each host's redshift.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from darksirens.selection.gw import log_evidence_and_mc_variance

from .event import _pe_chunk_plan

#: The maximum number of hosts x PE samples x events in memory at a time.
_HOST_CHUNK_ELEMS = 2.0e6
#: Default KDE bandwidth to use for constructing the PE distance likelihoods.
DEFAULT_HOST_KDE_BANDWIDTH = 0.15


@dataclass(frozen=True)
class HostSum:
    """Hold the settings of the host-sum PE estimator.

    Passing ``host_sum=HostSum()`` to ``bind_analysis`` turns the estimator on. 

    Attributes
    ----------
    n_draw : int, default 4000
        Number of hosts drawn per event.
    bandwidth : float, default 0.15
        Default KDE bandwidth to use for constructing the PE distance likelihoods.
    seed : int, default 0
        Random seed of the host draws. Not used when ``draws`` is given.
    draws : HostDraws, optional
        Precomputed host draws of shape ``(n_events, n_draw)``. By default
        the hosts are drawn when the analysis is bound.
    """

    n_draw: int = 4000
    bandwidth: float = DEFAULT_HOST_KDE_BANDWIDTH
    seed: int = 0
    draws: Any = None

    def __post_init__(self):
        if isinstance(self.n_draw, bool) or int(self.n_draw) < 1:
            raise ValueError(f"HostSum.n_draw must be a positive integer, got {self.n_draw!r}")
        object.__setattr__(self, "n_draw", int(self.n_draw))
        bandwidth = float(self.bandwidth)
        if not (math.isfinite(bandwidth) and bandwidth > 0.0):
            raise ValueError(f"HostSum.bandwidth must be > 0, got {self.bandwidth!r}")
        object.__setattr__(self, "bandwidth", bandwidth)
        object.__setattr__(self, "seed", int(self.seed))


def host_draws_digest(z, log_w, row) -> str:
    """Calculate the SHA-256 of the host draws for the run fingerprint.

    Parameters
    ----------
    z, log_w, row : array, shape (n_events, n_draw)
        Redshift, log weight, and catalog row of each draw.

    Returns
    -------
    str
        Hexadecimal digest of the three arrays.
    """
    h = hashlib.sha256()
    for array in (z, log_w, row):
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _inverse_kernel_width(dL_s, log_p_pe_s, bandwidth=DEFAULT_HOST_KDE_BANDWIDTH):
    """Calculate the inverse width of one event's distance kernel.

    Parameters
    ----------
    dL_s : array, shape (nsamp,)
        Luminosity distances of the event's PE samples.
    log_p_pe_s : array, shape (nsamp,)
        Log PE prior at each PE sample.
    bandwidth : float, default 0.15
        Kernel width as a fraction of the weighted standard deviation of ``dL_s``.

    Returns
    -------
    inv_h : float
        Inverse of the kernel width.
    """
    # Weight each sample by 1 / p_pe to remove the PE prior.
    log_w = -log_p_pe_s
    # Normalize the weights to sum to one.
    log_w = log_w - jax.scipy.special.logsumexp(log_w)
    w = jnp.exp(log_w)
    # Weighted mean and variance of the event's PE distances.
    mu = jnp.sum(w * dL_s)
    var = jnp.sum(w * (dL_s - mu) ** 2)
    # Kernel width h = bandwidth * weighted std; the floors avoid 1 / 0.
    return 1.0 / jnp.maximum(bandwidth * jnp.sqrt(jnp.maximum(var, 1e-12)), 1e-300)


def host_log_weights(
    z_host,
    log_w_host,
    row_host,
    dL_s,
    m1det_s,
    q_s,
    chieff_s,
    log_p_pe_s,
    row_s,
    pop_params,
    log_p_pop_fn,
    *,
    zgrid,
    dL_grid,
    pop_z_horizon=jnp.inf,
    kde_bandwidth=DEFAULT_HOST_KDE_BANDWIDTH,
    host_chunk=128,
    spin_s=None,
):
    """Calculate the log weights of one event's hosts and PE samples.

    Each host is paired with each PE sample in its catalog row (sky pixel).
    The log weight of a pair is

        log_pair = log_w_host - log(1 + z_host) - log_p_pe_s
                   - 0.5 * [(dL_at - dL_s) * inv_h]**2 + log_knorm + lp,

    where ``log_w_host`` is the host's log draw weight, ``z_host`` is its
    redshift, ``dL_at`` is its distance at this cosmology, ``dL_s`` and
    ``log_p_pe_s`` are the sample's distance and log PE prior, ``inv_h`` and
    ``log_knorm`` are the inverse width and log normalization of the Gaussian
    distance kernel, and ``lp`` is the log population model probability 
    evaluated at the host's redshift and the sample's masses and spins.
    
    Pairs in different rows have zero weight. A host's weight is the mean pair
    weight over all PE samples and a sample's weight is the mean over all hosts.

    Parameters
    ----------
    z_host : array, shape (n_draw,)
        Redshifts of the event's hosts.
    log_w_host : array, shape (n_draw,)
        Log draw weights of the host draws.
    row_host : array of int, shape (n_draw,)
        Catalog rows of the host draws.
    dL_s, m1det_s, q_s, chieff_s : array, shape (nsamp,)
        Luminosity distance, detector-frame primary mass, mass ratio, and
        effective spin of the event's PE samples.
    log_p_pe_s : array, shape (nsamp,)
        Log PE prior at each PE sample, ``+inf`` for an unusable sample.
    row_s : array of int, shape (nsamp,)
        Catalog row of each PE sample.
    pop_params : array
        Population parameter vector.
    log_p_pop_fn : callable
        Log population model, ``f(m1src, q, z, chieff, pop_params)``; it also
        takes ``spin=`` when ``spin_s`` is given.
    zgrid, dL_grid : array
        Redshift grid and the luminosity distance on it at the cosmology of
        this likelihood call (used to get each host's sampled distance).
    pop_z_horizon : float, default inf
        Redshift beyond which a host gets zero weight.
    kde_bandwidth : float, default 0.15
        KDE bandwidth associated with the PE distances.
    host_chunk : int, default 128
        Number of hosts evaluated at a time.
    spin_s : array, shape (nsamp, 4), optional
        Component spins ``(a1, a2, cost1, cost2)`` of the event's PE samples,
        for a population model that fits them.

    Returns
    -------
    ldw_host : array, shape (n_draw,)
        Log weight of each host, ``-inf`` for a host with zero weight.
    ldw_sample : array, shape (nsamp,)
        Log weight of each PE sample, ``-inf`` for one with zero weight.
    """
    # Distance of each host at the cosmology of this call.
    dL_at = jnp.interp(z_host, zgrid, dL_grid)

    # Inverse kernel width and the log normalization of the kernel.
    inv_h = _inverse_kernel_width(dL_s, log_p_pe_s, bandwidth=kde_bandwidth)
    log_knorm = jnp.log(inv_h) - 0.5 * math.log(2.0 * math.pi)

    # Host factors of the pair weights; zero for empty draws and beyond the horizon.
    supported = jnp.isfinite(log_w_host) & (z_host <= pop_z_horizon)
    log_host = jnp.where(supported, log_w_host, 0.0) - jnp.log1p(z_host)

    # Split the hosts into full chunks of ``chunk_size`` plus a remainder.
    n_h = z_host.shape[0]
    n_s = dL_s.shape[0]
    chunk_size = int(min(max(host_chunk, 1), n_h))
    n_full = n_h // chunk_size

    def _safe_log(x):
        """Return the log of a non-negative array, ``-inf`` at zero."""
        return jnp.where(x > 0.0, jnp.log(jnp.where(x > 0.0, x, 1.0)), -jnp.inf)

    def _sum_host_chunk(log_sample, chunk):
        """Sum the pair weights of one chunk of hosts, over samples and over hosts.

        A chunk is a set of consecutive hosts, each paired with all of the
        event's PE samples. Chunking keeps the full (n_draw, nsamp) array of pair
        weights out of memory.

        Parameters
        ----------
        log_sample : array, shape (nsamp,)
            Log of each PE sample's sum over the hosts of the earlier chunks.
        chunk : tuple of arrays, each of shape (chunk_size,)
            Redshift, distance, log host factor, catalog row, and support flag
            of the hosts in this chunk.

        Returns
        -------
        log_sample : array, shape (nsamp,)
            The input sums with this chunk's hosts added.
        log_host_sum : array, shape (chunk_size,)
            Log of each host's sum over all PE samples.
        """
        z_c, d_c, log_c, row_c, ok_c = chunk
        zz = z_c[:, None]
        # Source mass of each PE sample if the source sat at each host.
        m1src = m1det_s[None, :] / (1.0 + zz)
        z_b = jnp.broadcast_to(zz, m1src.shape)
        q_b = jnp.broadcast_to(q_s[None, :], m1src.shape)
        ce_b = jnp.broadcast_to(chieff_s[None, :], m1src.shape)
        # Evaluate the population model at each host's redshift and each
        # PE sample's source mass, mass ratio, and spin parameter(s).
        if spin_s is None:
            lp = log_p_pop_fn(m1src, q_b, z_b, ce_b, pop_params)
        else:
            spin_b = jnp.broadcast_to(spin_s[None, :, :], m1src.shape + spin_s.shape[-1:])
            lp = log_p_pop_fn(m1src, q_b, z_b, ce_b, pop_params, spin=spin_b)
        # Gaussian kernel in the host-to-sample distance offset.
        u = (d_c[:, None] - dL_s[None, :]) * inv_h
        log_pair = log_c[:, None] - log_p_pe_s[None, :] - 0.5 * u * u + log_knorm + lp
        # Keep the pairs of the same catalog row.
        keep = ok_c[:, None] & (row_c[:, None] == row_s[None, :]) & jnp.isfinite(log_pair)
        log_pair = jnp.where(keep, log_pair, -jnp.inf)
        # Subtract the largest log weight from weights (will prevent underflow later).
        # (We subsequently add top back later.)
        top = lax.stop_gradient(jnp.max(log_pair))
        top = jnp.where(jnp.isfinite(top), top, 0.0)
        pair = jnp.exp(log_pair - top)
        # Sum over this chunk's hosts and add the result to each sample's total.
        log_sample = jnp.logaddexp(log_sample, _safe_log(pair.sum(axis=0)) + top)
        # Sum over all the PE samples to get each host's total.
        log_host_sum = _safe_log(pair.sum(axis=1)) + top
        return log_sample, log_host_sum

    hosts = (z_host, dL_at, log_host, row_host, supported)
    log_sample = jnp.full(n_s, -jnp.inf)
    log_sample, full = lax.scan(
        _sum_host_chunk, log_sample,
        tuple(a[: n_full * chunk_size].reshape(n_full, chunk_size) for a in hosts),
    )
    ldw_host = full.reshape(-1)
    # Add the remainder of hosts.
    if n_h > n_full * chunk_size:
        remainder = tuple(a[n_full * chunk_size:] for a in hosts)
        log_sample, rest = _sum_host_chunk(log_sample, remainder)
        ldw_host = jnp.concatenate([ldw_host, rest])
    return ldw_host - math.log(n_s), log_sample - math.log(n_h)


def reduce_host_events(
    gw_pe,
    host_z,
    host_log_w,
    host_row,
    n_events: int,
    nsamp: int,
    pop_params,
    log_p_pop_fn,
    *,
    zgrid,
    dL_grid,
    pop_z_horizon=None,
    kde_bandwidth=DEFAULT_HOST_KDE_BANDWIDTH,
    pe_event_block: int | None = None,
):
    """Calculate each event's log evidence and its variance from the host draws.
    (Counterpart to the normal PE estimator's ``reduce_events``.)

    The variance adds two Monte-Carlo errors: that of the finite number of PE
    samples (from the scatter of the samples' weights) and that of the finite
    number of host draws (from the scatter of the hosts' weights). Each is
    calculated with the other set held fixed.

    Parameters
    ----------
    gw_pe : GWEvent
        PE samples of all events, ``nsamp`` per event.
    host_z : array, shape (n_events, n_draw)
        Redshifts of each event's hosts.
    host_log_w : array, shape (n_events, n_draw)
        Log draw weights of each event's hosts.
    host_row : array of int, shape (n_events, n_draw)
        Catalog rows of each event's hosts, numbered as ``gw_pe.pixels``.
    n_events : int
        Number of events.
    nsamp : int
        Number of PE samples per event.
    pop_params : array
        Population parameter vector.
    log_p_pop_fn : callable
        Function encoding a log population model, ``f(m1src, q, z, chieff, pop_params)``.
    zgrid, dL_grid : array
        Redshift grid and the luminosity distance on it at the cosmology of
        this likelihood call.
    pop_z_horizon : float, optional
        Redshift beyond which a host gets zero weight.
    kde_bandwidth : float, default 0.15
        KDE bandwidth of the PE distances, as a fraction of their weighted spread.
    pe_event_block : int, optional
        Number of events evaluated at a time. Defaults to all at once.

    Returns
    -------
    event_lls : array, shape (n_events,)
        Log evidence of each event.
    event_vars : array, shape (n_events,)
        Monte-Carlo variance of each log evidence.
    """
    n_host = int(host_z.shape[1])
    if tuple(host_z.shape) != (n_events, n_host) or host_log_w.shape != host_z.shape:
        raise ValueError(
            f"host draws must be ({n_events}, n_draw) arrays, got {host_z.shape} "
            f"and {host_log_w.shape}"
        )
    # Events per block and hosts per chunk so one chunk fits the memory budget.
    pe_block = n_events if pe_event_block is None else min(pe_event_block, n_events)
    host_chunk = max(1, int(_HOST_CHUNK_ELEMS / max(pe_block * nsamp, 1)))
    # Redshift horizon beyond which a host gets zero weight.  If None, no horizon is applied.
    horizon = jnp.inf if pop_z_horizon is None else pop_z_horizon

    # Log PE prior of each sample; +inf gives an unusable sample zero weight.
    pwt = gw_pe.prior_wt
    usable = gw_pe.valid & (pwt > 0.0)
    log_p_pe = jnp.where(usable, jnp.log(jnp.where(usable, pwt, 1.0)), jnp.inf)

    def _reduce_host_block(ev0, m: int):
        """Evaluate the ``m`` events starting at event ``ev0``."""
        # Slice the host arrays by event and the flat PE arrays to (m, nsamp).
        per_host = lambda arr: lax.dynamic_slice_in_dim(arr, ev0, m)
        per_ev = lambda arr: lax.dynamic_slice_in_dim(arr, ev0 * nsamp, m * nsamp).reshape(
            m, nsamp
        )
        # Grab individual spins of each PE sample if the population model fits them instead of chieff.
        spin = None if gw_pe.spin is None else lax.dynamic_slice_in_dim(
            gw_pe.spin, ev0 * nsamp, m * nsamp
        ).reshape(m, nsamp, -1)
        # Log weights of every host, (m, n_draw), and PE sample, (m, nsamp).
        ldw_host, ldw_sample = jax.vmap(
            lambda zz, lw, rr, dl, m1, qq, ce, lpe, rs, sp: host_log_weights(
                zz, lw, rr, dl, m1, qq, ce, lpe, rs, pop_params, log_p_pop_fn,
                zgrid=zgrid, dL_grid=dL_grid, pop_z_horizon=horizon,
                kde_bandwidth=kde_bandwidth, host_chunk=host_chunk, spin_s=sp,
            )
        )(
            per_host(host_z), per_host(host_log_w), per_host(host_row), per_ev(gw_pe.dL),
            per_ev(gw_pe.m1det), per_ev(gw_pe.q), per_ev(gw_pe.chieff), per_ev(log_p_pe),
            per_ev(gw_pe.pixels), spin,
        )
        # Both averages give the same type of log evidence; add their variances.
        ll, var_host = jax.vmap(lambda w: log_evidence_and_mc_variance(w, n_host))(ldw_host)
        _, var_sample = jax.vmap(lambda w: log_evidence_and_mc_variance(w, nsamp))(ldw_sample)
        return ll, var_host + var_sample

    # Split the events into full blocks plus a remainder.
    n_full, rem, overlap_tail = _pe_chunk_plan(n_events, pe_block)

    def _host_block_scan(_, ev0):
        """Evaluate one full block of events as a scan step."""
        return None, _reduce_host_block(ev0, pe_block)

    parts = []
    if overlap_tail:
        # Cover the remainder with one more full block that ends at the last
        # event, and keep only its last ``rem`` events.
        starts = jnp.asarray([i * pe_block for i in range(n_full)] + [n_events - pe_block])
        _, stacked = lax.scan(_host_block_scan, None, starts)
        parts.append(
            jax.tree_util.tree_map(
                lambda a: a[:n_full].reshape((n_full * pe_block,) + a.shape[2:]), stacked
            )
        )
        parts.append(jax.tree_util.tree_map(lambda a: a[n_full, pe_block - rem:], stacked))
    else:
        # Run the full blocks, then the remainder as a smaller block.
        if n_full == 1:
            parts.append(_reduce_host_block(0, pe_block))
        elif n_full > 1:
            _, stacked = lax.scan(_host_block_scan, None, jnp.arange(n_full) * pe_block)
            parts.append(
                jax.tree_util.tree_map(
                    lambda a: a.reshape((n_full * pe_block,) + a.shape[2:]), stacked
                )
            )
        if rem > 0:
            parts.append(_reduce_host_block(n_full * pe_block, rem))

    event_lls = jnp.concatenate([part[0] for part in parts])
    event_vars = jnp.concatenate([part[1] for part in parts])
    return event_lls, event_vars


__all__ = [
    "DEFAULT_HOST_KDE_BANDWIDTH",
    "HostSum",
    "host_draws_digest",
    "host_log_weights",
    "reduce_host_events",
]
