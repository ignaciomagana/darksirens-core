"""Catalog-free and ordinary-catalog hierarchical siren likelihoods."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from darksirens.cosmology.distances import (
    dL_of_z,
    z_of_dL_precomputed,
    zgrid as distance_zgrid,
)
from darksirens.cosmology.parameters import CosmologyParameters
from darksirens.cosmology.volume import log_comoving_volume_prior
from darksirens.gw.types import GWEvent
from darksirens.population import pop_model_parser
from darksirens.population.angular import get_angular_model
from darksirens.selection.catalog_nz import log_catalog_nz_prior
from darksirens.selection.gw import (
    DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    DEFAULT_SELECTION_MC_CORRECTION,
    compute_selection_term,
    selection_log_correction,
)

from .event import reduce_pe_events
from .host_sum import DEFAULT_HOST_KDE_BANDWIDTH, reduce_host_events
from .weights import log_sample_weight, log_sample_weight_branches, prepare_population


class SpectralLikelihoodDiagnostics(NamedTuple):
    """Fixed-theta pieces of the spectral-siren hierarchical likelihood."""

    log_likelihood: jnp.ndarray
    event_log_evidence: jnp.ndarray
    event_mc_variance: jnp.ndarray
    log_mu: jnp.ndarray
    n_eff: jnp.ndarray
    selection_log_correction: jnp.ndarray


class CatalogLikelihoodDiagnostics(NamedTuple):
    """Fixed-theta pieces of an ordinary catalog/bright-siren likelihood."""

    log_likelihood: jnp.ndarray
    event_log_evidence: jnp.ndarray
    event_mc_variance: jnp.ndarray
    log_mu: jnp.ndarray
    n_eff: jnp.ndarray
    selection_log_correction: jnp.ndarray


def _angular_log_weight_fn(
    angular_model: str,
    angular_params,
    dL_grid,
    dL_lo,
    dL_hi,
    H0=None,
):
    """Return frozen ``log g(nhat,z(dL))`` weighting, or ``None`` for isotropy.

    The isotropic branch deliberately returns ``None`` so the already accepted
    event and selection compute graphs remain unchanged.  For anisotropic
    models, distance is clamped before inversion exactly as in the frozen
    likelihood; unsupported samples are masked by the base importance weight.
    """
    if angular_model == "isotropic":
        return None
    model = get_angular_model(angular_model)
    theta = jnp.asarray(angular_params)
    expected = len(model.param_specs)
    if theta.ndim != 1 or int(theta.shape[0]) != expected:
        raise ValueError(
            f"angular_params for {angular_model!r} must have shape ({expected},), "
            f"got {tuple(theta.shape)}"
        )

    def _weight(nx, ny, nz, dL):
        dL_c = jnp.clip(dL, dL_lo, dL_hi)
        z = z_of_dL_precomputed(dL_c, dL_grid, H0=H0)
        return model.log_g(nx, ny, nz, z, theta)

    return _weight


def _check_z_horizon(name, value):
    """Check that a horizon redshift is positive or ``None``."""
    if value is None:
        return None
    value = float(value)
    if not value > 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _mask_beyond_z(weight_fn, z_max, dL_grid, dL_lo, dL_hi):
    """Wrap ``weight_fn`` so samples beyond ``z_max`` get a log weight of -inf.

    Each sample's redshift comes from its ``dL`` through ``dL_grid``, with
    ``dL`` clipped to ``[dL_lo, dL_hi]``.
    """

    def fn(m1det, q, dL, chieff, pix, prior_wt, spin=None):
        ldw = weight_fn(m1det, q, dL, chieff, pix, prior_wt, spin=spin)
        z = z_of_dL_precomputed(jnp.clip(dL, dL_lo, dL_hi), dL_grid)
        return jnp.where(z <= z_max, ldw, -jnp.inf)

    return fn


def _apply_z_horizons(
    pe_weight, sel_weight, selection_z_horizon, pop_z_horizon, dL_grid, dL_lo, dL_hi
):
    """Apply the selection-only and population horizons to the two weights.

    Parameters
    ----------
    pe_weight : callable
        Log weight of the PE samples,
        ``f(m1det, q, dL, chieff, pix, prior_wt, spin=None)``.
    sel_weight : callable
        Log weight of the injections, with the same signature.
    selection_z_horizon : float or None
        Redshift beyond which P_det(z) = 0. Applied to ``sel_weight`` only.
        ``None`` applies no horizon.
    pop_z_horizon : float or None
        Redshift beyond which the population has no sources. Applied to
        ``pe_weight`` and ``sel_weight``. ``None`` applies no horizon.
    dL_grid : array
        Luminosity distance on the redshift grid at this call's cosmology,
        used to convert each sample's ``dL`` to a redshift.
    dL_lo, dL_hi : float
        First and last entries of ``dL_grid``. Each ``dL`` is clipped to this
        range before the conversion.

    Returns
    -------
    pe_weight : callable
        PE log weight, equal to ``-inf`` beyond ``pop_z_horizon``.
    sel_weight : callable
        Injection log weight, equal to ``-inf`` beyond either horizon.

    Raises
    ------
    ValueError
        If a horizon is not above zero.
    """
    selection_z_horizon = _check_z_horizon("selection_z_horizon", selection_z_horizon)
    pop_z_horizon = _check_z_horizon("pop_z_horizon", pop_z_horizon)
    grid = (dL_grid, dL_lo, dL_hi)
    if pop_z_horizon is not None:
        pe_weight = _mask_beyond_z(pe_weight, pop_z_horizon, *grid)
        sel_weight = _mask_beyond_z(sel_weight, pop_z_horizon, *grid)
    if selection_z_horizon is not None:
        sel_weight = _mask_beyond_z(sel_weight, selection_z_horizon, *grid)
    return pe_weight, sel_weight


def _selection_term(*args, tabulated_selection=None, **kwargs):
    """Return ``(log_mu, n_eff)`` from a log mu table or from the injections.

    Parameters
    ----------
    *args, **kwargs
        Arguments of ``compute_selection_term``, read only without a table.
    tabulated_selection : tuple of scalar arrays or None
        ``(log_mu, n_eff)`` read from a log mu table, or ``None`` to sum over
        the injections.

    Returns
    -------
    log_mu : scalar array
        Log of the selection integral.
    n_eff : scalar array
        Effective sample size of the selection integral.
    """
    if tabulated_selection is not None:
        return tabulated_selection
    log_mu, n_eff, _ = compute_selection_term(*args, **kwargs)
    return log_mu, n_eff


def spectral_siren_log_likelihood(
    cosmology: CosmologyParameters,
    pop_params: jnp.ndarray,
    gw_pe: GWEvent,
    gw_sel: GWEvent,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    pop_model: str,
    shared_beta: bool = True,
    shared_spin: bool = True,
    shared_gamma: bool = True,
    angular_model: str = "isotropic",
    angular_params=None,
    sel_batch_size: int | None = None,
    pe_event_block: int | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    return_diagnostics: bool = False,
    compute_dtype: str | None = None,
    selection_z_horizon: float | None = None,
    pop_z_horizon: float | None = None,
    tabulated_selection=None,
):
    """Evaluate the catalog-free spectral-siren hierarchical likelihood.

    ``compute_dtype`` (default ``None``, the float64 program): ``"float32"``
    evaluates the per-sample PE and selection weights in float32 and keeps
    every reduction in float64; see :mod:`darksirens.likelihood.mixed_precision`.

    ``tabulated_selection`` (default ``None``: the sum over ``gw_sel``) is the
    pair ``(log_mu, n_eff)`` read from a
    :class:`~darksirens.selection.log_mu_table.LogMuTable`. It replaces the
    injection estimate of the selection integral and its effective sample
    size, which the guards and ``selection_mc_correction`` then read.
    """
    pop_params = jnp.asarray(pop_params)
    if pop_params.ndim == 0 or int(pop_params.shape[0]) == 0:
        raise ValueError(
            f"spectral_siren_log_likelihood received empty pop_params for {pop_model!r}"
        )
    if n_events < 1:
        raise ValueError(f"n_events must be >= 1, got {n_events}")
    if nsamp < 1:
        raise ValueError(f"nsamp must be >= 1, got {nsamp}")
    if n_draw <= 0:
        raise ValueError(f"n_draw must be positive, got {n_draw}")
    _require_ndraw_covers_injections(gw_sel, n_draw)

    log_p_pop = pop_model_parser(
        pop_model=pop_model,
        shared_beta=shared_beta,
        shared_spin=shared_spin,
        shared_gamma=shared_gamma,
    )

    H0, Om0, w0, wa = (
        cosmology.H0,
        cosmology.Om0,
        cosmology.w0,
        cosmology.wa,
    )
    dL_grid = dL_of_z(distance_zgrid, H0, Om0, w0, wa)
    dL_lo = dL_grid[0]
    dL_hi = dL_grid[-1]
    angular_weight = _angular_log_weight_fn(
        angular_model, angular_params, dL_grid, dL_lo, dL_hi, H0=H0
    )

    compute_dtype = _resolve_compute_dtype(
        compute_dtype, pop_model, shared_beta, shared_spin, shared_gamma, angular_model
    )
    # The population's per-likelihood-point state, built once here instead of
    # in every PE block and injection batch (the low-precision weight builds
    # its own, in its dtype).
    prepared = None if compute_dtype is not None else prepare_population(log_p_pop, pop_params)

    def _log_prior_z(z, _pix, _catalog):
        return log_comoving_volume_prior(z, cosmology)

    def _log_weight(m1det, q, dL, chieff, pix, prior_wt, spin=None):
        supported = (dL >= dL_lo) & (dL <= dL_hi)
        dL_c = jnp.clip(dL, dL_lo, dL_hi)
        ldw = log_sample_weight(
            m1det,
            q,
            dL_c,
            chieff,
            pix,
            prior_wt,
            cosmology,
            None,
            pop_params,
            None,
            log_p_pop,
            _log_prior_z,
            spin=spin,
            dL_grid=dL_grid,
            prepared=prepared,
        )
        return jnp.where(supported & jnp.isfinite(ldw), ldw, -jnp.inf)

    if compute_dtype is not None:
        from .mixed_precision import make_log_weight, refuse_event_underflow, volume_log_prior

        refuse_event_underflow(gw_pe, compute_dtype)
        refuse_event_underflow(gw_sel, compute_dtype)
        _log_weight = make_log_weight(
            dtype=compute_dtype,
            cosmology=cosmology,
            pop_params=pop_params,
            dL_grid=dL_grid,
            log_p_pop=log_p_pop,
            log_prior_z=volume_log_prior(cosmology, compute_dtype),
        )

    _pe_weight, _sel_weight = _apply_z_horizons(
        _log_weight, _log_weight, selection_z_horizon, pop_z_horizon,
        dL_grid, dL_lo, dL_hi,
    )

    def _selection_weight(m1det, q, dL, chieff, pix, prior_wt, _catalog, spin=None):
        return _sel_weight(m1det, q, dL, chieff, pix, prior_wt, spin=spin)

    log_mu, n_eff = _selection_term(
        gw_sel,
        None,
        _selection_weight,
        n_draw,
        n_events,
        sel_batch_size=sel_batch_size,
        sky_log_weight_fn=angular_weight,
        tabulated_selection=tabulated_selection,
    )

    event_lls, event_vars = reduce_pe_events(
        gw_pe,
        n_events,
        nsamp,
        _pe_weight,
        pe_event_block=pe_event_block,
        sky_log_weight_fn=angular_weight,
    )

    selection_ll = selection_log_correction(
        log_mu,
        n_eff,
        n_events,
        soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=max_likelihood_variance,
        pe_variance_sum=jnp.sum(event_vars),
        selection_mc_correction=selection_mc_correction,
    )
    raw = selection_ll + jnp.sum(event_lls)
    total = jnp.where(jnp.isfinite(raw), raw, -jnp.inf)

    if return_diagnostics:
        return SpectralLikelihoodDiagnostics(
            log_likelihood=total,
            event_log_evidence=event_lls,
            event_mc_variance=event_vars,
            log_mu=log_mu,
            n_eff=n_eff,
            selection_log_correction=selection_ll,
        )
    return total


def _require_ndraw_covers_injections(gw_sel, n_draw):
    """Refuse ``n_draw`` below the number of live detected injections.

    ``1/N_eff = S2/S^2 - 1/n_draw`` is clamped at zero for round-off, so a
    draw count smaller than the detected set turns a materially negative value
    into ``N_eff = +inf``, which passes every reliability guard and drops the
    Monte-Carlo term of the forms that have one. Checked when the inputs are
    concrete (not traced).
    """
    valid, prior_wt = gw_sel.valid, gw_sel.prior_wt
    if any(isinstance(v, jax.core.Tracer) for v in (valid, prior_wt, n_draw)):
        return
    n_live = int(np.count_nonzero(np.asarray(valid) & (np.asarray(prior_wt) > 0.0)))
    if float(n_draw) < n_live:
        raise ValueError(
            f"n_draw={n_draw} is smaller than the {n_live} live detected injections; "
            "n_draw counts every generated injection (detected or not)"
        )


def _validate_hierarchy_inputs(pop_params, pop_model, n_events, nsamp, n_draw, gw_sel):
    pop_params = jnp.asarray(pop_params)
    if pop_params.ndim == 0 or int(pop_params.shape[0]) == 0:
        raise ValueError(f"empty pop_params for {pop_model!r}")
    if n_events < 1:
        raise ValueError(f"n_events must be >= 1, got {n_events}")
    if nsamp < 1:
        raise ValueError(f"nsamp must be >= 1, got {nsamp}")
    if n_draw <= 0:
        raise ValueError(f"n_draw must be positive, got {n_draw}")
    _require_ndraw_covers_injections(gw_sel, n_draw)
    return pop_params


def _resolve_compute_dtype(
    compute_dtype, pop_model, shared_beta, shared_spin, shared_gamma, angular_model
):
    """``None`` (default program) or the low-precision dtype, after the scope checks."""
    if compute_dtype is None:
        return None
    from .mixed_precision import (
        require_angular_support,
        require_population_support,
        resolve_compute_dtype,
    )

    compute_dtype = resolve_compute_dtype(compute_dtype)
    if compute_dtype is not None:
        require_population_support(
            pop_model,
            shared_beta=shared_beta,
            shared_spin=shared_spin,
            shared_gamma=shared_gamma,
        )
        require_angular_support(angular_model)
    return compute_dtype


def _ordinary_hierarchical_likelihood(
    cosmology: CosmologyParameters,
    pop_params,
    gw_pe: GWEvent,
    catalog_pe: Any,
    gw_sel: GWEvent,
    catalog_sel: Any,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    pop_model: str,
    log_prior_pe,
    log_prior_sel,
    shared_beta: bool,
    shared_spin: bool,
    shared_gamma: bool,
    sel_batch_size: int | None,
    pe_event_block: int | None,
    selection_neff_soft_guard: bool,
    max_likelihood_variance: float,
    return_diagnostics: bool,
    angular_model: str = "isotropic",
    angular_params=None,
    compute_dtype: str | None = None,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    log_prior_pe_lowp=None,
    log_prior_sel_lowp=None,
    branch_populations=None,
    selection_z_horizon: float | None = None,
    pop_z_horizon: float | None = None,
    host_draws=None,
    host_kde_bandwidth: float = DEFAULT_HOST_KDE_BANDWIDTH,
    tabulated_selection=None,
):
    """Shared PE/selection reduction for explicit ordinary redshift models.

    ``host_draws`` (default ``None``) is a ``(z, log_w, row)`` tuple of frozen
    ``(n_events, n_draw)`` host draws: the per-event evidences are then the
    host sum (:mod:`darksirens.likelihood.host_sum`) and the PE redshift prior
    is not evaluated.  The selection term is unchanged.

    With ``compute_dtype`` (already resolved, not ``None``), the PE and
    selection weights are evaluated in that dtype with the redshift priors
    ``log_prior_pe_lowp(z, pix)`` / ``log_prior_sel_lowp(z, pix)``, which must
    evaluate in it; ``None`` is the default float64 program.

    ``branch_populations`` (default ``None``: one population, ``pop_params``)
    is a tuple of population vectors, one per branch of a mixture redshift
    prior. ``log_prior_pe`` / ``log_prior_sel`` (and their low-precision
    twins) then return the list of branch terms ``log w_k + log p_k(z | pix)``
    instead of their sum, and every PE and selection weight is
    :func:`~darksirens.likelihood.weights.log_sample_weight_branches`: each
    branch's population multiplies its own redshift-sky term inside the
    branch sum, for the PE samples and the injections alike.
    """

    pop_params = _validate_hierarchy_inputs(
        pop_params, pop_model, n_events, nsamp, n_draw, gw_sel
    )
    log_p_pop = pop_model_parser(
        pop_model=pop_model,
        shared_beta=shared_beta,
        shared_spin=shared_spin,
        shared_gamma=shared_gamma,
    )
    H0, Om0, w0, wa = (
        cosmology.H0,
        cosmology.Om0,
        cosmology.w0,
        cosmology.wa,
    )
    dL_grid = dL_of_z(distance_zgrid, H0, Om0, w0, wa)
    dL_lo, dL_hi = dL_grid[0], dL_grid[-1]
    angular_weight = _angular_log_weight_fn(
        angular_model, angular_params, dL_grid, dL_lo, dL_hi, H0=H0
    )
    # The population's per-likelihood-point state, built once here instead of
    # in every PE block and injection batch (the low-precision weights build
    # their own, in their dtype).
    prepared = None
    if compute_dtype is None and branch_populations is None:
        prepared = prepare_population(log_p_pop, pop_params)

    def _weight(prior_fn, catalog):
        def fn(m1det, q, dL, chieff, pix, prior_wt, spin=None):
            supported = (dL >= dL_lo) & (dL <= dL_hi)
            dL_c = jnp.clip(dL, dL_lo, dL_hi)
            ldw = log_sample_weight(
                m1det,
                q,
                dL_c,
                chieff,
                pix,
                prior_wt,
                cosmology,
                None,
                pop_params,
                catalog,
                log_p_pop,
                prior_fn,
                spin=spin,
                dL_grid=dL_grid,
                prepared=prepared,
            )
            return jnp.where(supported & jnp.isfinite(ldw), ldw, -jnp.inf)
        return fn

    if branch_populations is None:
        pe_weight = _weight(log_prior_pe, catalog_pe)
        sel_weight_core = _weight(log_prior_sel, catalog_sel)
    else:
        branch_pops = tuple(jnp.asarray(p) for p in branch_populations)
        branch_prepared = None
        if compute_dtype is None:
            branch_prepared = tuple(prepare_population(log_p_pop, p) for p in branch_pops)

        def _branch_weight(prior_fn, catalog):
            def branches(z, pix):
                return prior_fn(z, pix, catalog)

            def fn(m1det, q, dL, chieff, pix, prior_wt, spin=None):
                supported = (dL >= dL_lo) & (dL <= dL_hi)
                dL_c = jnp.clip(dL, dL_lo, dL_hi)
                ldw = log_sample_weight_branches(
                    m1det, q, dL_c, chieff, pix, prior_wt, cosmology,
                    branch_pops, log_p_pop, branches, spin=spin, dL_grid=dL_grid,
                    prepared=branch_prepared,
                )
                return jnp.where(supported & jnp.isfinite(ldw), ldw, -jnp.inf)
            return fn

        pe_weight = _branch_weight(log_prior_pe, catalog_pe)
        sel_weight_core = _branch_weight(log_prior_sel, catalog_sel)
    if compute_dtype is not None:
        from .mixed_precision import (
            make_branch_log_weight,
            make_log_weight,
            refuse_event_underflow,
        )

        refuse_event_underflow(gw_pe, compute_dtype)
        refuse_event_underflow(gw_sel, compute_dtype)
        lowp = dict(
            dtype=compute_dtype,
            cosmology=cosmology,
            dL_grid=dL_grid,
            log_p_pop=log_p_pop,
        )
        if branch_populations is None:
            pe_weight = make_log_weight(
                log_prior_z=log_prior_pe_lowp, pop_params=pop_params, **lowp
            )
            sel_weight_core = make_log_weight(
                log_prior_z=log_prior_sel_lowp, pop_params=pop_params, **lowp
            )
        else:
            pe_weight = make_branch_log_weight(
                log_prior_branches=log_prior_pe_lowp,
                branch_pop_params=branch_populations, **lowp
            )
            sel_weight_core = make_branch_log_weight(
                log_prior_branches=log_prior_sel_lowp,
                branch_pop_params=branch_populations, **lowp
            )

    pe_weight, sel_weight_core = _apply_z_horizons(
        pe_weight, sel_weight_core, selection_z_horizon, pop_z_horizon,
        dL_grid, dL_lo, dL_hi,
    )

    def selection_weight(m1det, q, dL, chieff, pix, prior_wt, _catalog, spin=None):
        return sel_weight_core(m1det, q, dL, chieff, pix, prior_wt, spin=spin)

    log_mu, n_eff = _selection_term(
        gw_sel,
        catalog_sel,
        selection_weight,
        n_draw,
        n_events,
        sel_batch_size=sel_batch_size,
        sky_log_weight_fn=angular_weight,
        tabulated_selection=tabulated_selection,
    )
    if host_draws is None:
        event_lls, event_vars = reduce_pe_events(
            gw_pe,
            n_events,
            nsamp,
            pe_weight,
            pe_event_block=pe_event_block,
            sky_log_weight_fn=angular_weight,
        )
    else:
        if angular_weight is not None or compute_dtype is not None:
            raise ValueError(
                "the host-sum PE estimator supports the isotropic float64 program only"
            )
        host_z, host_log_w, host_row = host_draws
        event_lls, event_vars = reduce_host_events(
            gw_pe, jnp.asarray(host_z), jnp.asarray(host_log_w), jnp.asarray(host_row),
            n_events, nsamp, pop_params, log_p_pop,
            zgrid=distance_zgrid, dL_grid=dL_grid,
            pop_z_horizon=_check_z_horizon("pop_z_horizon", pop_z_horizon),
            kde_bandwidth=host_kde_bandwidth,
            pe_event_block=pe_event_block,
        )
    selection_ll = selection_log_correction(
        log_mu,
        n_eff,
        n_events,
        soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=max_likelihood_variance,
        pe_variance_sum=jnp.sum(event_vars),
        selection_mc_correction=selection_mc_correction,
    )
    raw = selection_ll + jnp.sum(event_lls)
    total = jnp.where(jnp.isfinite(raw), raw, -jnp.inf)
    if return_diagnostics:
        return CatalogLikelihoodDiagnostics(
            log_likelihood=total,
            event_log_evidence=event_lls,
            event_mc_variance=event_vars,
            log_mu=log_mu,
            n_eff=n_eff,
            selection_log_correction=selection_ll,
        )
    return total


def dark_siren_log_likelihood(
    cosmology: CosmologyParameters,
    catalog_params,
    pop_params,
    gw_pe: GWEvent,
    catalog_pe,
    observed_cache_pe,
    gw_sel: GWEvent,
    catalog_sel,
    observed_cache_sel,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    pop_model: str,
    shared_beta: bool = True,
    shared_spin: bool = True,
    shared_gamma: bool = True,
    angular_model: str = "isotropic",
    angular_params=None,
    sel_batch_size: int | None = None,
    pe_event_block: int | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    return_diagnostics: bool = False,
    pinned_kernel_pe=None,
    pinned_kernel_sel=None,
    compute_dtype: str | None = None,
    row_fraction_pe=None,
    row_fraction_sel=None,
    selection_z_horizon: float | None = None,
    pop_z_horizon: float | None = None,
    tabulated_selection=None,
):
    """Ordinary incomplete-catalog conditional dark-siren likelihood.

    ``pinned_kernel_pe`` / ``pinned_kernel_sel`` are optional bind-time kernel
    pins of the PE and selection catalog views
    (:func:`darksirens.catalog.redshift.build_pinned_catalog_kernel`), valid
    only while ``Om0``, ``w0``, ``wa``, ``delta`` and ``sigma_kde`` are fixed.

    ``compute_dtype`` (default ``None``, the float64 program): ``"float32"``
    evaluates the per-sample PE and selection weights in float32, reading the
    float64 per-proposal catalog state rounded to float32, and keeps every
    reduction in float64; see :mod:`darksirens.likelihood.mixed_precision`.

    ``catalog_params.selection`` selects the completeness. ``None`` (the
    default) is the count ratio read from the observed-density caches, its
    estimator chosen by the caches' type: an
    :class:`~darksirens.catalog.completeness.ObservedDensityCache` gives the
    frozen per-row ratio, a
    :class:`~darksirens.catalog.completeness.PooledCountRatioCache` the
    pooled one (what ``bind_analysis`` passes for the ``ds.model`` default,
    ``count_ratio="pooled"``). A runtime magnitude-selection model is the opt-in
    ``completeness="selection"``: its radial curve, times ``row_fraction_pe``
    / ``row_fraction_sel`` (one coverage fraction per row of each catalog
    view) when given, is every row's completeness
    (:func:`darksirens.selection.footprint.selection_missing_host_curves`),
    and the caches are not read.

    ``tabulated_selection`` (default ``None``: the sum over ``gw_sel``) is the
    pair ``(log_mu, n_eff)`` read from a
    :class:`~darksirens.selection.log_mu_table.LogMuTable`. It replaces the
    injection estimate of the selection integral and its effective sample
    size, which the guards and ``selection_mc_correction`` then read.
    """

    from darksirens.catalog.models import (
        build_incomplete_catalog_prior_state,
        build_incomplete_catalog_prior_state_from_curves,
        eval_incomplete_catalog_prior_state_vmap,
    )

    selection_model = getattr(catalog_params, "selection", None)
    if selection_model is None:
        state_pe = build_incomplete_catalog_prior_state(
            cosmology, catalog_params, catalog_pe, observed_cache_pe,
            pinned_kernel=pinned_kernel_pe,
        )
        state_sel = build_incomplete_catalog_prior_state(
            cosmology, catalog_params, catalog_sel, observed_cache_sel,
            pinned_kernel=pinned_kernel_sel,
        )
    else:
        from darksirens.selection.footprint import selection_missing_host_curves

        state_pe = build_incomplete_catalog_prior_state_from_curves(
            cosmology, catalog_params, catalog_pe,
            selection_missing_host_curves(
                cosmology, catalog_params, catalog_pe, selection_model, row_fraction_pe
            ),
            pinned_kernel=pinned_kernel_pe,
        )
        state_sel = build_incomplete_catalog_prior_state_from_curves(
            cosmology, catalog_params, catalog_sel,
            selection_missing_host_curves(
                cosmology, catalog_params, catalog_sel, selection_model, row_fraction_sel
            ),
            pinned_kernel=pinned_kernel_sel,
        )

    def prior_pe(z, pix, catalog):
        return eval_incomplete_catalog_prior_state_vmap(z, pix, state_pe, catalog)

    def prior_sel(z, pix, catalog):
        return eval_incomplete_catalog_prior_state_vmap(z, pix, state_sel, catalog)

    lowp = {}
    compute_dtype = _resolve_compute_dtype(
        compute_dtype, pop_model, shared_beta, shared_spin, shared_gamma, angular_model
    )
    if compute_dtype is not None:
        from .mixed_precision import incomplete_catalog_log_prior

        lowp = dict(
            compute_dtype=compute_dtype,
            log_prior_pe_lowp=incomplete_catalog_log_prior(
                state_pe, catalog_pe, compute_dtype
            ),
            log_prior_sel_lowp=incomplete_catalog_log_prior(
                state_sel, catalog_sel, compute_dtype
            ),
        )

    return _ordinary_hierarchical_likelihood(
        cosmology, pop_params, gw_pe, catalog_pe, gw_sel, catalog_sel,
        n_events, nsamp, n_draw,
        pop_model=pop_model,
        log_prior_pe=prior_pe,
        log_prior_sel=prior_sel,
        shared_beta=shared_beta,
        shared_spin=shared_spin,
        shared_gamma=shared_gamma,
        sel_batch_size=sel_batch_size,
        pe_event_block=pe_event_block,
        selection_neff_soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=max_likelihood_variance,
        selection_mc_correction=selection_mc_correction,
        return_diagnostics=return_diagnostics,
        angular_model=angular_model,
        angular_params=angular_params,
        selection_z_horizon=selection_z_horizon,
        pop_z_horizon=pop_z_horizon,
        tabulated_selection=tabulated_selection,
        **lowp,
    )


def complete_catalog_siren_log_likelihood(
    cosmology: CosmologyParameters,
    catalog_params,
    pop_params,
    gw_pe: GWEvent,
    catalog_pe,
    gw_sel: GWEvent,
    catalog_sel,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    pop_model: str,
    empty_policy: str = "zero",
    shared_beta: bool = True,
    shared_spin: bool = True,
    shared_gamma: bool = True,
    angular_model: str = "isotropic",
    angular_params=None,
    sel_batch_size: int | None = None,
    pe_event_block: int | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    return_diagnostics: bool = False,
    selection_z_horizon: float | None = None,
    pop_z_horizon: float | None = None,
    host_draws=None,
    host_kde_bandwidth: float = DEFAULT_HOST_KDE_BANDWIDTH,
    tabulated_selection=None,
    selection_nz=None,
):
    """Complete-catalog conditional siren likelihood with explicit empty policy.

    ``host_draws`` and ``host_kde_bandwidth`` select the host-sum PE estimator
    (see :func:`_ordinary_hierarchical_likelihood`).

    ``tabulated_selection`` (default ``None``: the sum over ``gw_sel``) is the
    pair ``(log_mu, n_eff)`` read from a
    :class:`~darksirens.selection.log_mu_table.LogMuTable`. It replaces the
    injection estimate of the selection integral and its effective sample
    size, which the guards and ``selection_mc_correction`` then read.

    ``selection_nz`` (default ``None``: the per-pixel catalog prior) is a
    :class:`~darksirens.selection.catalog_nz.CatalogNz`, the injections'
    redshift prior in place of the per-pixel one. The PE side is unchanged.
    """

    from darksirens.catalog.models import (
        build_complete_catalog_prior_state,
        eval_complete_catalog_prior_state_vmap,
    )

    state_pe = build_complete_catalog_prior_state(cosmology, catalog_params, catalog_pe)
    state_sel = (
        build_complete_catalog_prior_state(cosmology, catalog_params, catalog_sel)
        if selection_nz is None
        else None
    )

    def prior_pe(z, pix, catalog):
        return eval_complete_catalog_prior_state_vmap(
            z, pix, state_pe, catalog, empty_policy=empty_policy
        )

    def prior_sel(z, pix, catalog):
        if selection_nz is not None:
            return log_catalog_nz_prior(z, selection_nz)
        return eval_complete_catalog_prior_state_vmap(
            z, pix, state_sel, catalog, empty_policy=empty_policy
        )

    return _ordinary_hierarchical_likelihood(
        cosmology, pop_params, gw_pe, catalog_pe, gw_sel, catalog_sel,
        n_events, nsamp, n_draw,
        pop_model=pop_model,
        log_prior_pe=prior_pe,
        log_prior_sel=prior_sel,
        shared_beta=shared_beta,
        shared_spin=shared_spin,
        shared_gamma=shared_gamma,
        sel_batch_size=sel_batch_size,
        pe_event_block=pe_event_block,
        selection_neff_soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=max_likelihood_variance,
        selection_mc_correction=selection_mc_correction,
        return_diagnostics=return_diagnostics,
        angular_model=angular_model,
        angular_params=angular_params,
        selection_z_horizon=selection_z_horizon,
        pop_z_horizon=pop_z_horizon,
        host_draws=host_draws,
        host_kde_bandwidth=host_kde_bandwidth,
        tabulated_selection=tabulated_selection,
    )


def _slice_event_samples(event: GWEvent, start: int, stop: int) -> GWEvent:
    """Contiguous PE slice preserving optional direction/spin leaves."""

    def sl(value):
        return None if value is None else value[start:stop]

    return GWEvent(
        m1det=sl(event.m1det),
        m2det=sl(event.m2det),
        dL=sl(event.dL),
        chieff=sl(event.chieff),
        prior_wt=sl(event.prior_wt),
        pixels=sl(event.pixels),
        q=sl(event.q),
        valid=sl(event.valid),
        nx=sl(event.nx),
        ny=sl(event.ny),
        nz=sl(event.nz),
        spin=sl(event.spin),
    )


def bright_siren_log_likelihood(
    cosmology: CosmologyParameters,
    pop_params,
    gw_pe: GWEvent,
    catalog_pe,
    counterparts,
    gw_sel: GWEvent,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    pop_model: str,
    shared_beta: bool = True,
    shared_spin: bool = True,
    shared_gamma: bool = True,
    sel_batch_size: int | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    return_diagnostics: bool = False,
):
    """Bright-siren likelihood with one explicit counterpart per GW event.

    The PE numerator is counterpart Gaussian times the normalized volume prior
    (with optional resolved-pixel gating). The selection integral intentionally
    uses the catalog-free volume prior alone, matching the frozen legacy model.
    """

    from darksirens.catalog.counterparts import (
        build_counterpart_prior_state,
        eval_counterpart_prior_state_vmap,
    )

    pop_params = _validate_hierarchy_inputs(
        pop_params, pop_model, n_events, nsamp, n_draw, gw_sel
    )
    counterparts = tuple(counterparts)
    if len(counterparts) != n_events:
        raise ValueError(
            f"bright-siren counterparts has {len(counterparts)} entries but "
            f"n_events={n_events}"
        )
    # Each counterpart's slice is checked on its own below, which cannot see a
    # wrong grouping: a too-small nsamp gives full slices of the wrong samples.
    n_pe = int(gw_pe.dL.shape[0])
    if n_pe != n_events * nsamp:
        raise ValueError(
            f"gw_pe has {n_pe} samples, expected n_events*nsamp={n_events * nsamp}"
        )

    log_p_pop = pop_model_parser(
        pop_model=pop_model,
        shared_beta=shared_beta,
        shared_spin=shared_spin,
        shared_gamma=shared_gamma,
    )
    H0, Om0, w0, wa = (
        cosmology.H0,
        cosmology.Om0,
        cosmology.w0,
        cosmology.wa,
    )
    dL_grid = dL_of_z(distance_zgrid, H0, Om0, w0, wa)
    dL_lo, dL_hi = dL_grid[0], dL_grid[-1]
    # Built once for the selection term and every counterpart's PE term.
    prepared = prepare_population(log_p_pop, pop_params)

    def make_weight(prior_fn, catalog):
        def fn(m1det, q, dL, chieff, pix, prior_wt, spin=None):
            supported = (dL >= dL_lo) & (dL <= dL_hi)
            dL_c = jnp.clip(dL, dL_lo, dL_hi)
            ldw = log_sample_weight(
                m1det, q, dL_c, chieff, pix, prior_wt,
                cosmology, None, pop_params, catalog,
                log_p_pop, prior_fn, spin=spin, dL_grid=dL_grid,
                prepared=prepared,
            )
            return jnp.where(supported & jnp.isfinite(ldw), ldw, -jnp.inf)
        return fn

    def volume_prior(z, _pix, _catalog):
        return log_comoving_volume_prior(z, cosmology)

    selection_core = make_weight(volume_prior, None)

    def selection_weight(m1det, q, dL, chieff, pix, prior_wt, _catalog, spin=None):
        return selection_core(m1det, q, dL, chieff, pix, prior_wt, spin=spin)

    log_mu, n_eff, _ = compute_selection_term(
        gw_sel, None, selection_weight, n_draw, n_events,
        sel_batch_size=sel_batch_size,
    )

    event_ll_parts = []
    event_var_parts = []
    for event_index, counterpart in enumerate(counterparts):
        state = build_counterpart_prior_state(cosmology, counterpart)

        def prior_pe(z, pix, catalog, _state=state):
            return eval_counterpart_prior_state_vmap(z, pix, _state, catalog)

        weight = make_weight(prior_pe, catalog_pe)
        start = event_index * nsamp
        event = _slice_event_samples(gw_pe, start, start + nsamp)
        ll_i, var_i = reduce_pe_events(event, 1, nsamp, weight, pe_event_block=None)
        event_ll_parts.append(ll_i)
        event_var_parts.append(var_i)

    event_lls = jnp.concatenate(event_ll_parts)
    event_vars = jnp.concatenate(event_var_parts)
    selection_ll = selection_log_correction(
        log_mu,
        n_eff,
        n_events,
        soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=max_likelihood_variance,
        pe_variance_sum=jnp.sum(event_vars),
        selection_mc_correction=selection_mc_correction,
    )
    raw = selection_ll + jnp.sum(event_lls)
    total = jnp.where(jnp.isfinite(raw), raw, -jnp.inf)
    if return_diagnostics:
        return CatalogLikelihoodDiagnostics(
            log_likelihood=total,
            event_log_evidence=event_lls,
            event_mc_variance=event_vars,
            log_mu=log_mu,
            n_eff=n_eff,
            selection_log_correction=selection_ll,
        )
    return total


__all__ = [
    "CatalogLikelihoodDiagnostics",
    "SpectralLikelihoodDiagnostics",
    "bright_siren_log_likelihood",
    "complete_catalog_siren_log_likelihood",
    "dark_siren_log_likelihood",
    "spectral_siren_log_likelihood",
]
