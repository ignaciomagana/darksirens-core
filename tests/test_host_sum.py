"""Host-sum PE estimator: ``bind_analysis(..., host_sum=HostSum(...))``."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from darksirens import Population
from darksirens.catalog.host_draws import build_host_draws
from darksirens.cosmology.distances import dL_of_z, z_of_dL
from darksirens.gw.types import GWEvent
from darksirens.inference.run_fingerprint import (
    likelihood_options_semantic,
    stated_likelihood_options,
)
from darksirens.likelihood.host_sum import HostSum, host_log_weights, reduce_host_events
from darksirens.runtime_binding import bind_analysis
from darksirens.selection.log_mu_table import log_mu_table_settings

from test_log_mu_table import ALL_POP, _table
from test_partial_fixing import COSMOLOGY, FIDUCIALS, MODEL, TAIL, _catalog, _stores, model

# Turn off the variance guard when binding: the events from ``_stores`` have so few
# PE samples that the guard would reject them.
NO_CAP = {"max_likelihood_variance": 1e6}
# Prior range of each cosmology parameter; only H0 varies.
BOUNDS = {"H0": (60.0, 80.0), "Om0": (0.3075, 0.3075), "w0": (-1.0, -1.0), "wa": (0.0, 0.0)}


def _exact_catalog():
    """Return the test catalog with every redshift error set to zero."""
    store = _catalog()
    exact = store.catalog._replace(dzgals=np.zeros_like(store.catalog.dzgals))
    return dataclasses.replace(store, catalog=exact)


def _complete(population=None, **kwargs):
    """Return a complete-catalog analysis with exact galaxy redshifts and the catalog n(z)
    selection prior."""
    options = dict(
        cosmology=COSMOLOGY,
        population=population or Population(MODEL, fixed=TAIL),
        catalog=_exact_catalog(),
        completeness="complete",
        fixed_survey={"delta": 0.0, "sigma_kde": 0.0},
        selection_redshift_prior="catalog_nz",
    )
    return model(**{**options, **kwargs})


def _theta(analysis, H0=70.0):
    """Return a parameter vector at a set cosmology and population."""
    values = {"H0": H0, **FIDUCIALS}
    return np.array([values[label] for label in analysis.parameters.labels])


def _draw_inputs(n_events=3, nsamp=4):
    """Return a small set of inputs for ``build_host_draws``."""
    rng = np.random.default_rng(1)
    zgals = np.array([[0.09, 0.10, 0.11, 9.0], [0.095, 0.105, 9.0, 9.0], [0.5, 9.0, 9.0, 9.0]])
    wgals = np.array([[1.0, 2.0, 3.0, 0.0], [4.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    ngals = np.array([3, 2, 1])
    s2r = np.array([0, 0, 1, 1, 1, 0, 1, 0, 2, 2, 2, 2])[: n_events * nsamp]
    dL = rng.uniform(440.0, 470.0, size=(n_events, nsamp))
    return zgals, wgals, ngals, s2r, dL


def test_host_draws_are_frozen_windowed_and_weighted():
    """Check that a seed always gives the same draws, that galaxies outside the redshift
    window are never drawn, and that the others are drawn in proportion to their row's
    sky probability times their share of the row's catalog weight."""
    zgals, wgals, ngals, s2r, dL = _draw_inputs()
    a = build_host_draws(zgals, wgals, ngals, s2r, dL, BOUNDS, 3, 4, n_draw=20000, seed=3)
    b = build_host_draws(zgals, wgals, ngals, s2r, dL, BOUNDS, 3, 4, n_draw=20000, seed=3)
    np.testing.assert_array_equal(a.z, b.z)
    assert a.z.shape == a.log_w.shape == (3, 20000)
    # Events 0 and 1 touch rows 0 and 1; event 2 touches row 2, whose only galaxy (z = 0.5) is outside its window.
    np.testing.assert_array_equal(a.n_available, [5, 5, 0])
    assert np.all(a.log_w[2] == -np.inf)
    # Draw frequencies follow the sky posterior of each row (3/4 of event
    # 0's 1/p_pe weight is in row 0) times the catalog weight share in the row.
    prior_wt = np.tile([1.0, 1.0, 3.0, 3.0], 3)
    a = build_host_draws(
        zgals, wgals, ngals, s2r, dL, BOUNDS, 3, 4, n_draw=20000, seed=3, prior_wt=prior_wt
    )
    values, counts = np.unique(a.z[0], return_counts=True)
    share = {0.09: 1 / 6, 0.10: 2 / 6, 0.11: 3 / 6, 0.095: 4 / 5, 0.105: 1 / 5}
    sky = {0.09: 0.75, 0.10: 0.75, 0.11: 0.75, 0.095: 0.25, 0.105: 0.25}
    expect = np.array([sky[round(v, 3)] * share[round(v, 3)] for v in values])
    np.testing.assert_allclose(counts / counts.sum(), expect, atol=0.01)
    # A galaxy 3 Mpc beyond the farthest PE sample is within 4 kernel widths of it.
    fixed = {**BOUNDS, "H0": (70.0, 70.0)}
    dL = np.array([[440.0, 450.0, 460.0, 470.0]])
    z_far = np.array([[float(z_of_dL(473.0, 70.0, 0.3075, -1.0, 0.0))]])
    args = (z_far, np.ones((1, 1)), np.ones(1, int), np.zeros(4, int), dL, fixed, 1, 4)
    assert build_host_draws(*args, n_draw=8).n_available[0] == 1
    assert build_host_draws(*args, n_draw=8, bandwidth=0.0).n_available[0] == 0


def test_host_draws_respect_the_population_horizon():
    """Check that no host is drawn beyond ``z_max``."""
    zgals, wgals, ngals, s2r, dL = _draw_inputs()
    capped = build_host_draws(
        zgals, wgals, ngals, s2r, dL, BOUNDS, 3, 4, n_draw=500, z_max=0.1, seed=0
    )
    assert capped.z[:2].max() <= 0.1
    np.testing.assert_array_equal(capped.n_available[:2], [3, 3])
    # Half of each event's samples per row; 3/6 and 4/5 of the rows' weights
    # are below the cap. Each draw's weight divides by its row's half.
    np.testing.assert_allclose(capped.log_w[:2], np.log((0.5 * 3 / 6 + 0.5 * 4 / 5) / 0.5))
    np.testing.assert_array_equal(capped.row[:2], np.where(capped.z[:2] == 0.095, 1, 0))


def test_host_sum_recovers_the_pe_distance_likelihood_at_a_single_host():
    """Check one host's weight against a directly computed distance KDE."""
    # One host at z_g, flat population, uniform PE prior: the host weight is
    # the 1/p_pe-weighted Gaussian KDE of the PE distances at dL(z_g), minus
    # the Jacobian.
    zgrid = jnp.linspace(1e-4, 0.5, 4001)
    dL_grid = dL_of_z(zgrid, 70.0, 0.3075, -1.0, 0.0)
    rng = np.random.default_rng(0)
    dL_s = jnp.asarray(rng.normal(450.0, 30.0, size=400))
    z_g = jnp.asarray([0.1])
    row_g, row_s = jnp.zeros(1, int), jnp.zeros(400, int)
    ldw, _ = host_log_weights(
        z_g, jnp.zeros(1), row_g, dL_s, jnp.full(400, 30.0), jnp.full(400, 0.8), jnp.zeros(400),
        jnp.zeros(400), row_s, None, lambda m1, q, z, chi, p: jnp.zeros_like(m1),
        zgrid=zgrid, dL_grid=dL_grid, kde_bandwidth=0.2,
    )
    d = float(np.interp(0.1, np.asarray(zgrid), np.asarray(dL_grid)))
    h = 0.2 * float(np.std(np.asarray(dL_s)))
    kde = np.mean(np.exp(-0.5 * ((d - np.asarray(dL_s)) / h) ** 2)) / (h * np.sqrt(2 * np.pi))

    np.testing.assert_allclose(float(ldw[0]), np.log(kde) - np.log1p(float(z_g[0])), rtol=1e-10)

    # A component-spin population sees the samples' spin block.
    with_spin, _ = host_log_weights(
        z_g, jnp.zeros(1), row_g, dL_s, jnp.full(400, 30.0), jnp.full(400, 0.8), jnp.zeros(400),
        jnp.zeros(400), row_s, None, lambda m1, q, z, chi, p, spin: jnp.log(spin[..., 0]),
        zgrid=zgrid, dL_grid=dL_grid, kde_bandwidth=0.2, spin_s=jnp.full((400, 4), 0.5),
    )
    np.testing.assert_allclose(float(with_spin[0]), float(ldw[0]) + np.log(0.5), rtol=1e-10)


def test_hosts_see_the_pe_samples_of_their_own_row_and_both_errors_count():
    """Check that the evidence equals the direct sum over same-row pairs, and that the
    reported variance matches the scatter over repeated PE samples and host draws."""
    # Two rows with different distances and one host each. The evidence is the
    # ordinary same-row double sum, and its variance follows repeated sets of
    # PE samples and host draws.
    zgrid = jnp.linspace(1e-4, 0.5, 4001)
    dL_grid = dL_of_z(zgrid, 70.0, 0.3075, -1.0, 0.0)
    z_g, n_s, n_h, n_rep = np.array([0.095, 0.105]), 200, 100, 400
    d_g = np.interp(z_g, np.asarray(zgrid), np.asarray(dL_grid))
    rng = np.random.default_rng(2)

    def evidence(dL_s, row_s, n_draw, seed):
        draws = build_host_draws(
            z_g[:, None], np.ones((2, 1)), np.ones(2, int), row_s.ravel(), dL_s,
            BOUNDS, len(dL_s), n_s, n_draw=n_draw, seed=seed, bandwidth=0.3,
        )
        flat = jnp.zeros(dL_s.size)
        event = GWEvent(
            m1det=flat + 30.0, m2det=flat + 24.0, q=flat + 0.8, chieff=flat,
            dL=jnp.asarray(dL_s.ravel()), valid=flat == 0.0,
            pixels=jnp.asarray(row_s.ravel()), prior_wt=flat + 1.0,
        )
        ll, var = reduce_host_events(
            event, *(jnp.asarray(a) for a in draws[:3]), len(dL_s), n_s, None,
            lambda m1, q, z, chi, p: jnp.zeros_like(m1), zgrid=zgrid, dL_grid=dL_grid,
            kde_bandwidth=0.3,
        )
        return np.asarray(ll), np.asarray(var)

    row_s = rng.integers(0, 2, (n_rep, n_s))
    dL_s = rng.normal(np.array([430.0, 500.0])[row_s], 20.0)
    ll, var = evidence(dL_s, row_s, n_h, 0)
    np.testing.assert_allclose(var.mean(), ll.var(), rtol=0.3)

    many, _ = evidence(dL_s[:2], row_s[:2], 200000, 1)
    h = 0.3 * dL_s[:2].std(axis=1)[:, None]
    kernel = np.exp(-0.5 * ((d_g[row_s[:2]] - dL_s[:2]) / h) ** 2) / (h * np.sqrt(2 * np.pi))
    exact = np.log(np.mean(kernel / (1.0 + z_g[row_s[:2]]), axis=1))
    np.testing.assert_allclose(many, exact, atol=0.01)


def test_bound_host_sum_is_finite_over_H0():
    """Check that the likelihood is finite across H0, that the default variance guard
    rejects these events, and that a log mu table changes only the selection term."""
    events, injections = _stores()
    analysis = _complete()
    bound = bind_analysis(
        analysis, events=events, injections=injections, host_sum=HostSum(n_draw=256, seed=1),
        **NO_CAP,
    )
    values = np.array([float(bound(_theta(analysis, H0))) for H0 in np.linspace(62, 78, 9)])
    assert np.all(np.isfinite(values))
    sampled = float(bind_analysis(analysis, events=events, injections=injections)(_theta(analysis)))
    assert float(bound(_theta(analysis))) != sampled
    # Under the default cap, the guard counts the noise of the few PE samples.
    guarded = bind_analysis(
        analysis, events=events, injections=injections, host_sum=HostSum(n_draw=256, seed=1)
    )
    assert float(guarded(_theta(analysis))) == -np.inf
    # With a log mu table, the events come from the host sum and log mu from the table.
    analysis = _complete(Population(MODEL, fixed=ALL_POP))
    host_sum, theta = HostSum(n_draw=64), np.array([70.0])
    table = dataclasses.replace(
        _table("complete"), fixed=analysis.parameters.fixed_values(),
        settings=log_mu_table_settings(analysis),
    )
    bound = bind_analysis(
        analysis, events=events, injections=injections, host_sum=host_sum, **NO_CAP
    )
    both = bind_analysis(analysis, events=events, host_sum=host_sum, log_mu_table=table, **NO_CAP)
    got = both.diagnostics(theta)
    np.testing.assert_array_equal(
        got.event_log_evidence, bound.diagnostics(theta).event_log_evidence
    )
    np.testing.assert_allclose(float(got.log_mu), float(table.log_mu[3]), rtol=1e-12)
    np.testing.assert_allclose(
        float(both.as_pytree_callable()(theta)), float(both(theta)), rtol=1e-12
    )
    # The fingerprint and the saved result record the host sum only when it is set.
    record = likelihood_options_semantic(both)["host_sum"]
    assert record["n_draw"] == 64 and len(record["draws_digest"]) == 64
    assert stated_likelihood_options(both)["host_sum"] == record
    assert "log_mu_table" in stated_likelihood_options(both)
    plain = bind_analysis(analysis, events=events, injections=injections)
    assert "host_sum" not in likelihood_options_semantic(plain)
    assert "host_sum" not in stated_likelihood_options(plain)


def test_host_sum_refuses_other_analyses_and_bad_settings():
    """Check the errors for unsupported analyses, catalogs, and settings, also when a
    binding is rebuilt with ``dataclasses.replace``."""
    events, injections = _stores()
    spectral = model(cosmology=COSMOLOGY, population=Population(MODEL, fixed=TAIL))
    incomplete = model(
        cosmology=COSMOLOGY, population=Population(MODEL, fixed=TAIL), catalog=_catalog(),
        fixed_survey={"log10n0": -2.5, "sigma_kde": 0.01},
    )
    for analysis in (spectral, incomplete):
        with pytest.raises(ValueError, match="complete-catalog"):
            bind_analysis(analysis, events=events, injections=injections, host_sum=HostSum())
    # A volume prior in empty rows and a sampled catalog parameter are refused.
    with pytest.raises(ValueError, match="empty_policy"):
        bind_analysis(
            _complete(empty_policy="volume"), events=events, injections=injections,
            host_sum=HostSum(),
        )
    # The selection prior must be the catalog n(z).
    with pytest.raises(ValueError, match="needs selection_redshift_prior='catalog_nz'"):
        bind_analysis(
            _complete(selection_redshift_prior="catalog"), events=events, injections=injections,
            host_sum=HostSum(),
        )
    # Galaxy redshifts must be exact: delta and sigma_kde 0, and no redshift errors.
    for survey in ({"sigma_kde": 0.0}, {"delta": 0.0, "sigma_kde": 0.01}):
        with pytest.raises(ValueError, match="takes galaxy redshifts as exact"):
            bind_analysis(
                _complete(fixed_survey=survey), events=events, injections=injections,
                host_sum=HostSum(),
            )
    with pytest.raises(ValueError, match="dzgals"):
        bind_analysis(
            _complete(catalog=_catalog()), events=events, injections=injections,
            host_sum=HostSum(),
        )
    # A rebuilt binding is checked as bind_analysis checks it.
    bound = bind_analysis(
        _complete(), events=events, injections=injections, host_sum=HostSum(n_draw=8)
    )
    with pytest.raises(ValueError, match="empty_policy"):
        dataclasses.replace(bound, analysis=_complete(empty_policy="volume"))
    with pytest.raises(ValueError, match="host draws"):
        dataclasses.replace(bound, host_sum=HostSum(n_draw=9))
    plain = bind_analysis(_complete(), events=events, injections=injections)
    with pytest.raises(ValueError, match="no host_draws"):
        dataclasses.replace(plain, host_sum=HostSum(n_draw=8))
    with pytest.raises(ValueError, match="n_draw"):
        HostSum(n_draw=0)
    with pytest.raises(ValueError, match="bandwidth"):
        HostSum(bandwidth=-1.0)


def test_host_sum_draws_follow_the_population_horizon():
    """Check that binding passes ``pop_z_horizon`` to the draws."""
    events, injections = _stores()
    z_pe = np.asarray(z_of_dL(np.asarray(events.columns["dL"]), 70.0, 0.3075, -1.0, 0.0))
    horizon = float(np.median(z_pe))
    # Events beyond the horizon have no hosts, which binding warns about by name.
    with pytest.warns(RuntimeWarning, match="no catalog galaxy"):
        bound = bind_analysis(
            _complete(pop_z_horizon=horizon), events=events, injections=injections,
            host_sum=HostSum(n_draw=64, seed=0),
        )
    z = np.asarray(bound.host_draws[0])
    finite = np.isfinite(np.asarray(bound.host_draws[1]))
    assert np.all(z[finite] <= horizon)
