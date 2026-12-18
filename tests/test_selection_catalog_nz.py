"""Catalog n(z) selection prior: ``ds.model(..., selection_redshift_prior="catalog_nz")``."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from darksirens import Population
from darksirens.cosmology.distances import dL_of_z, z_of_dL_precomputed
from darksirens.cosmology.distances import zgrid as distance_zgrid
from darksirens.inference.run_fingerprint import parameter_plan_semantic
from darksirens.likelihood.weights import log_sample_weight
from darksirens.population import pop_model_parser
from darksirens.runtime_binding import _decode_theta, bind_analysis
from darksirens.selection.catalog_nz import (
    catalog_nz_density, log_catalog_nz_prior, tabulated_nz_density,
)
from darksirens.selection.log_mu_table_builder import build_log_mu_table

from test_partial_fixing import (
    COSMOLOGY, FIDUCIALS, LABELS, MODEL, TAIL, _catalog, _stores, model,
)

# Arbitrary fixed redshift horizon for testing
HORIZON = 0.2
#: A sampled population parameter (the power-law slope).
SLOPE = LABELS[1]


def _complete(catalog=None, fixed_survey=None, **kwargs):
    """Return a model with a complete catalog and the given settings."""
    return model(
        cosmology=COSMOLOGY,
        population=Population(MODEL, fixed=TAIL),
        catalog=_catalog() if catalog is None else catalog,
        completeness="complete",
        fixed_survey=fixed_survey or {"sigma_kde": 0.01, "delta": 0.0},
        **kwargs,
    )


def _nz_analysis(**kwargs):
    """Return a model with a complete catalog and the given settings, but with the catalog
    n(z) prior."""
    return _complete(selection_redshift_prior="catalog_nz", pop_z_horizon=HORIZON, **kwargs)


def _theta(analysis, H0=70.0, slope_shift=0.0):
    """Return a parameter vector with the given H0, slope shift, and the fiducial values for
    the other parameters."""
    values = {"H0": H0, **FIDUCIALS}
    values[SLOPE] += slope_shift
    return np.array([values[label] for label in analysis.parameters.labels])


def _without_sky(injections):
    """Return a copy of the injections with the sky positions removed."""
    columns = {k: v for k, v in injections.columns.items() if k not in ("ra", "dec")}
    return dataclasses.replace(injections, columns=columns)


def _reference_log_mu(analysis, injections, theta):
    """Return ``(log mu, n_eff)`` of the injections under the catalog n(z), outside the binding."""
    cosmo, pop, _, _ = _decode_theta(
        analysis, jnp.asarray(theta), z_depth=analysis.redshift.catalog.z_depth
    )
    cat = analysis.redshift.catalog.catalog
    nz = catalog_nz_density(cat.zgals, cat.wgals, cat.ngals, z_max=HORIZON, dz=0.005)
    col = {k: jnp.asarray(injections.columns[k]) for k in ("m1det", "m2det", "dL", "chieff")}
    dL_grid = dL_of_z(distance_zgrid, cosmo.H0, cosmo.Om0, cosmo.w0, cosmo.wa)
    dL = jnp.clip(col["dL"], dL_grid[0], dL_grid[-1])
    ldw = log_sample_weight(
        col["m1det"], col["m2det"] / col["m1det"], dL, col["chieff"],
        jnp.zeros(dL.shape, dtype=jnp.int32), jnp.asarray(injections.prior_wt),
        cosmo, None, pop, None, pop_model_parser(MODEL),
        lambda z, _pix, _cat: jnp.log(jnp.interp(z, nz.z_centers, nz.density)),
        dL_grid=dL_grid,
    )
    z = z_of_dL_precomputed(dL, dL_grid)
    ldw = jnp.where(jnp.isfinite(ldw) & (z <= HORIZON), ldw, -jnp.inf)
    lse = float(jax.scipy.special.logsumexp(ldw))
    lse2 = float(jax.scipy.special.logsumexp(2.0 * ldw))
    n_draw = float(injections.ndraw)
    return lse - np.log(n_draw), 1.0 / (np.exp(lse2 - 2.0 * lse) - 1.0 / n_draw)


def test_catalog_nz_is_the_normalized_row_weighted_histogram_of_real_galaxies():
    """Check that each galaxy counts by its share of its row, that padding, zero weights, and
    galaxies above z_max are left out, that the prior integrates to 1, and the bad inputs."""
    zgals = np.array([[0.01, 0.02, 0.5], [0.012, 9.0, 9.0], [0.3, 0.04, 9.0]])
    wgals = np.array([[1.0, 2.0, 5.0], [3.0, 7.0, 7.0], [1.0, 0.0, 7.0]])
    ngals = np.array([3, 1, 2])
    nz = catalog_nz_density(zgals, wgals, ngals, z_max=0.1, dz=0.01)
    np.testing.assert_allclose(nz.z_centers, np.linspace(0.005, 0.095, 10))
    # The first row's galaxy above z_max still counts in that row's total weight of 8.
    expect = np.zeros(10)
    expect[[1, 2]] = [1.0 / 8.0 + 3.0 / 3.0, 2.0 / 8.0]
    np.testing.assert_allclose(nz.density, expect / (expect.sum() * 0.01))
    log_p = log_catalog_nz_prior(jnp.asarray([0.02, 0.05]), nz)
    np.testing.assert_allclose(float(log_p[0]), np.log(0.5 * (nz.density[1] + nz.density[2])))
    assert float(log_p[1]) == -np.inf
    z = np.linspace(0.0, 0.1, 2001)
    np.testing.assert_allclose(np.trapz(np.exp(log_catalog_nz_prior(z, nz)), z), 1.0, rtol=1e-9)
    edge = log_catalog_nz_prior(jnp.asarray([0.02, 0.0201]), nz._replace(z_max=0.02))
    assert np.isfinite(float(edge[0])) and float(edge[1]) == -np.inf
    one = (np.array([[0.5]]), np.array([[1.0]]), np.array([1]))
    for kwargs, match in (
        ({"z_max": 0.1, "dz": 0.01}, "no galaxy weight"),
        ({"z_max": 0.1, "dz": 0.0}, "dz"),
        ({"z_max": 0.1, "dz": 0.5}, "wider"),
    ):
        with pytest.raises(ValueError, match=match):
            catalog_nz_density(*one, **kwargs)
    with pytest.raises(ValueError, match="not a bin edge"):
        tabulated_nz_density([0.0, 0.1, 0.2], [1.0, 1.0], z_max=0.15)


def test_model_records_catalog_nz_and_refuses_it_elsewhere():
    """Check that only the opt-in prior enters the plan and fingerprint, and that model refuses
    it outside a conditional complete catalog and with bad settings."""
    default = _complete(pop_z_horizon=HORIZON)
    explicit = _complete(pop_z_horizon=HORIZON, selection_redshift_prior="catalog")
    nz = _nz_analysis()
    assert default.parameters == explicit.parameters
    assert default.parameters.catalog_model == ""
    assert nz.parameters.catalog_model_settings == {
        "completeness": "complete",
        "selection_redshift_prior": "catalog_nz",
        "selection_nz_dz": 0.005,
    }
    assert parameter_plan_semantic(nz.parameters) != parameter_plan_semantic(default.parameters)
    both = _nz_analysis(empty_policy="volume", selection_nz_dz=0.01)
    assert both.parameters.catalog_model_settings["selection_nz_dz"] == 0.01
    assert both.parameters.catalog_model_settings["empty_policy"] == "volume"

    pop = Population(MODEL, fixed=TAIL)
    table = ([0.0, 0.1, 0.2], [1.0, 2.0])
    for call, match in (
        (lambda: model(cosmology=COSMOLOGY, population=pop, selection_redshift_prior="catalog_nz"),
         "completeness='complete'"),
        (lambda: model(
            cosmology=COSMOLOGY, population=pop, catalog=_catalog(),
            fixed_survey={"log10n0": -2.5, "sigma_kde": 0.01},
            selection_redshift_prior="catalog_nz",
        ), "completeness='complete'"),
        (lambda: model(
            cosmology=COSMOLOGY, population=pop, catalog=_catalog(), completeness="complete",
            catalog_sky_weighting="field", selection_redshift_prior="catalog_nz",
        ), "catalog_sky_weighting='conditional'"),
        (lambda: _complete(selection_redshift_prior="volume"), "selection_redshift_prior must"),
        (lambda: _complete(selection_nz_dz=0.01), "selection_nz_dz applies only"),
        (lambda: _nz_analysis(selection_nz_dz=-1.0), "bin width"),
        (lambda: _complete(selection_nz_table=table), "selection_nz_table applies only"),
        (lambda: _nz_analysis(selection_nz_table=table, selection_nz_dz=0.01), "its own bins"),
        (lambda: _nz_analysis(selection_nz_table=([0.1, 0.2], [1.0])), "start at 0"),
    ):
        with pytest.raises(ValueError, match=match):
            call()


def test_bound_log_mu_is_the_catalog_nz_injection_sum():
    """Check log mu and N_eff against a direct injection sum, the n(z) upper edge, the unchanged
    PE evidences, and that the injections' sky positions are neither needed nor read."""
    events, injections = _stores()
    analysis = _nz_analysis()
    bound = bind_analysis(analysis, events=events, injections=injections)
    skyless = bind_analysis(analysis, events=events, injections=_without_sky(injections))
    moved = dataclasses.replace(
        injections, columns={**injections.columns, "ra": np.zeros_like(injections.columns["ra"])}
    )
    elsewhere = bind_analysis(analysis, events=events, injections=moved)
    for theta in (_theta(analysis, 64.0), _theta(analysis, 72.0, slope_shift=-0.4)):
        d = bound.diagnostics(theta)
        log_mu, n_eff = _reference_log_mu(analysis, injections, theta)
        np.testing.assert_allclose(float(d.log_mu), log_mu, rtol=0, atol=1e-10)
        np.testing.assert_allclose(float(d.n_eff), n_eff, rtol=1e-8)
        assert np.isfinite(float(d.log_likelihood))
        for other in (skyless, elsewhere):
            o = other.diagnostics(theta)
            assert (float(o.log_mu), float(o.n_eff), float(o.log_likelihood)) == (
                float(d.log_mu), float(d.n_eff), float(d.log_likelihood)
            )
    default = bind_analysis(_complete(pop_z_horizon=HORIZON), events=events, injections=injections)
    theta = _theta(analysis)
    np.testing.assert_array_equal(
        np.asarray(default.diagnostics(theta).event_log_evidence),
        np.asarray(bound.diagnostics(theta).event_log_evidence),
    )
    assert float(default.diagnostics(theta).log_mu) != float(bound.diagnostics(theta).log_mu)
    # The catalog view holds the pixels of the PE samples only.
    assert bound.catalog.zgals.shape[0] < default.catalog.zgals.shape[0]
    # The upper edge is the smaller horizon, else the catalog depth.
    assert bound.selection_nz.z_max == HORIZON
    for kwargs, z_max in (({"selection_z_horizon": 0.15}, 0.15), ({}, 0.30)):
        nz = _complete(selection_redshift_prior="catalog_nz", **kwargs)
        assert bind_analysis(nz, events=events, injections=injections).selection_nz.z_max == z_max


def test_catalog_nz_refusals_at_binding():
    """Check the refusals of sampled or shifted redshifts and of missing sky positions, the
    wide-kernel warning, and that a binding rebuilt with another n(z) or plan is refused."""
    events, injections = _stores()
    with pytest.raises(RuntimeError, match="carries no injection sky positions"):
        bind_analysis(
            _complete(pop_z_horizon=HORIZON), events=events, injections=_without_sky(injections)
        )
    with pytest.raises(RuntimeError, match="angular model"):
        bind_analysis(
            _nz_analysis(angular="dipole"), events=events, injections=_without_sky(injections)
        )
    # The fixture's kernel (sigma_kde and the redshift errors) is wider than the bins.
    with pytest.warns(RuntimeWarning, match="wider than the catalog n\\(z\\) bins"):
        bound = bind_analysis(_nz_analysis(), events=events, injections=injections)
    for fixed_survey in ({"sigma_kde": 0.01}, {"delta": 0.0}, {"sigma_kde": 0.01, "delta": 0.01}):
        with pytest.raises(ValueError, match="takes galaxy redshifts as exact"):
            bind_analysis(
                _nz_analysis(fixed_survey=fixed_survey), events=events, injections=injections
            )
    default = bind_analysis(_complete(), events=events, injections=injections)
    for rebuilt in (
        lambda: dataclasses.replace(bound, selection_nz=None),
        lambda: dataclasses.replace(bound, analysis=_nz_analysis(selection_z_horizon=0.15)),
        lambda: dataclasses.replace(bound, analysis=_nz_analysis(selection_nz_dz=0.01)),
        lambda: dataclasses.replace(bound, analysis=default.analysis),
        lambda: dataclasses.replace(default, selection_nz=bound.selection_nz),
    ):
        with pytest.raises(ValueError, match="catalog n\\(z\\)"):
            rebuilt()
    # Dropping the n(z) together with the prior leaves the injections without rows.
    with pytest.raises(ValueError, match="no catalog rows"):
        dataclasses.replace(bound, analysis=default.analysis, selection_nz=None)
    # A redshift model switched to the n(z) no longer matches the plan.
    switched = dataclasses.replace(default.analysis.redshift, selection_redshift_prior="catalog_nz")
    with pytest.raises(ValueError, match="disagree on selection_redshift_prior"):
        bind_analysis(
            dataclasses.replace(default.analysis, redshift=switched),
            events=events, injections=injections,
        )
    # Without a horizon, the n(z) may not stop below a galaxy the PE samples pair with.
    shallow = dataclasses.replace(_catalog(), z_depth=0.12)
    with pytest.raises(ValueError, match="set pop_z_horizon"):
        bind_analysis(
            _complete(selection_redshift_prior="catalog_nz", catalog=shallow),
            events=events, injections=injections,
        )


def test_a_supplied_nz_table_replaces_the_histogram_of_the_loaded_catalog():
    """Check that a table of the catalog's own galaxies reproduces its n(z) cut at the horizon,
    and that the plan records the table by digest."""
    events, injections = _stores()
    cat = _catalog().catalog
    edges = np.linspace(0.0, 0.3, 61)
    real = np.arange(cat.zgals.shape[1])[None, :] < np.asarray(cat.ngals)[:, None]
    share = np.asarray(cat.wgals) / np.where(real, cat.wgals, 0.0).sum(axis=1, keepdims=True)
    counts, _ = np.histogram(np.asarray(cat.zgals)[real], bins=edges, weights=share[real])
    own = bind_analysis(_nz_analysis(), events=events, injections=injections)
    same = _nz_analysis(selection_nz_table=(edges, counts))
    bound = bind_analysis(same, events=events, injections=injections)
    assert bound.selection_nz.z_max == HORIZON
    np.testing.assert_allclose(bound.selection_nz.density, own.selection_nz.density, rtol=1e-12)
    settings = same.parameters.catalog_model_settings
    assert "selection_nz_dz" not in settings and len(settings["selection_nz_table_sha256"]) == 64
    tilted = _nz_analysis(selection_nz_table=(edges, counts * (1.0 + edges[1:])))
    assert parameter_plan_semantic(tilted.parameters) != parameter_plan_semantic(same.parameters)


def test_log_mu_table_is_built_and_bound_per_selection_prior():
    """Check that a log mu table builds from skyless injections under catalog_nz, reproduces
    the injection sum at a node, and is refused for the per-pixel prior or another dz."""
    events, injections = _stores()
    injections = dataclasses.replace(injections, attrs={"campaign": "fixture"})

    def analysis(**kwargs):
        return model(
            cosmology=COSMOLOGY, population=Population(MODEL, fixed=FIDUCIALS), catalog=_catalog(),
            completeness="complete", fixed_survey={"sigma_kde": 0.01, "delta": 0.0}, **kwargs,
        )

    nz = analysis(selection_redshift_prior="catalog_nz")
    nodes = {"H0": np.linspace(60.0, 80.0, 5)}
    table = build_log_mu_table(nz, injections=_without_sky(injections), nodes=nodes)
    tabulated = bind_analysis(nz, events=events, log_mu_table=table)
    exact = bind_analysis(nz, events=events, injections=injections)
    theta = np.array([65.0])
    assert float(tabulated.diagnostics(theta).log_mu) == pytest.approx(
        float(exact.diagnostics(theta).log_mu), abs=1e-12
    )
    wider = analysis(selection_redshift_prior="catalog_nz", selection_nz_dz=0.01)
    for other in (analysis(), wider):
        with pytest.raises(ValueError, match="catalog_model"):
            bind_analysis(other, events=events, log_mu_table=table)
