"""Test the tabulated selection integral of ``bind_analysis(..., log_mu_table=...)``."""

from __future__ import annotations

import warnings
from dataclasses import replace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import darksirens as ds
from darksirens import Population, model
from darksirens.inference.guard_report import guard_report, selection_coverage
from darksirens.inference.public import _prior_transform
from darksirens.inference.run_fingerprint import (
    likelihood_options_semantic,
    stated_likelihood_options,
)
from darksirens.runtime_binding import bind_analysis
from darksirens.selection.log_mu_table import (
    LogMuTable,
    load_log_mu_table,
    log_mu_table_settings,
    make_log_mu_interpolator,
    save_log_mu_table,
)
from darksirens.selection.log_mu_table_builder import build_log_mu_table

from test_partial_fixing import COSMOLOGY, FIDUCIALS, LABELS, MODEL, _catalog, _stores

H0_NODES = np.linspace(55.0, 85.0, 7)
ALL_POP = dict(FIDUCIALS)
SURVEY = {
    "spectral": {},
    "incomplete": {"log10n0": -2.5, "sigma_kde": 0.01, "delta": 0.0},
    "complete": {"sigma_kde": 0.01, "delta": 0.0},
}


def _analysis(kind):
    kwargs = {}
    if kind != "spectral":
        kwargs = dict(catalog=_catalog(), fixed_survey=SURVEY[kind])
    if kind == "incomplete":
        kwargs.update(count_ratio="row", n0_units="physical")
    if kind == "complete":
        kwargs["completeness"] = "complete"
    return model(cosmology=COSMOLOGY, population=Population(MODEL, fixed=ALL_POP), **kwargs)


def _table(kind="spectral", slope=-3.0, err=1e-3, interp_err=0.05):
    log_mu = slope * np.log(H0_NODES / 70.0) - 1.0
    return LogMuTable(
        labels=("H0",), nodes=(H0_NODES,), log_mu=log_mu, log_mu_err=np.full_like(log_mu, err),
        interp_err=interp_err, fixed=_analysis(kind).parameters.fixed_values(),
        settings=log_mu_table_settings(_analysis(kind)), injection_attrs={"campaign": "fixture"},
    )


def test_round_trip_and_interpolation(tmp_path):
    """Check the saved table reads back unchanged, interpolates linearly with its N_eff,
    and that a malformed file is refused."""
    path = tmp_path / "log_mu.h5"
    save_log_mu_table(path, _table())
    table = load_log_mu_table(path)
    assert table.labels == ("H0",) and table.fixed == _table().fixed
    assert table.settings == _table().settings and table.injection_attrs == {"campaign": "fixture"}
    np.testing.assert_array_equal(table.log_mu, _table().log_mu)
    fn = make_log_mu_interpolator(table)
    log_mu, n_eff = fn([H0_NODES[2]])
    assert float(log_mu) == table.log_mu[2]
    np.testing.assert_allclose(float(n_eff), 1.0 / (1e-3**2 + 0.05**2), rtol=1e-12)
    mid = 0.5 * (H0_NODES[2] + H0_NODES[3])
    np.testing.assert_allclose(
        float(fn([mid])[0]), 0.5 * (table.log_mu[2] + table.log_mu[3]), rtol=1e-14
    )
    with pytest.raises(ValueError, match="outside the log mu table"):
        fn([100.0])
    assert [float(x) for x in jax.jit(fn)([100.0])] == [-np.inf, 0.0]
    nan_log_mu = table.log_mu.copy()
    nan_log_mu[1] = np.nan
    for name, value, match in (
        ("format_version", "darksirens-other-table-1.0", "format_version"),
        ("log_mu_err", np.zeros(3), "log_mu_err has shape"),
        ("log_mu", nan_log_mu, "log_mu must be finite"),
        ("nodes/0", H0_NODES[::-1], "must strictly increase"),
        ("log_mu", None, "no dataset 'log_mu'"),
        ("log_mu", {}, "no dataset 'log_mu'"),
        ("nodes/1", H0_NODES, "1 axis labels but 2 node arrays"),
        ("interp_err", None, "interp_err and fixed are required"),
        ("interp_err", np.zeros(2), ""),
        ("fixed", None, "interp_err and fixed are required"),
        ("fixed", "[]", "must be JSON objects"),
        ("settings", None, "no dataset 'settings'"),
        ("settings", "[]", "must be JSON objects"),
        ("injection_attrs", None, "no group 'injection_attrs'"),
        ("fixed", '{"Om0": null}', ""),
        ("fixed", '{"Om0": {"value": 0.3}}', ""),
    ):
        save_log_mu_table(path, table)
        with h5py.File(path, "a") as f:
            where = f.attrs if name in f.attrs else f
            if name in where:
                del where[name]
            if isinstance(value, dict):
                f.create_group(name)
            elif value is not None:
                where[name] = value
        with pytest.raises(ValueError, match=f"log mu table .*log_mu.h5': .*{match}"):
            load_log_mu_table(path)


@pytest.mark.parametrize("kind", ("spectral", "incomplete", "complete"))
def test_table_replaces_the_selection_sum(kind):
    """Check that a bound table supplies ``log mu`` and its ``N_eff`` to the guards and the
    Monte-Carlo term, gives -inf outside it when traced, and leaves the event terms unchanged."""
    events, injections = _stores()
    analysis = _analysis(kind)
    assert SURVEY[kind].items() <= analysis.parameters.fixed_values().items()
    table = _table(kind)
    with_injections = bind_analysis(analysis, events=events, injections=injections)
    tabulated = bind_analysis(analysis, events=events, log_mu_table=table)
    theta = np.array([72.0])
    d_inj = with_injections.diagnostics(theta)
    d_tab = tabulated.diagnostics(theta)
    np.testing.assert_array_equal(
        np.asarray(d_tab.event_log_evidence), np.asarray(d_inj.event_log_evidence)
    )
    want_log_mu, want_n_eff = (float(x) for x in make_log_mu_interpolator(table)([72.0]))
    assert float(d_tab.log_mu) == want_log_mu and float(d_tab.n_eff) == want_n_eff
    n = events.n_events
    events_sum = float(jnp.sum(d_tab.event_log_evidence))
    np.testing.assert_allclose(float(tabulated(theta)), events_sum - n * want_log_mu, rtol=1e-12)
    for fn in (tabulated, tabulated.diagnostics):
        for H0 in (90.0, np.nan):
            with pytest.raises(ValueError, match=f"H0 = {H0} is outside the log mu table"):
                fn(np.array([H0]))
    # The placeholder injections hold no live draw and injections cannot carry a table.
    assert float(replace(tabulated, log_mu_table=None)(theta)) == -np.inf
    with pytest.raises(ValueError, match="must carry no injections"):
        replace(with_injections, log_mu_table=table)
    with pytest.raises(ValueError, match="reads no injections"):
        selection_coverage(tabulated, [theta])
    # The guard report carries the table's error budget and warns when it is large.
    plan = analysis.parameters
    with pytest.warns(UserWarning, match="log mu table's error reaches"):
        report = guard_report(tabulated, _prior_transform(plan), plan.labels, n_draws=2)
    assert report["log_mu_table"] == {
        "sigma_log_mu": table.sigma_log_mu, "sigma_nats": n * table.sigma_log_mu
    }
    assert "selection_coverage" not in report and report["guarded"] == 0
    accurate = replace(tabulated, log_mu_table=_table(kind, interp_err=0.005))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        guard_report(accurate, _prior_transform(plan), plan.labels, n_draws=2)
    if kind != "spectral":
        return
    # The table's error acts as N_eff: the Farr term reads it and the hard guard refuses it.
    farr = replace(tabulated, selection_mc_correction="farr")
    want_farr = events_sum - n * want_log_mu + n * (n + 3) / (2 * want_n_eff)
    np.testing.assert_allclose(float(farr(theta)), want_farr, rtol=1e-12)
    assert float(replace(tabulated, log_mu_table=_table(interp_err=0.2))(theta)) == -np.inf
    # The soft guard penalizes it instead.
    soft = replace(tabulated, selection_neff_soft_guard=True)
    penalized = float(replace(soft, log_mu_table=_table(interp_err=0.2))(theta))
    assert -np.inf < penalized < float(tabulated(theta)) - 1e3
    exact = replace(tabulated, log_mu_table=_table(err=0.0, interp_err=0.0))
    assert float(exact.diagnostics(theta).n_eff) == np.inf
    exact_farr = replace(farr, log_mu_table=exact.log_mu_table)
    for value in (exact.diagnostics(theta).log_likelihood, exact_farr(theta)):
        np.testing.assert_allclose(float(value), events_sum - n * want_log_mu, rtol=1e-12)
    float32 = bind_analysis(analysis, events=events, log_mu_table=table, compute_dtype="float32")
    np.testing.assert_allclose(float(float32(theta)), float(tabulated(theta)), rtol=1e-6)

    # Traced calls give -inf outside the table and at NaN; both edges are inside.
    def traced(t):
        return tabulated(t)

    for fn in (jax.jit(traced), tabulated.as_pytree_callable(), soft.as_pytree_callable()):
        for H0 in (90.0, 50.0, np.nan):
            assert float(fn(jnp.array([H0]))) == -np.inf
        for H0 in (theta[0], H0_NODES[0], H0_NODES[-1]):
            value = float(fn(jnp.array([H0])))
            assert np.isfinite(value)
            np.testing.assert_allclose(value, float(tabulated(np.array([H0]))), rtol=1e-12)
    # The table's arrays are read from the pytree, not baked into the program.
    at_node = jnp.array([H0_NODES[3]])
    fn = farr.as_pytree_callable()
    for array in (H0_NODES, table.log_mu, np.square(table.log_mu_err)):
        changed = jax.tree_util.tree_map(
            lambda x: 1.01 * x if np.array_equal(x, array) else x, fn
        )
        assert float(changed(at_node)) != float(fn(at_node))


def test_table_must_cover_every_sampled_parameter_and_the_prior():
    """Check that binding refuses a table that does not fit the analysis, its fixed values,
    or its prior, and refuses the arguments a table excludes."""
    events, injections = _stores()
    spectral = _analysis("spectral")
    fixed = spectral.parameters.fixed_values()
    sampled_pop = model(cosmology=COSMOLOGY, population=Population(MODEL))
    with pytest.raises(ValueError, match="no axis for the sampled parameter"):
        bind_analysis(sampled_pop, events=events, log_mu_table=_table())
    for span in ((62.0, 85.0), (55.0, 78.0)):
        narrow = replace(_table(), nodes=(np.linspace(*span, len(H0_NODES)),))
        with pytest.raises(ValueError, match="does not span the prior"):
            bind_analysis(spectral, events=events, log_mu_table=narrow)
    cp = ds.Counterpart(z=0.105, dz=0.02, pixel=0)
    bright = model(
        cosmology=COSMOLOGY, population=Population(MODEL, fixed=ALL_POP), counterparts=(cp,),
        counterpart_nside=1,
    )
    field = model(
        cosmology=COSMOLOGY, population=Population(MODEL, fixed=ALL_POP),
        catalog=[_catalog(), _catalog()], catalog_sky_weighting="field",
    )
    for analysis in (bright, field):
        with pytest.raises(ValueError, match="applies to spectral"):
            bind_analysis(analysis, events=events, log_mu_table=_table())
    for labels, match in (
        (("H0", "PL.alpha", LABELS[1]), "name a parameter twice"),
        (("H0", "bogus"), r"axes \['bogus'\] are not parameters"),
    ):
        nodes = (H0_NODES,) + (np.array([2.0, 3.0]),) * (len(labels) - 1)
        grid = np.zeros(tuple(len(n) for n in nodes))
        rest = {key: value for key, value in fixed.items() if key not in labels}
        with pytest.raises(ValueError, match=match):
            bind_analysis(spectral, events=events, log_mu_table=LogMuTable(
                labels, nodes, grid, grid, 0.0, fixed=rest, settings=_table().settings,
                injection_attrs=_table().injection_attrs,
            ))
    missing = {key: value for key, value in fixed.items() if key != "Om0"}
    for table_fixed, match in (
        (missing, "Om0: analysis 0.3075, table None"),
        (fixed | {"Om0": 0.3}, "Om0: analysis 0.3075, table 0.3"),
        (fixed | {"bogus": 1.0}, r"fixed values \['bogus'\] are not parameters"),
        (fixed | {"PL.alpha": fixed[LABELS[1]]}, "fixed values .* name a parameter twice"),
    ):
        table = replace(_table(), fixed=table_fixed)
        with pytest.raises(ValueError, match=match):
            bind_analysis(spectral, events=events, log_mu_table=table)
    # Every setting the selection integral depends on is compared.
    with pytest.raises(ValueError, match="does not record the settings"):
        bind_analysis(spectral, events=events, log_mu_table=replace(_table(), settings={}))
    fixed_pop = Population(MODEL, fixed=ALL_POP)
    horizon = model(cosmology=COSMOLOGY, population=fixed_pop, selection_z_horizon=0.105)
    complete = _analysis("complete")
    catalog = complete.redshift.catalog
    moved = replace(catalog, catalog=catalog.catalog._replace(zgals=catalog.catalog.zgals + 1e-3))
    other_catalog = replace(complete, redshift=replace(complete.redshift, catalog=moved))
    for analysis, kind, match in (
        (horizon, "spectral", "z_horizons.selection_z_horizon: analysis 0.105, table None"),
        (complete, "spectral", "redshift: analysis 'CompleteCatalogRedshift'"),
        (other_catalog, "complete", "catalog.sha256: analysis"),
        (replace(spectral, angular_model="other"), "spectral", "angular_model: analysis 'other'"),
    ):
        with pytest.raises(ValueError, match=match):
            bind_analysis(analysis, events=events, log_mu_table=_table(kind))
    for name, value in (("model", "other"), ("shared_beta", False)):
        settings = _table().settings
        settings["population"] = settings["population"] | {name: value}
        with pytest.raises(ValueError, match=f"population.{name}: analysis"):
            bind_analysis(spectral, events=events, log_mu_table=replace(_table(), settings=settings))
    # The events must have been selected by the cut the table's injections were.
    cut = replace(events, attrs={"far_max": 0.5})
    with pytest.raises(RuntimeError, match="select their events differently"):
        bind_analysis(spectral, events=cut, log_mu_table=replace(
            _table(), injection_attrs={"far_threshold": 1.0}
        ))
    with pytest.raises(ValueError, match="attributes of its injections"):
        bind_analysis(
            spectral, events=events, log_mu_table=replace(_table(), injection_attrs={})
        )
    with pytest.raises(TypeError, match="must be a LogMuTable or the path"):
        bind_analysis(spectral, events=events, log_mu_table=3.0)
    with pytest.raises(ValueError, match="injections must be omitted"):
        bind_analysis(spectral, events=events, injections=injections, log_mu_table=_table())
    with pytest.raises(TypeError, match="with a log_mu_table requires events"):
        ds.infer(spectral, log_mu_table=_table())
    with pytest.raises(ValueError, match="injections must be omitted"):
        ds.log_likelihood(spectral, events=events, injections=injections, log_mu_table=_table())


def test_table_enters_the_fingerprint(tmp_path):
    """Check that the run fingerprint records a digest of the table, the same for a path, an
    object, and a mapping, and nothing without a table."""
    events, injections = _stores()
    path = tmp_path / "log_mu.h5"
    save_log_mu_table(path, _table())
    bound = bind_analysis(_analysis("spectral"), events=events, log_mu_table=str(path))
    entry = likelihood_options_semantic(bound)["log_mu_table"]
    assert likelihood_options_semantic({"log_mu_table": _table()})["log_mu_table"] == entry
    assert likelihood_options_semantic({"log_mu_table": path})["log_mu_table"] == entry
    plain = bind_analysis(_analysis("spectral"), events=events, injections=injections)
    assert "log_mu_table" not in likelihood_options_semantic(plain)
    # A saved result states the table too, and nothing without one.
    assert stated_likelihood_options(bound)["log_mu_table"] == entry
    assert "log_mu_table" not in stated_likelihood_options(plain)
    for other in (
        _table(slope=-2.0), _table(err=2e-3), _table(interp_err=0.06),
        replace(_table(), labels=("H1",)), replace(_table(), settings={}),
        replace(_table(), fixed=_table().fixed | {"w0": -0.9}),
    ):
        assert likelihood_options_semantic({"log_mu_table": other})["log_mu_table"] != entry
    with pytest.raises(TypeError, match="must be a LogMuTable or the path"):
        likelihood_options_semantic({"log_mu_table": 3.0})


def test_table_axes_can_be_any_parameter_of_the_analysis():
    """Check that axes may be fixed or sampled parameters, named by label or ASCII name."""
    events, _ = _stores()
    free = LABELS[1]
    fixed = {label: FIDUCIALS[label] for label in LABELS if label != free}
    analysis = model(cosmology=COSMOLOGY, population=Population(MODEL, fixed=fixed))
    plan = analysis.parameters
    lo, hi = (dict(zip(plan.labels, bound)) for bound in (plan.lower, plan.upper))
    held = plan.fixed_values()
    # Sampled axes span their priors; the three fixed ones bracket their values.
    labels = ("H0", free, "Om0", "w0", LABELS[0])
    nodes = tuple(
        np.linspace(lo[label], hi[label], 3) if label in lo
        else np.array([held[label] - 1.0, held[label] + 1.0])
        for label in labels
    )
    grid = np.meshgrid(*nodes, indexing="ij")
    # Multilinear in the two sampled axes: the interpolation is exact.
    log_mu = 0.1 * grid[0] + 2.0 * grid[1] + 0.01 * grid[0] * grid[1] - 3.0 * grid[2]
    rest = {label: value for label, value in held.items() if label not in labels}
    rest["PL.m_min"] = rest.pop(LABELS[2])
    table = LogMuTable(
        labels=labels, nodes=nodes, log_mu=log_mu, log_mu_err=np.zeros_like(log_mu),
        interp_err=0.0, fixed=rest, settings=log_mu_table_settings(analysis),
        injection_attrs={"campaign": "fixture"},
    )
    # An axis or a fixed value may be given by the parameter's ASCII name.
    named = replace(table, labels=("H0", "PL.alpha", "Om0", "w0", LABELS[0]))
    with pytest.warns(UserWarning, match="5 axes"):
        bound = bind_analysis(analysis, events=events, log_mu_table=named)
    assert bound.log_mu_table.labels == labels and LABELS[2] in bound.log_mu_table.fixed
    at = {"H0": 71.3, free: 0.4 * lo[free] + 0.6 * hi[free]}
    theta = np.array([at[label] for label in plan.labels])
    want = 0.1 * at["H0"] + 2.0 * at[free] + 0.01 * at["H0"] * at[free] - 3.0 * held["Om0"]
    np.testing.assert_allclose(float(bound.diagnostics(theta).log_mu), want, rtol=1e-12)
    # Both namings bind to one digest. Tables with two axes swapped do not share it.
    entry = likelihood_options_semantic(bound)["log_mu_table"]
    with pytest.warns(UserWarning, match="5 axes"):
        by_label = bind_analysis(analysis, events=events, log_mu_table=table)
    assert likelihood_options_semantic(by_label)["log_mu_table"] == entry
    swapped = replace(table, labels=("H0", free, "w0", "Om0", LABELS[0]))
    assert likelihood_options_semantic({"log_mu_table": swapped})["log_mu_table"] != entry


@pytest.mark.parametrize("kind", ("spectral", "incomplete", "complete"))
def test_built_table_reproduces_the_injection_sum(kind):
    """Check that a built table gives the injection likelihood at its nodes, stays within its
    stated error between them, and carries the records that binding checks."""
    events, injections = _stores()
    injections = replace(injections, attrs={"campaign": "fixture"})
    analysis = _analysis(kind)
    nodes = {"H0": np.linspace(55.0, 85.0, 13)}
    table = build_log_mu_table(analysis, injections=injections, nodes=nodes)
    assert table.injection_attrs == {"campaign": "fixture"}
    with_injections = bind_analysis(analysis, events=events, injections=injections)
    tabulated = bind_analysis(
        analysis, events=events, log_mu_table=replace(table, interp_err=0.0)
    )
    for H0 in (55.0, 70.0, 85.0):
        want, got = (b.diagnostics(np.array([H0])) for b in (with_injections, tabulated))
        np.testing.assert_allclose(float(got.log_mu), float(want.log_mu), rtol=1e-12)
        np.testing.assert_allclose(float(got.n_eff), float(want.n_eff), rtol=1e-10)
    centers = 0.5 * (nodes["H0"][1:] + nodes["H0"][:-1])
    errors = [
        abs(float(tabulated.diagnostics(np.array([H0])).log_mu)
            - float(with_injections.diagnostics(np.array([H0])).log_mu))
        for H0 in centers
    ]
    np.testing.assert_allclose(table.interp_err, max(errors), rtol=1e-9)
    if kind != "spectral":
        return
    for bad, match in (
        ({"H0": nodes["H0"], "Om0": [0.2, 0.4]}, "name every sampled parameter once"),
        ({"H0": nodes["H0"][::-1]}, "must strictly increase"),
        ({"H0": [70.0, 1e5]}, "no injection has weight there"),
    ):
        with pytest.raises(ValueError, match=match):
            build_log_mu_table(analysis, injections=injections, nodes=bad)
    # The axes keep the order of the mapping, not that of the sampled parameters.
    free = LABELS[1]
    fixed = {label: FIDUCIALS[label] for label in LABELS if label != free}
    analysis = model(cosmology=COSMOLOGY, population=Population(MODEL, fixed=fixed))
    nodes = {"PL.alpha": [2.0, 3.0], "H0": [60.0, 70.0, 80.0]}
    # Sky positions are not needed here, nor is a PE spin ceiling before the table is bound.
    no_sky = {key: v for key, v in injections.columns.items() if key not in ("ra", "dec")}
    skyless = replace(injections, columns=no_sky, attrs={"spin_basis": "chieff_reference"})
    table = build_log_mu_table(analysis, injections=skyless, nodes=nodes)
    assert table.injection_attrs == skyless.attrs
    assert table.labels == (free, "H0") and table.log_mu.shape == (2, 3)
    at = {free: 3.0, "H0": 60.0}
    theta = np.array([at[label] for label in analysis.parameters.labels])
    want = bind_analysis(analysis, events=events, injections=injections).diagnostics(theta)
    assert table.log_mu[1, 0] == float(want.log_mu)
