"""Test the selection and population redshift horizons of ``ds.model``.

Each likelihood (spectral, incomplete catalog, complete catalog) is checked
for horizons that lie beyond the data, cut the injections, or cut the PE
samples. One test checks that the run fingerprint records set horizons and
one that invalid horizons and unsupported analyses are refused.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from darksirens import Counterpart, Population
from darksirens.cosmology.distances import z_of_dL
from darksirens.inference.run_fingerprint import parameter_plan_semantic
from darksirens.runtime_binding import bind_analysis

from test_partial_fixing import COSMOLOGY, FIDUCIALS, MODEL, TAIL, _catalog, _stores, model

KINDS = ("spectral", "incomplete", "complete")
H0 = 70.0


def _analysis(kind, **horizons):
    kwargs = {}
    if kind == "incomplete":
        kwargs = dict(catalog=_catalog(), fixed_survey={"log10n0": -2.5, "sigma_kde": 0.01})
    elif kind == "complete":
        kwargs = dict(
            catalog=_catalog(), completeness="complete", fixed_survey={"sigma_kde": 0.01}
        )
    return model(
        cosmology=COSMOLOGY, population=Population(MODEL, fixed=TAIL), **horizons, **kwargs
    )


def _theta(analysis):
    values = {"H0": H0, "delta": 0.0, **FIDUCIALS}
    return np.array([values[label] for label in analysis.parameters.labels])


def _z(dL):
    return np.asarray(z_of_dL(np.asarray(dL), H0, COSMOLOGY.Om0, -1.0, 0.0))


def _value(analysis, events, injections):
    bound = bind_analysis(analysis, events=events, injections=injections)
    return float(bound(_theta(analysis)))


def _keep_injections(injections, keep):
    columns = {key: np.asarray(value)[keep] for key, value in injections.columns.items()}
    return dataclasses.replace(
        injections,
        columns=columns,
        n_injections=int(np.sum(keep)),
        prior_wt=np.asarray(injections.prior_wt)[keep],
    )


@pytest.mark.parametrize("kind", KINDS)
def test_horizons_beyond_the_data_change_nothing(kind):
    """Check that horizons above every sample leave the likelihood unchanged."""
    events, injections = _stores()
    base = _value(_analysis(kind), events, injections)
    far = _value(
        _analysis(kind, selection_z_horizon=1.0, pop_z_horizon=1.0), events, injections
    )
    assert np.isfinite(base)
    assert far == base


@pytest.mark.parametrize("kind", KINDS)
def test_selection_horizon_drops_injections_beyond_it(kind):
    """Check that a selection horizon equals removing the injections beyond it."""
    events, injections = _stores()
    z_sel = _z(injections.columns["dL"])
    horizon = float(np.quantile(z_sel, 0.7))
    keep = z_sel <= horizon
    assert 0 < keep.sum() < keep.size
    got = _value(_analysis(kind, selection_z_horizon=horizon), events, injections)
    want = _value(_analysis(kind), events, _keep_injections(injections, keep))
    assert np.isfinite(want)
    assert abs(got - want) <= 1e-10 * abs(want), (got, want)


@pytest.mark.parametrize("kind", KINDS)
def test_pop_horizon_above_every_pe_sample_is_the_selection_horizon(kind):
    """Check that a population horizon above the PE samples cuts only the injections."""
    events, injections = _stores()
    z_pe_max = float(_z(events.columns["dL"]).max())
    z_sel_max = float(_z(injections.columns["dL"]).max())
    assert z_pe_max < z_sel_max
    horizon = 0.5 * (z_pe_max + z_sel_max)
    pop = _value(_analysis(kind, pop_z_horizon=horizon), events, injections)
    sel = _value(_analysis(kind, selection_z_horizon=horizon), events, injections)
    base = _value(_analysis(kind), events, injections)
    assert pop == sel
    assert pop != base


@pytest.mark.parametrize("kind", KINDS)
def test_pop_horizon_below_every_pe_sample_has_no_support(kind):
    """Check that a population horizon below every PE sample gives ``-inf``."""
    events, injections = _stores()
    horizon = 0.5 * float(_z(events.columns["dL"]).min())
    assert _value(_analysis(kind, pop_z_horizon=horizon), events, injections) == -np.inf


def test_fingerprint_records_set_horizons_only():
    """Check that the plan's fingerprint block lists horizons only when they are set."""
    base = _analysis("complete")
    both = _analysis("complete", selection_z_horizon=0.5, pop_z_horizon=0.8)
    assert "z_horizons" not in parameter_plan_semantic(base.parameters)
    assert parameter_plan_semantic(both.parameters)["z_horizons"] == {
        "selection_z_horizon": 0.5,
        "pop_z_horizon": 0.8,
    }


@pytest.mark.parametrize(
    "value, error",
    [(True, TypeError), (np.bool_(True), TypeError), ("0.5", TypeError), (np.array([0.5]), TypeError),
     (0.0, ValueError), (-1.0, ValueError), (np.nan, ValueError), (np.inf, ValueError)],
)
def test_invalid_horizons_are_refused(value, error):
    """Check that a horizon that is not a finite positive number raises."""
    for name in ("selection_z_horizon", "pop_z_horizon"):
        with pytest.raises(error, match=name):
            _analysis("spectral", **{name: value})


def test_horizons_are_refused_for_bright_and_field_analyses():
    """Check that bright-siren and field-weighted analyses refuse a horizon."""
    population = Population(MODEL, fixed=FIDUCIALS)
    unsupported = (
        dict(
            counterparts=(Counterpart(z=0.10, dz=0.02, pixel=0, sky_marginalized=False),),
            counterpart_nside=1,
        ),
        dict(catalog=_catalog(), catalog_sky_weighting="field"),
    )
    for kwargs in unsupported:
        with pytest.raises(ValueError, match="pop_z_horizon applies to"):
            model(cosmology=COSMOLOGY, population=population, pop_z_horizon=0.5, **kwargs)
