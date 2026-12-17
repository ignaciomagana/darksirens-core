from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from darksirens import Cosmology, Population, model
from darksirens.analysis import IncompleteCatalogRedshift, ParameterPlan
from darksirens.cosmology.parameters import CosmologyParameters
from darksirens.cosmology.volume import log_comoving_volume_prior
from darksirens.gw import make_gw_event
from darksirens.inference.target import combine_parameter_plans
from darksirens.likelihood.hierarchical import spectral_siren_log_likelihood
from darksirens.likelihood.host_density import (
    HostDensityLikelihoodDiagnostics,
    host_density_log_likelihood,
    make_host_density_target,
)


UNIFORM = ("uniform", None, None)
MAX_VAR = 1.0e6


def _plan(labels=(), *, constraints=()):
    n = len(labels)
    return ParameterPlan(
        labels=tuple(labels),
        lower=tuple(-1.0 for _ in range(n)),
        upper=tuple(1.0 for _ in range(n)),
        prior_kinds=tuple(UNIFORM for _ in range(n)),
        joint_constraints=tuple(constraints),
    )


class VolumeRedshiftModel:
    def __init__(self, plan=None):
        self.plan = _plan() if plan is None else plan
        self.density_states = []
        self.aux_calls = 0
        self.aux_state = None

    def parameter_spec(self):
        return self.plan

    def log_density(self, z, pixel, cosmology, parameters, state):
        self.density_states.append(state)
        return log_comoving_volume_prior(z, cosmology)

    def log_auxiliary_likelihood(self, parameters, state):
        self.aux_calls += 1
        self.aux_state = state
        if len(self.plan.labels) == 0:
            return 0.0
        return parameters[0]


def _runtime_events():
    nsamp = 4
    nsel = 256

    pe_m1 = np.array([34.0, 36.0, 38.0, 40.0])
    pe_ra = np.array([0.2, 1.3, 2.4, 4.7])
    pe_dec = np.array([-0.35, -0.10, 0.20, 0.45])
    pe_cos = np.cos(pe_dec)
    pe = make_gw_event(
        m1det=pe_m1,
        m2det=0.8 * pe_m1,
        dL=np.array([430.0, 465.0, 500.0, 535.0]),
        chieff=np.array([-0.02, 0.00, 0.01, 0.03]),
        prior_wt=np.ones(nsamp),
        pixels=np.array([0, 1, 2, 3], dtype=np.int32),
        nx=pe_cos * np.cos(pe_ra),
        ny=pe_cos * np.sin(pe_ra),
        nz=np.sin(pe_dec),
    )

    sel_m1 = np.linspace(33.0, 41.0, nsel)
    sel_ra = np.linspace(0.05, 2.0 * np.pi - 0.05, nsel)
    sel_dec = np.linspace(-0.6, 0.6, nsel)
    sel_cos = np.cos(sel_dec)
    selection = make_gw_event(
        m1det=sel_m1,
        m2det=0.8 * sel_m1,
        dL=np.linspace(410.0, 555.0, nsel),
        chieff=np.linspace(-0.04, 0.04, nsel),
        prior_wt=np.ones(nsel),
        pixels=np.mod(np.arange(nsel), 12).astype(np.int32),
        nx=sel_cos * np.cos(sel_ra),
        ny=sel_cos * np.sin(sel_ra),
        nz=np.sin(sel_dec),
    )
    return pe, selection, nsamp, nsel


def _base_analysis(*, angular="isotropic", **horizons):
    return model(
        cosmology=Cosmology(H0=67.74, Om0=0.3075),
        population=Population("powerlaw+peak", fixed=True),
        angular=angular,
        **horizons,
    )


def _direct_spectral(base, pe, selection, nsamp, nsel, *, angular_params=None, **horizons):
    return spectral_siren_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(base.parameters.fixed_population),
        pe,
        selection,
        1,
        nsamp,
        float(nsel),
        pop_model=base.population.model_name,
        shared_beta=base.population.shared_beta,
        shared_spin=base.population.shared_spin,
        shared_gamma=base.population.shared_gamma,
        angular_model=base.angular_model,
        angular_params=angular_params,
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
        **horizons,
    )


def test_volume_model_is_exact_spectral_wrapper_and_states_are_separate():
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis()
    redshift = VolumeRedshiftModel()
    pe_state = object()
    selection_state = object()
    auxiliary_state = object()

    expected = _direct_spectral(base, pe, selection, nsamp, nsel)
    actual = host_density_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(base.parameters.fixed_population),
        np.empty(0),
        pe,
        pe_state,
        selection,
        selection_state,
        1,
        nsamp,
        float(nsel),
        redshift_model=redshift,
        pop_model=base.population.model_name,
        auxiliary_state=auxiliary_state,
        shared_beta=base.population.shared_beta,
        shared_spin=base.population.shared_spin,
        shared_gamma=base.population.shared_gamma,
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
    )

    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert np.isfinite(float(actual))
    assert any(state is pe_state for state in redshift.density_states)
    assert any(state is selection_state for state in redshift.density_states)
    assert redshift.aux_calls == 1
    assert redshift.aux_state is auxiliary_state

    # A horizon reaches the wrapper exactly, and the compiled target to rounding.
    horizon = dict(selection_z_horizon=0.105)
    cut = _direct_spectral(base, pe, selection, nsamp, nsel, **horizon)
    wrapped = host_density_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(base.parameters.fixed_population),
        np.empty(0),
        pe,
        None,
        selection,
        None,
        1,
        nsamp,
        float(nsel),
        redshift_model=VolumeRedshiftModel(),
        pop_model=base.population.model_name,
        shared_beta=base.population.shared_beta,
        shared_spin=base.population.shared_spin,
        shared_gamma=base.population.shared_gamma,
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
        **horizon,
    )
    np.testing.assert_array_equal(np.asarray(wrapped), np.asarray(cut))
    target = make_host_density_target(
        _base_analysis(**horizon),
        redshift_model=VolumeRedshiftModel(),
        gw_pe=pe,
        gw_selection=selection,
        pe_state=None,
        selection_state=None,
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel),
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
    )
    np.testing.assert_allclose(
        np.asarray(target.log_likelihood(np.empty(0))), np.asarray(cut), rtol=1e-12
    )
    assert float(cut) != float(expected)


def test_auxiliary_term_is_added_exactly_once_and_reported():
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis()
    redshift = VolumeRedshiftModel(_plan(("eta",)))
    eta = 0.25

    expected = _direct_spectral(base, pe, selection, nsamp, nsel)
    diagnostics = host_density_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(base.parameters.fixed_population),
        np.array([eta]),
        pe,
        object(),
        selection,
        object(),
        1,
        nsamp,
        float(nsel),
        redshift_model=redshift,
        pop_model=base.population.model_name,
        auxiliary_state="counts",
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
        return_diagnostics=True,
    )

    assert isinstance(diagnostics, HostDensityLikelihoodDiagnostics)
    np.testing.assert_array_equal(
        np.asarray(diagnostics.log_likelihood),
        np.asarray(expected + eta),
    )
    np.testing.assert_array_equal(
        np.asarray(diagnostics.log_auxiliary_likelihood),
        np.asarray(eta),
    )
    assert redshift.aux_calls == 1
    assert redshift.aux_state == "counts"


def test_combine_parameter_plans_offsets_constraints_and_rejects_duplicates():
    first = _plan(("a", "b"), constraints=(("ordered_le", (0, 1)),))
    second = _plan(
        ("c", "d", "e"),
        constraints=(("ball3", (0, 1, 2)),),
    )
    combined = combine_parameter_plans(first, second)
    assert combined.labels == ("a", "b", "c", "d", "e")
    assert combined.joint_constraints == (
        ("ordered_le", (0, 1)),
        ("ball3", (2, 3, 4)),
    )
    assert combined.n_cosmology == 0
    assert combined.n_population == 0
    assert combined.n_catalog == 0
    assert combined.n_angular == 0

    with pytest.raises(ValueError, match="combined ParameterPlan labels must be unique"):
        combine_parameter_plans(first, _plan(("b",)))


def test_target_builder_preserves_base_angular_model_and_extension_order():
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis(angular="dipole")
    redshift = VolumeRedshiftModel(_plan(("eta",)))

    target = make_host_density_target(
        base,
        redshift_model=redshift,
        gw_pe=pe,
        gw_selection=selection,
        pe_state="pe",
        selection_state="selection",
        auxiliary_state="aux",
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel),
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
    )

    assert target.parameters.labels == base.parameters.labels + ("eta",)
    angular = np.zeros(base.parameters.n_angular)
    angular[0] = 0.2
    eta = 0.1
    theta = np.concatenate([angular, np.array([eta])])

    expected = host_density_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(base.parameters.fixed_population),
        np.array([eta]),
        pe,
        "pe",
        selection,
        "selection",
        1,
        nsamp,
        float(nsel),
        redshift_model=redshift,
        pop_model=base.population.model_name,
        auxiliary_state="aux",
        shared_beta=base.population.shared_beta,
        shared_spin=base.population.shared_spin,
        shared_gamma=base.population.shared_gamma,
        angular_model="dipole",
        angular_params=angular,
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
    )
    actual = target.log_likelihood(theta)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    # The dipole is constrained to its ball by the plan, so no offset.
    assert target.log_prior_volume_fraction == 0.0


def test_target_builder_declares_the_angular_prior_volume_offset():
    """A multipole sky rejects part of its coefficient box, so ds.infer has to
    record logZ_corrected for this target as for an ordinary analysis."""
    from darksirens.population.angular import angular_log_prior_volume_correction

    pe, selection, nsamp, nsel = _runtime_events()
    target = make_host_density_target(
        _base_analysis(angular="multipole"),
        redshift_model=VolumeRedshiftModel(),
        gw_pe=pe,
        gw_selection=selection,
        pe_state=None,
        selection_state=None,
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel),
    )
    expected = angular_log_prior_volume_correction("multipole")
    assert expected < -0.4
    assert target.log_prior_volume_fraction == expected


def test_target_builder_rejects_catalog_bearing_base_analysis():
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis()
    bad = replace(base, redshift=IncompleteCatalogRedshift(object()))

    with pytest.raises(ValueError, match="catalog-free SpectralRedshift"):
        make_host_density_target(
            bad,
            redshift_model=VolumeRedshiftModel(),
            gw_pe=pe,
            gw_selection=selection,
            pe_state=None,
            selection_state=None,
            n_events=1,
            nsamp=nsamp,
            n_draw=float(nsel),
        )


def test_redshift_model_contract_requires_parameter_plan_and_scalar_auxiliary():
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis()

    class BadSpec(VolumeRedshiftModel):
        def parameter_spec(self):
            return object()

    with pytest.raises(TypeError, match="must return ParameterPlan"):
        make_host_density_target(
            base,
            redshift_model=BadSpec(),
            gw_pe=pe,
            gw_selection=selection,
            pe_state=None,
            selection_state=None,
            n_events=1,
            nsamp=nsamp,
            n_draw=float(nsel),
        )

    class VectorAux(VolumeRedshiftModel):
        def log_auxiliary_likelihood(self, parameters, state):
            return np.array([0.0, 0.0])

    with pytest.raises(ValueError, match="must return a scalar"):
        host_density_log_likelihood(
            CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
            np.asarray(base.parameters.fixed_population),
            np.empty(0),
            pe,
            None,
            selection,
            None,
            1,
            nsamp,
            float(nsel),
            redshift_model=VectorAux(),
            pop_model=base.population.model_name,
            selection_neff_soft_guard=True,
            max_likelihood_variance=MAX_VAR,
        )


def test_redshift_params_length_must_match_the_declared_plan():
    """JAX clamps out-of-bounds indexing, so a short vector silently aliases."""
    pe, selection, nsamp, nsel = _runtime_events()
    base = _base_analysis()

    class IndexingModel(VolumeRedshiftModel):
        def log_auxiliary_likelihood(self, parameters, state):
            self.aux_calls += 1
            self.aux_state = state
            return parameters[0] + parameters[1] + parameters[2]

    def call(params):
        return host_density_log_likelihood(
            CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
            np.asarray(base.parameters.fixed_population),
            params,
            pe,
            None,
            selection,
            None,
            1,
            nsamp,
            float(nsel),
            redshift_model=IndexingModel(_plan(("a", "b", "c"))),
            pop_model=base.population.model_name,
            selection_neff_soft_guard=True,
            max_likelihood_variance=MAX_VAR,
        )

    for bad in (
        np.array([0.5, -0.2]),
        np.array([0.5, -0.2, 0.9, 0.1]),
        np.zeros((3, 1)),
        np.asarray(0.5),
    ):
        with pytest.raises(ValueError, match=r"redshift_params must have shape \(3,\)"):
            call(bad)

    expected = _direct_spectral(base, pe, selection, nsamp, nsel) + 1.2
    np.testing.assert_array_equal(
        np.asarray(call(np.array([0.5, -0.2, 0.9]))), np.asarray(expected)
    )


def _volume_target(base=None, *, n_draw=None, **kwargs):
    pe, selection, nsamp, nsel = _runtime_events()
    return make_host_density_target(
        _base_analysis() if base is None else base,
        redshift_model=VolumeRedshiftModel(_plan(("eta",))),
        gw_pe=pe,
        gw_selection=selection,
        pe_state=None,
        selection_state=None,
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel) if n_draw is None else n_draw,
        **kwargs,
    )


def test_target_fingerprint_records_the_base_analysis_sizes_and_options():
    """The target's run fingerprint covers what core knows at the builder: the
    base analysis's fixed values and models, the sample sizes and the
    likelihood options. It covered only the sampled coordinates, so a resume
    under another fixed Om0 or n_draw (logL 0.1089 -> 2.4185) was accepted."""
    from darksirens.inference.run_fingerprint import inference_target_semantic

    def block(target):
        return inference_target_semantic(target, sampler="dynesty", options={})

    reference = block(_volume_target())
    assert reference["inference_target"]["provenance"]["samples"] == {
        "n_events": 1, "nsamp": 4, "n_draw": 256.0,
    }
    other_om0 = model(
        cosmology=Cosmology(H0=67.74, Om0=0.40),
        population=Population("powerlaw+peak", fixed=True),
    )
    for changed in (
        _volume_target(other_om0),
        _volume_target(n_draw=2560.0),
        _volume_target(max_likelihood_variance=20.0),
        _volume_target(selection_neff_soft_guard=True),
        _volume_target(selection_mc_correction="farr"),
        _volume_target(selection_mc_correction="heinzel_vitale"),
        _volume_target(provenance={"state": "abc"}),
        _volume_target(identity={"package": "companion"}),
    ):
        assert block(changed) != reference
    # Layout only: the same sums.
    assert block(_volume_target(sel_batch_size=64, pe_event_block=1)) == reference
    hook = block(_volume_target(provenance=lambda: {"state": "abc"}))
    assert hook["inference_target"]["provenance"]["companion"] == {"state": "abc"}
    assert hook == block(_volume_target(provenance={"state": "abc"}))
    with pytest.raises(TypeError, match="provenance"):
        _volume_target(provenance=3)


def test_target_likelihood_is_jitted_once():
    """One jitted program per target, reused by every call: evaluated eagerly,
    every call re-traced the likelihood, and with sel_batch_size re-compiled
    its scans (about 2.5 s a call on this toy, against 1 ms)."""
    import jax

    pe, selection, nsamp, nsel = _runtime_events()
    redshift = VolumeRedshiftModel(_plan(("eta",)))
    target = make_host_density_target(
        _base_analysis(),
        redshift_model=redshift,
        gw_pe=pe,
        gw_selection=selection,
        pe_state=None,
        selection_state=None,
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel),
        sel_batch_size=64,
        selection_neff_soft_guard=True,
        max_likelihood_variance=MAX_VAR,
    )
    values = [float(target.log_likelihood(np.array([eta]))) for eta in (0.1, 0.2, 0.3)]
    assert redshift.aux_calls == 1, redshift.aux_calls
    np.testing.assert_allclose(np.diff(values), 0.1, rtol=1e-12)
    expected = _direct_spectral(_base_analysis(), pe, selection, nsamp, nsel)
    np.testing.assert_allclose(values[0], float(expected) + 0.1, rtol=1e-13)
    grad = jax.grad(lambda x: target.log_likelihood(x))(jax.numpy.asarray([0.1]))
    np.testing.assert_allclose(np.asarray(grad), [1.0], rtol=1e-12)
    with pytest.raises(ValueError, match=r"theta must have shape \(1,\)"):
        target.log_likelihood(np.array([0.1, 0.2]))


class PixelOffsetModel(VolumeRedshiftModel):
    """The volume prior plus a per-pixel offset read from the state, times the
    model's own per-pixel table."""

    def __init__(self, own):
        super().__init__(_plan(("eta",)))
        self.own = own

    def log_density(self, z, pixel, cosmology, parameters, state):
        import jax.numpy as jnp

        (offsets,) = state
        return (
            log_comoving_volume_prior(z, cosmology)
            + jnp.asarray(offsets)[pixel] * jnp.asarray(self.own)[pixel]
        )


def test_target_compiles_the_state_arrays_as_operands():
    """The states' arrays are arguments of the target's compiled program, not
    constants: XLA constant-folds constants at compile time, and on lss's
    405,746-galaxy catalog state that compile peaked at 19.6 GiB. The trace
    still sees them concrete, and the model's own arrays stay constants."""
    import jax

    pe, selection, nsamp, nsel = _runtime_events()
    offsets = np.linspace(-0.01, 0.01, 4096)
    own = np.ones(3072)
    target = make_host_density_target(
        _base_analysis(),
        redshift_model=PixelOffsetModel(own),
        gw_pe=pe,
        gw_selection=selection,
        pe_state=(offsets,),
        selection_state=(offsets,),
        n_events=1,
        nsamp=nsamp,
        n_draw=float(nsel),
        max_likelihood_variance=MAX_VAR,
    )
    theta = jax.numpy.asarray([0.1])
    closed = jax.make_jaxpr(target.log_likelihood)(theta)
    (program,) = [e for e in closed.jaxpr.eqns if e.params.get("name") == "program"]
    shapes = [tuple(np.shape(c)) for c in program.params["jaxpr"].consts]
    assert (3072,) in shapes and (4096,) not in shapes, shapes
    assert (4096,) in [tuple(v.aval.shape) for v in program.invars]

    expected = host_density_log_likelihood(
        CosmologyParameters(67.74, 0.3075, -1.0, 0.0),
        np.asarray(_base_analysis().parameters.fixed_population),
        np.array([0.1]),
        pe,
        (offsets,),
        selection,
        (offsets,),
        1,
        nsamp,
        float(nsel),
        redshift_model=PixelOffsetModel(own),
        pop_model=_base_analysis().population.model_name,
        max_likelihood_variance=MAX_VAR,
    )
    np.testing.assert_allclose(
        float(target.log_likelihood(theta)), float(expected), rtol=1e-13
    )
