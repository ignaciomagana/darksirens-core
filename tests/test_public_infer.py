from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from darksirens.inference.public import infer


def _plan(
    labels=("H0", "x"),
    lower=(20.0, 0.0),
    upper=(140.0, 1.0),
    prior_kinds=(("uniform", None, None), ("uniform", None, None)),
    joint_constraints=(("ordered_le", (0, 1)),),
):
    return SimpleNamespace(
        labels=tuple(labels),
        lower=tuple(lower),
        upper=tuple(upper),
        prior_kinds=tuple(prior_kinds),
        joint_constraints=tuple(joint_constraints),
    )


def _install_fake_module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_infer_delegates_exact_parameter_plan_and_sampler_options(monkeypatch):
    analysis = SimpleNamespace(parameters=_plan())
    events = object()
    injections = object()
    bound = object()
    prior_transform = object()
    calls = {}

    def fake_bind(a, *, events, injections, **likelihood_options):
        calls["bind"] = (a, events, injections)
        calls["likelihood_options"] = likelihood_options
        return bound

    def fake_prior(lower, upper, *, prior_kinds=None, joint_constraints=None):
        calls["prior"] = (lower, upper, prior_kinds, joint_constraints)
        return prior_transform

    def fake_run(
        method,
        likelihood,
        transform,
        labels,
        lower,
        upper,
        opts,
        prior_kinds=None,
        joint_constraints=None,
    ):
        calls["run"] = (
            method,
            likelihood,
            transform,
            labels,
            lower,
            upper,
            opts,
            prior_kinds,
            joint_constraints,
        )
        return {"sentinel": 17}

    _install_fake_module(monkeypatch, "darksirens.runtime_binding", bind_analysis=fake_bind)
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.prior",
        make_prior_transform=fake_prior,
    )
    _install_fake_module(monkeypatch, "darksirens.inference.sampling", run_sampler=fake_run)

    result = infer(
        analysis,
        events=events,
        injections=injections,
        sampler="numpyro",
        seed=12,
        nuts_samples=321,
        tinyns_preset="prior",
    )

    # Every ordinary result states the likelihood options it ran under.
    stated = result.pop("likelihood_options")
    assert stated["selection_mc_correction"] == "none"
    assert result == {"sentinel": 17, "log_prior_volume_fraction": 0.0}
    assert calls["bind"] == (analysis, events, injections)
    assert calls["prior"] == (
        analysis.parameters.lower,
        analysis.parameters.upper,
        analysis.parameters.prior_kinds,
        analysis.parameters.joint_constraints,
    )

    method, likelihood, transform, labels, lower, upper, opts, kinds, joint = calls["run"]
    assert method == "numpyro"
    assert likelihood is bound
    assert transform is prior_transform
    assert labels == analysis.parameters.labels
    assert lower == analysis.parameters.lower
    assert upper == analysis.parameters.upper
    assert kinds == analysis.parameters.prior_kinds
    assert joint == analysis.parameters.joint_constraints

    assert opts.sampler == "numpyro"
    assert opts.nlive == 1000
    assert opts.dlogz == 0.1
    assert opts.max_samples is None
    assert opts.seed == 12
    assert opts.show_progress is True
    assert opts.sampler_preflight == "on"
    assert opts.sampler_preflight_max_draws == 4096
    assert opts.prior_transform_dispatch == "auto"
    assert opts.checkpoint_interval_seconds == 0.0
    assert opts.checkpoint_file_resolved is None
    assert opts.resume_from_resolved is None
    assert opts.nuts_samples == 321
    assert opts.tinyns_preset == "prior"

    # Likelihood options are resolved for the binder, never for the sampler.
    assert calls["likelihood_options"] == {
        "selection_neff_soft_guard": True,
        "sel_batch_size": None,
        "pe_event_block": None,
    }
    for name in (
        "selection_neff_guard",
        "selection_neff_soft_guard",
        "max_likelihood_variance",
        "sel_batch_size",
        "pe_event_block",
    ):
        assert not hasattr(opts, name)


def test_zero_free_unknown_sampler_returns_exact_evidence_before_backend_validation(
    monkeypatch,
):
    analysis = SimpleNamespace(
        parameters=_plan(
            labels=(),
            lower=(),
            upper=(),
            prior_kinds=(),
            joint_constraints=(),
        )
    )

    class ExactLikelihood:
        def __call__(self, theta):
            assert tuple(np.asarray(theta).shape) == (0,)
            return -3.25

    _install_fake_module(
        monkeypatch,
        "darksirens.runtime_binding",
        bind_analysis=lambda analysis, *, events, injections, **_: ExactLikelihood(),
    )

    before = {name for name in ("dynesty", "tinyns", "numpyro") if name in sys.modules}
    result = infer(
        analysis,
        events=object(),
        injections=object(),
        sampler="definitely-not-a-backend",
    )
    after = {name for name in ("dynesty", "tinyns", "numpyro") if name in sys.modules}

    assert result["samples"].shape == (1, 0)
    assert result["logZ"] == -3.25
    assert result["logZerr"] == 0.0
    np.testing.assert_array_equal(result["log_likelihood"], np.array([-3.25]))
    assert after == before


def test_sampler_keywords_override_only_their_existing_option_fields(monkeypatch):
    analysis = SimpleNamespace(parameters=_plan())
    captured = {}

    _install_fake_module(
        monkeypatch,
        "darksirens.runtime_binding",
        bind_analysis=lambda analysis, *, events, injections, **_: object(),
    )
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.prior",
        make_prior_transform=lambda *args, **kwargs: object(),
    )

    def fake_run(method, likelihood, transform, labels, lower, upper, opts, **kwargs):
        captured["opts"] = opts
        return {}

    _install_fake_module(monkeypatch, "darksirens.inference.sampling", run_sampler=fake_run)

    infer(
        analysis,
        events=object(),
        injections=object(),
        sampler="tinyns",
        nlive=77,
        dlogz=0.02,
        max_samples=400,
        show_progress=False,
        sampler_preflight="off",
        sampler_preflight_max_draws=32,
        prior_transform_dispatch="python",
        tinyns_walks=9,
        checkpoint_interval_seconds=15.0,
        checkpoint_file_resolved="/tmp/checkpoint.tinyns.npz",
        resume_from_resolved="/tmp/old.tinyns.npz",
    )

    opts = captured["opts"]
    assert opts.sampler == "tinyns"
    assert opts.nlive == 77
    assert opts.dlogz == 0.02
    assert opts.max_samples == 400
    assert opts.show_progress is False
    assert opts.sampler_preflight == "off"
    assert opts.sampler_preflight_max_draws == 32
    assert opts.prior_transform_dispatch == "python"
    assert opts.tinyns_walks == 9
    assert opts.checkpoint_interval_seconds == 15.0
    assert opts.checkpoint_file_resolved == "/tmp/checkpoint.tinyns.npz"
    assert opts.resume_from_resolved == "/tmp/old.tinyns.npz"


def _fake_ordinary(monkeypatch, result):
    """Fake the binder, prior transform and sampler around a real analysis."""
    calls = {}

    def fake_bind(analysis, *, events, injections, **likelihood_options):
        calls["likelihood_options"] = likelihood_options
        return object()

    def fake_run(method, likelihood, transform, labels, lower, upper, opts, **kwargs):
        calls["opts"] = opts
        return dict(result)

    _install_fake_module(
        monkeypatch, "darksirens.runtime_binding", bind_analysis=fake_bind
    )
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.prior",
        make_prior_transform=lambda *args, **kwargs: object(),
    )
    _install_fake_module(
        monkeypatch, "darksirens.inference.sampling", run_sampler=fake_run
    )
    return calls


def _target_plan():
    from darksirens.analysis import ParameterPlan

    return ParameterPlan(
        labels=("x",),
        lower=(0.0,),
        upper=(1.0,),
        prior_kinds=(("uniform", None, None),),
        joint_constraints=(),
    )


def _angular_analysis(angular):
    import darksirens as ds

    return ds.model(
        cosmology=ds.Cosmology(H0=(20.0, 140.0), Om0=0.3075),
        population=ds.Population("powerlaw+peak", fixed=True),
        angular=angular,
    )


def test_isotropic_evidence_carries_a_zero_prior_volume_correction(monkeypatch):
    _fake_ordinary(monkeypatch, {"logZ": -12.5, "logZerr": 0.2})
    result = infer(
        _angular_analysis("isotropic"),
        events=object(),
        injections=object(),
        sampler="dynesty",
    )

    assert result["logZ"] == -12.5
    assert result["log_prior_volume_fraction"] == 0.0
    assert result["logZ_corrected"] == result["logZ"]


def test_multipole_evidence_is_corrected_by_the_declared_prior_volume(monkeypatch):
    from darksirens.population.angular import angular_log_prior_volume_correction

    _fake_ordinary(monkeypatch, {"logZ": -12.5, "logZerr": 0.2})
    result = infer(
        _angular_analysis("multipole"),
        events=object(),
        injections=object(),
        sampler="dynesty",
    )

    expected = angular_log_prior_volume_correction("multipole")
    assert expected < 0.0
    assert result["logZ"] == -12.5
    assert result["log_prior_volume_fraction"] == expected
    assert result["logZ_corrected"] == -12.5 - expected


def test_multipole_lmax_correction_difference_is_the_measured_artifact(monkeypatch):
    fractions = {}
    for name in ("multipole", "multipole_l3"):
        _fake_ordinary(monkeypatch, {"logZ": 0.0})
        fractions[name] = infer(
            _angular_analysis(name),
            events=object(),
            injections=object(),
            sampler="dynesty",
        )["log_prior_volume_fraction"]

    # Raw evidences of the two models differ by this much on identical data.
    assert abs((fractions["multipole"] - fractions["multipole_l3"]) - 2.88) < 0.05


def test_non_finite_evidence_is_reported_without_a_corrected_value(monkeypatch):
    _fake_ordinary(monkeypatch, {"logZ": float("-inf")})
    result = infer(
        _angular_analysis("isotropic"),
        events=object(),
        injections=object(),
        sampler="dynesty",
    )
    assert result["log_prior_volume_fraction"] == 0.0
    assert "logZ_corrected" not in result


def test_inference_target_result_carries_no_prior_volume_keys(monkeypatch):
    import darksirens as ds

    target = ds.InferenceTarget(lambda theta: -1.0, _target_plan())
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.prior",
        make_prior_transform=lambda *args, **kwargs: object(),
    )
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.sampling",
        run_sampler=lambda *args, **kwargs: {"logZ": -4.0},
    )

    assert infer(target, sampler="dynesty") == {"logZ": -4.0}


def _fake_target_sampler(monkeypatch, result):
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.prior",
        make_prior_transform=lambda *args, **kwargs: object(),
    )
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.sampling",
        run_sampler=lambda *args, **kwargs: dict(result),
    )


def test_inference_target_declaring_a_prior_volume_offset_is_corrected(monkeypatch):
    """A target that declares its prior-box offset gets logZ_corrected like an
    ordinary analysis; the raw logZ is untouched."""
    import darksirens as ds

    _fake_target_sampler(monkeypatch, {"logZ": -12.5, "logZerr": 0.1})
    target = ds.InferenceTarget(
        lambda theta: -1.0, _target_plan(), log_prior_volume_fraction=-0.5
    )
    result = infer(target, sampler="dynesty")
    assert result["logZ"] == -12.5
    assert result["log_prior_volume_fraction"] == -0.5
    assert result["logZ_corrected"] == -12.0


@pytest.mark.parametrize("fraction", [0.25, float("nan"), float("-inf")])
def test_inference_target_refuses_an_invalid_prior_volume_offset(fraction):
    import darksirens as ds

    with pytest.raises(ValueError, match="log_prior_volume_fraction"):
        ds.InferenceTarget(
            lambda theta: -1.0, _target_plan(), log_prior_volume_fraction=fraction
        )


def test_core_built_targets_declare_the_angular_prior_volume_offset(monkeypatch):
    """The field-mixture target over a multipole sky: ds.infer used to return
    its raw logZ (-0.50 nat off for multipole, -3.38 for multipole_l3) with no
    corrected value and nothing naming the offset."""
    # The catalog stores and the mixture target need the catalog package,
    # which loads its HDF5 reader on import.
    pytest.importorskip("h5py")
    from _catalog_model_fixtures import (
        COSMOLOGY,
        FIXED_POPULATION,
        MODEL,
        catalog_store,
        gw_stores,
    )

    import darksirens as ds
    from darksirens.likelihood.mixture import make_catalog_mixture_target
    from darksirens.population.angular import angular_log_prior_volume_correction

    events, injections = gw_stores()
    catalogs = [catalog_store(11), catalog_store(23, nside=4, n_max=4)]
    for angular in ("isotropic", "multipole", "multipole_l3"):
        analysis = ds.model(
            cosmology=COSMOLOGY,
            population=ds.Population(MODEL, fixed=FIXED_POPULATION),
            catalog=catalogs,
            catalog_sky_weighting="field",
            count_ratio="row",
            angular=angular,
        )
        target = make_catalog_mixture_target(
            analysis, events=events, injections=injections, max_likelihood_variance=1.0e3
        )
        expected = angular_log_prior_volume_correction(angular)
        assert target.log_prior_volume_fraction == expected
        _fake_target_sampler(monkeypatch, {"logZ": -12.5, "logZerr": 0.1})
        result = infer(target, sampler="dynesty")
        assert result["logZ"] == -12.5
        assert result["log_prior_volume_fraction"] == expected
        assert result["logZ_corrected"] == -12.5 - expected
    assert angular_log_prior_volume_correction("multipole_l3") < -3.0


def test_selection_neff_guard_auto_resolves_against_the_backend(monkeypatch):
    analysis = _angular_analysis("isotropic")

    for sampler, expected in (("numpyro", True), ("tinyns", False), ("dynesty", False)):
        calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
        infer(analysis, events=object(), injections=object(), sampler=sampler)
        assert calls["likelihood_options"]["selection_neff_soft_guard"] is expected


def test_selection_neff_guard_explicit_modes_override_the_backend(monkeypatch):
    analysis = _angular_analysis("isotropic")

    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(
        analysis,
        events=object(),
        injections=object(),
        sampler="tinyns",
        selection_neff_guard="soft",
    )
    assert calls["likelihood_options"]["selection_neff_soft_guard"] is True

    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(
        analysis,
        events=object(),
        injections=object(),
        sampler="numpyro",
        selection_neff_guard="hard",
    )
    assert calls["likelihood_options"]["selection_neff_soft_guard"] is False


def test_invalid_selection_neff_guard_mode_fails_loudly(monkeypatch):
    _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(ValueError, match="selection_neff_guard must be one of"):
        infer(
            _angular_analysis("isotropic"),
            events=object(),
            injections=object(),
            selection_neff_guard="softish",
        )


def test_likelihood_options_reach_the_binder_and_never_the_sampler(monkeypatch):
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(
        _angular_analysis("isotropic"),
        events=object(),
        injections=object(),
        sampler="tinyns",
        selection_neff_guard="soft",
        max_likelihood_variance=0.005,
        sel_batch_size=128,
        pe_event_block=4,
    )

    assert calls["likelihood_options"] == {
        "selection_neff_soft_guard": True,
        "sel_batch_size": 128,
        "pe_event_block": 4,
        "max_likelihood_variance": 0.005,
    }
    for name in (
        "selection_neff_guard",
        "selection_neff_soft_guard",
        "max_likelihood_variance",
        "sel_batch_size",
        "pe_event_block",
    ):
        assert not hasattr(calls["opts"], name)


def test_compute_dtype_reaches_the_binder_only_when_set(monkeypatch):
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(_angular_analysis("isotropic"), events=object(), injections=object(),
          sampler="tinyns", compute_dtype="float32")
    assert calls["likelihood_options"]["compute_dtype"] == "float32"
    assert not hasattr(calls["opts"], "compute_dtype")
    infer(_angular_analysis("isotropic"), events=object(), injections=object(), sampler="tinyns")
    assert "compute_dtype" not in calls["likelihood_options"]


def test_float32_is_refused_with_the_gradient_sampler(monkeypatch):
    _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(ValueError, match="value-only likelihood option"):
        infer(_angular_analysis("isotropic"), events=object(), injections=object(),
              sampler="numpyro", compute_dtype="float32")


def test_likelihood_options_are_refused_for_an_inference_target(monkeypatch):
    import darksirens as ds

    target = ds.InferenceTarget(lambda theta: -1.0, _target_plan())
    _install_fake_module(
        monkeypatch,
        "darksirens.inference.sampling",
        run_sampler=lambda *args, **kwargs: {"logZ": -4.0},
    )
    with pytest.raises(TypeError, match="must be omitted for an InferenceTarget"):
        infer(target, max_likelihood_variance=0.005)
    with pytest.raises(TypeError, match="compute_dtype and selection_mc_correction must be omitted"):
        infer(target, compute_dtype="float32")
    with pytest.raises(TypeError, match="log_mu_table must be omitted for an InferenceTarget"):
        infer(target, log_mu_table="log_mu.h5")


# ---------------------------------------------------------------------------
# Default sampler (dynesty since 2026-10-05)
# ---------------------------------------------------------------------------


def _dynesty_installed(monkeypatch, installed):
    import importlib.util

    import darksirens.inference.public as public

    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "dynesty":
            return object() if installed else None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(public.importlib.util, "find_spec", find_spec)


def test_default_sampler_is_dynesty(monkeypatch):
    from darksirens.inference.public import DEFAULT_SAMPLER

    assert DEFAULT_SAMPLER == "dynesty"
    _dynesty_installed(monkeypatch, True)
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(_angular_analysis("isotropic"), events=object(), injections=object())
    assert calls["opts"].sampler == "dynesty"
    # The default resolves the guard exactly as an explicit nested sampler does.
    assert calls["likelihood_options"]["selection_neff_soft_guard"] is False


def test_default_sampler_without_dynesty_raises_and_never_falls_back(monkeypatch):
    _dynesty_installed(monkeypatch, False)
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(ImportError) as excinfo:
        infer(_angular_analysis("isotropic"), events=object(), injections=object())
    message = str(excinfo.value)
    assert "sampler=" in message
    assert "darksirens[dynesty]" in message
    # Refused before binding or sampling: nothing ran under another backend.
    assert calls == {}

    import darksirens as ds

    target = ds.InferenceTarget(lambda theta: -1.0, _target_plan())
    with pytest.raises(ImportError, match=r"darksirens\[dynesty\]"):
        infer(target)


def test_explicit_sampler_needs_no_dynesty(monkeypatch):
    _dynesty_installed(monkeypatch, False)
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    infer(_angular_analysis("isotropic"), events=object(), injections=object(), sampler="tinyns")
    assert calls["opts"].sampler == "tinyns"


def test_zero_free_target_with_the_default_needs_no_dynesty(monkeypatch):
    import darksirens as ds

    _dynesty_installed(monkeypatch, False)
    plan = ds.ParameterPlan(labels=(), lower=(), upper=(), prior_kinds=(), joint_constraints=())
    result = infer(ds.InferenceTarget(lambda theta: -1.25, plan))
    assert result["logZ"] == -1.25


def test_argument_errors_come_before_the_default_sampler_check(monkeypatch):
    _dynesty_installed(monkeypatch, False)
    with pytest.raises(TypeError, match="require both events and injections"):
        infer(_angular_analysis("isotropic"))
    with pytest.raises(ValueError, match="selection_neff_guard must be one of"):
        infer(_angular_analysis("isotropic"), events=object(), injections=object(),
              selection_neff_guard="softish")


@pytest.mark.parametrize("value", [0, -3, 2.5, "yes", None])
def test_invalid_guard_report_values_are_refused(monkeypatch, value):
    _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(ValueError, match="guard_report must be"):
        infer(_angular_analysis("isotropic"), events=object(), injections=object(),
              sampler="dynesty", guard_report=value)


def test_guard_report_never_enters_the_sampler_namespace(monkeypatch):
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    result = infer(_angular_analysis("isotropic"), events=object(), injections=object(),
                   sampler="dynesty", guard_report=False)
    assert not hasattr(calls["opts"], "guard_report")
    assert "guard_report" not in result


# ---------------------------------------------------------------------------
# Public likelihood binder
# ---------------------------------------------------------------------------


def test_log_likelihood_binds_with_the_infer_likelihood_options(monkeypatch):
    from darksirens.inference.public import log_likelihood

    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    analysis = _angular_analysis("isotropic")
    log_likelihood(analysis, events=object(), injections=object())
    assert calls["likelihood_options"] == {
        "selection_neff_soft_guard": False,
        "sel_batch_size": None,
        "pe_event_block": None,
    }
    log_likelihood(
        analysis,
        events=object(),
        injections=object(),
        selection_neff_guard="soft",
        max_likelihood_variance=0.5,
        sel_batch_size=64,
        pe_event_block=2,
        compute_dtype="float32",
    )
    assert calls["likelihood_options"] == {
        "selection_neff_soft_guard": True,
        "sel_batch_size": 64,
        "pe_event_block": 2,
        "max_likelihood_variance": 0.5,
        "compute_dtype": "float32",
    }
    with pytest.raises(ValueError, match="selection_neff_guard must be one of"):
        log_likelihood(analysis, events=object(), injections=object(),
                       selection_neff_guard="softish")


def test_log_likelihood_refuses_an_inference_target():
    import darksirens as ds
    from darksirens.inference.public import log_likelihood

    target = ds.InferenceTarget(lambda theta: -1.0, _target_plan())
    with pytest.raises(TypeError, match="already is a likelihood"):
        log_likelihood(target, events=object(), injections=object())


def test_a_failing_guard_report_never_stops_the_run(monkeypatch):
    class Bound:
        n_events = 1
        max_likelihood_variance = 1.0
        selection_neff_soft_guard = False

        def diagnostics(self, theta):
            raise RuntimeError("no diagnostics here")

    calls = {}

    def fake_run(method, likelihood, transform, labels, lower, upper, opts, **kwargs):
        calls["ran"] = True
        return {"logZ": 0.0}

    _install_fake_module(
        monkeypatch,
        "darksirens.runtime_binding",
        bind_analysis=lambda analysis, *, events, injections, **_: Bound(),
    )
    _install_fake_module(monkeypatch, "darksirens.inference.sampling", run_sampler=fake_run)
    with pytest.warns(RuntimeWarning, match="guard report skipped"):
        result = infer(_angular_analysis("isotropic"), events=object(), injections=object(),
                       sampler="dynesty")
    assert calls == {"ran": True}
    assert "guard_report" not in result


def test_the_old_soft_guard_name_is_refused_not_swallowed(monkeypatch):
    """``selection_neff_soft_guard`` is ``bind_analysis``'s name for the
    resolved guard; passed to infer it went into the sampler namespace and the
    likelihood kept the default guard, without a word."""
    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(TypeError, match=r"selection_neff_soft_guard.*selection_neff_guard='soft'"):
        infer(_angular_analysis("isotropic"), events=object(), injections=object(),
              sampler="numpyro", selection_neff_soft_guard=True)
    assert calls == {}
    import darksirens as ds

    target = ds.InferenceTarget(lambda theta: -1.0, _target_plan())
    with pytest.raises(TypeError, match="selection_neff_soft_guard"):
        infer(target, sampler="dynesty", selection_neff_soft_guard=False)


def test_unknown_sampler_options_are_refused(monkeypatch):
    """A misspelt option (NumPyro's are nuts_warmup/nuts_samples) ran without
    it: no backend reads it. It is refused, naming the close match, before
    anything runs (tests/test_infer_options.py has the other names)."""
    import warnings

    calls = _fake_ordinary(monkeypatch, {"logZ": 0.0})
    with pytest.raises(TypeError, match=r"'num_samples': did you mean 'nuts_samples'\?"):
        infer(_angular_analysis("isotropic"), events=object(), injections=object(),
              sampler="numpyro", guard_report=False, num_warmup=5, num_samples=5)
    assert calls == {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        infer(
            _angular_analysis("isotropic"), events=object(), injections=object(),
            sampler="tinyns", guard_report=False, nlive=50, nuts_warmup=5, nuts_samples=5,
            tinyns_walks=9, tinyns_preset="prior", dynesty_walks=3,
            resume_force=False, run_dir="/tmp/run", save_path="/tmp/run",
        )


# Names core stamps onto the options itself (mirrors of resolved state), or
# that only the legacy command line's checkpoint resolution reads
# (checkpointing.resolve_checkpoint_plan, which ds.infer does not call):
# never infer keywords (tests/test_infer_options.py).
_NOT_INFER_OPTIONS = {
    "tinyns_resolved_config",
    "run_fingerprint_digest",
    "resume_forced_mismatch",
    "resume",
    "checkpoint_interval",
}


def test_every_option_a_backend_reads_is_a_known_sampler_option():
    """The list infer checks against covers every name read from the
    sampler namespace in the core sources (getattr/hasattr/attribute reads),
    so a new backend option cannot be refused by mistake."""
    import pathlib
    import re

    import darksirens
    from darksirens.inference.public import _known_sampler_options

    root = pathlib.Path(darksirens.__file__).parent
    names = set()
    pattern = re.compile(
        r"(?:getattr|hasattr)\(opts, *\"([A-Za-z_][A-Za-z0-9_]*)\"|\bopts\.([A-Za-z_][A-Za-z0-9_]*)"
    )
    for path in root.rglob("*.py"):
        for match in pattern.finditer(path.read_text()):
            names.add(match.group(1) or match.group(2))
    names.discard("sampler")  # set by the namespace itself
    assert names, "the scan found no option reads"
    names -= _NOT_INFER_OPTIONS
    assert names <= _known_sampler_options(), sorted(names - _known_sampler_options())


def test_the_stated_form_is_read_without_hdf5_or_jax():
    """Every ordinary result states its likelihood options, so reading them must
    work where only the minimal dependencies are installed (no h5py, no JAX)."""
    import subprocess

    code = (
        "import sys; sys.modules['h5py'] = None; "
        "from darksirens.inference.run_fingerprint import stated_likelihood_options; "
        "opts = stated_likelihood_options({}); "
        "assert opts['selection_mc_correction'] == 'none', opts; "
        "raise SystemExit(1 if 'jax' in sys.modules else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    assert proc.returncode == 0


def test_the_selection_forms_keep_their_historical_home():
    pytest.importorskip("h5py")
    pytest.importorskip("jax")
    import darksirens._selection_forms as forms
    import darksirens.selection.gw as gw

    for name in (
        "DEFAULT_MAX_LIKELIHOOD_VARIANCE",
        "DEFAULT_SELECTION_MC_CORRECTION",
        "FARR_SELECTION_MC_CORRECTION",
        "SELECTION_MC_CORRECTIONS",
        "check_selection_mc_correction",
    ):
        assert getattr(gw, name) is getattr(forms, name)
