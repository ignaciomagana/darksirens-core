"""Explicit redshift/host-density extension seam for companion analyses.

This module adds no redshift science.  It adapts an external model object onto
the already accepted ordinary hierarchical reducer and returns the same Phase-8B
InferenceTarget used by every sampler backend.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from darksirens.analysis import Analysis, ParameterPlan, SpectralRedshift
from darksirens.cosmology.distances import threads_distance_table
from darksirens.gw.runtime import require_unit_directions
from darksirens.gw.types import GWEvent
from darksirens.inference.run_fingerprint import (
    canonical_semantic,
    likelihood_options_semantic,
    parameter_plan_semantic,
    stated_likelihood_options,
)
from darksirens.inference.target import InferenceTarget, combine_parameter_plans
from darksirens.selection.gw import (
    DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    DEFAULT_SELECTION_MC_CORRECTION,
    check_selection_mc_correction,
)

from .hierarchical import _ordinary_hierarchical_likelihood, _require_ndraw_covers_injections


class RedshiftModel(Protocol):
    """Structural contract implemented by an external host-density model."""

    def parameter_spec(self) -> ParameterPlan:
        """Return only the extension's sampled parameter block."""
        ...

    def log_density(self, z, pixel, cosmology, parameters, state):
        """Evaluate the array-capable log redshift/host density."""
        ...

    def log_auxiliary_likelihood(self, parameters, state):
        """Return one scalar auxiliary likelihood contribution."""
        ...


class HostDensityLikelihoodDiagnostics(NamedTuple):
    """Ordinary hierarchical diagnostics plus the one auxiliary term."""

    log_likelihood: Any
    event_log_evidence: Any
    event_mc_variance: Any
    log_mu: Any
    n_eff: Any
    selection_log_correction: Any
    log_auxiliary_likelihood: Any


def _parameter_spec(redshift_model) -> ParameterPlan:
    method = getattr(redshift_model, "parameter_spec", None)
    if not callable(method):
        raise TypeError("redshift_model must define parameter_spec()")
    if not callable(getattr(redshift_model, "log_density", None)):
        raise TypeError("redshift_model must define log_density()")
    if not callable(getattr(redshift_model, "log_auxiliary_likelihood", None)):
        raise TypeError("redshift_model must define log_auxiliary_likelihood()")
    plan = method()
    if not isinstance(plan, ParameterPlan):
        raise TypeError("redshift_model.parameter_spec() must return ParameterPlan")
    # Reuse the accepted sampler-contract validation without constructing a
    # scientifically meaningful target.
    combine_parameter_plans(plan)
    return plan


def _jit_with_state_operands(fn, *, states):
    """``jax.jit(fn)`` with the arrays of ``states`` as operands, not constants.

    ``fn`` is traced as ``jax.jit`` traces it (``jax.make_jaxpr`` is that
    trace), once per argument structure, shapes and trace context, with its
    closure concrete, so every check a redshift model or core makes on the
    host at trace time runs as before. The arrays the trace captured that
    are leaves of ``states`` (numeric, of one or more dimensions) are then
    arguments of the compiled program; every other constant stays one, so
    the program is the jit's own with those inputs moved. As HLO constants
    XLA constant-folds them at compile time: on lss's 405,746-galaxy catalog
    state that compile peaked at 19.6 GiB.

    The returned ``call`` takes the arguments of ``fn`` and, optionally,
    ``_state_operands``: the state arrays to pass, in the order of
    ``call.state_operands()`` (the states' arrays on the device, made once).
    By default those are passed. Inside an enclosing ``jax.jit`` (or
    ``vmap``, ``grad``, a sampler's loop) only arrays the enclosing program
    receives as arguments stay operands: values ``call`` itself holds become
    constants of that program again. A caller that traces the likelihood
    therefore passes the states in (``_state_operands``, which
    :func:`make_host_density_target`'s ``as_pytree_callable`` does), so that
    they are arguments of its program too.
    """

    from jax._src.config import trace_context  # jax is pinned (pyproject)

    def numeric_array(leaf):
        kind = getattr(getattr(leaf, "dtype", None), "kind", None)
        return np.ndim(leaf) > 0 and isinstance(kind, str) and kind in ("b", "i", "u", "f", "c")

    state_leaves = tuple(
        leaf for leaf in jax.tree_util.tree_leaves(states) if numeric_array(leaf)
    )
    index_of = {}
    for i, leaf in enumerate(state_leaves):
        index_of.setdefault(id(leaf), i)
    programs = {}
    device = []

    def state_operands():
        if not device:
            with jax.ensure_compile_time_eval():  # concrete under an enclosing trace too
                device.append(tuple(jnp.asarray(leaf) for leaf in state_leaves))
        return device[0]

    def call(*args, _state_operands=None, **kwargs):
        leaves, tree = jax.tree_util.tree_flatten((args, kwargs))
        key = (tree, tuple(map(jax.api_util.shaped_abstractify, leaves)), trace_context())
        entry = programs.get(key)
        if entry is None:
            closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*args, **kwargs)
            out_tree = jax.tree_util.tree_structure(out_shape)
            consts = closed.consts
            if any(isinstance(c, jax.core.Tracer) for c in consts):
                # Values of an enclosing trace: evaluated in it, never cached.
                return jax.tree_util.tree_unflatten(
                    out_tree, jax.core.eval_jaxpr(closed.jaxpr, consts, *leaves)
                )
            slots = []
            for c in consts:
                i = index_of.get(id(c))
                slots.append(i if i is not None and state_leaves[i] is c else None)
            slots = tuple(slots)
            kept = tuple(c if i is None else None for c, i in zip(consts, slots))
            hoisted = tuple(i for i in slots if i is not None)

            def program(operands, leaves, jaxpr=closed.jaxpr):
                values = iter(operands)
                filled = [c if i is None else next(values) for c, i in zip(kept, slots)]
                return jax.core.eval_jaxpr(jaxpr, filled, *leaves)

            entry = programs[key] = (jax.jit(program), hoisted, out_tree)
        run, hoisted, out_tree = entry
        given = state_operands() if _state_operands is None else tuple(_state_operands)
        if len(given) != len(state_leaves):
            raise ValueError(
                f"_state_operands has {len(given)} arrays, the states have "
                f"{len(state_leaves)}"
            )
        operands = tuple(given[i] for i in hoisted)
        return jax.tree_util.tree_unflatten(out_tree, run(operands, leaves))

    call.state_operands = state_operands
    return call


def host_density_log_likelihood(
    cosmology,
    pop_params,
    redshift_params,
    gw_pe: GWEvent,
    pe_state,
    gw_selection: GWEvent,
    selection_state,
    n_events: int,
    nsamp: int,
    n_draw: float,
    *,
    redshift_model: RedshiftModel,
    pop_model: str,
    auxiliary_state=None,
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
):
    """Evaluate an external redshift model with the frozen ordinary reducer.

    ``pe_state``, ``selection_state`` and ``auxiliary_state`` are opaque to
    core. The first two are passed only to the corresponding redshift-density
    evaluation. The auxiliary likelihood is evaluated exactly once after the
    ordinary PE/selection reduction.

    With an anisotropic ``angular_model`` the events must carry a unit sky
    direction on every valid sample. This function may be traced, so it
    cannot check that; its caller owns the check
    (:func:`darksirens.gw.runtime.require_unit_directions`, which
    :func:`make_host_density_target` runs on its concrete events).
    """

    plan = _parameter_spec(redshift_model)
    redshift_params = jnp.asarray(redshift_params)
    # JAX clamps out-of-bounds integer indexing, so a short vector would alias
    # the model's trailing parameters onto the last supplied value instead of
    # raising.  Mirror the theta check make_host_density_target performs.
    n_redshift = len(plan.labels)
    if redshift_params.ndim != 1 or int(redshift_params.shape[0]) != n_redshift:
        raise ValueError(
            f"redshift_params must have shape ({n_redshift},) to match the "
            f"{n_redshift} labels redshift_model.parameter_spec() declares, got "
            f"{tuple(redshift_params.shape)}"
        )

    def prior_pe(z, pixel, _state):
        return redshift_model.log_density(
            z, pixel, cosmology, redshift_params, pe_state
        )

    def prior_selection(z, pixel, _state):
        return redshift_model.log_density(
            z, pixel, cosmology, redshift_params, selection_state
        )

    ordinary = _ordinary_hierarchical_likelihood(
        cosmology,
        pop_params,
        gw_pe,
        pe_state,
        gw_selection,
        selection_state,
        n_events,
        nsamp,
        n_draw,
        pop_model=pop_model,
        log_prior_pe=prior_pe,
        log_prior_sel=prior_selection,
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
    )

    auxiliary = jnp.asarray(
        redshift_model.log_auxiliary_likelihood(redshift_params, auxiliary_state)
    )
    if auxiliary.ndim != 0:
        raise ValueError("log_auxiliary_likelihood must return a scalar")

    base_total = ordinary.log_likelihood if return_diagnostics else ordinary
    raw = base_total + auxiliary
    total = jnp.where(jnp.isfinite(raw), raw, -jnp.inf)

    if not return_diagnostics:
        return total

    return HostDensityLikelihoodDiagnostics(
        log_likelihood=total,
        event_log_evidence=ordinary.event_log_evidence,
        event_mc_variance=ordinary.event_mc_variance,
        log_mu=ordinary.log_mu,
        n_eff=ordinary.n_eff,
        selection_log_correction=ordinary.selection_log_correction,
        log_auxiliary_likelihood=auxiliary,
    )


def make_host_density_target(
    base_analysis: Analysis,
    *,
    redshift_model: RedshiftModel,
    gw_pe: GWEvent,
    gw_selection: GWEvent,
    pe_state,
    selection_state,
    auxiliary_state=None,
    n_events: int,
    nsamp: int,
    n_draw: float,
    sel_batch_size: int | None = None,
    pe_event_block: int | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    identity=None,
    provenance=None,
) -> InferenceTarget:
    """Build a sampler target from a catalog-free core analysis plus an extension.

    The supplied GWEvent objects must already carry pixel ids in the external
    model's state frame, and, for an anisotropic angular model of
    ``base_analysis``, a unit sky direction on every valid sample: events
    without directions (``make_gw_event``'s zeros placeholder, which an
    isotropic binding of a selection store without ``ra`` and ``dec``
    carries) are refused here, since the model would weight every injection
    as if it lay at ``n = (0, 0, 0)``. Core decodes only its accepted
    cosmology/population/angular block and treats all extension state as
    opaque. The target declares the base analysis's
    ``log_prior_volume_fraction`` (its angular model's and a partially fixed
    population pair's), so its ``ds.infer`` result carries
    ``logZ_corrected`` as an ordinary one does, and its
    ``likelihood_options`` (the form of the selection term included), which
    ``ds.infer`` records in ``result["likelihood_options"]``.

    The target's likelihood is one ``jax.jit``, built here and reused by every
    call, over the coordinate, the GW samples and the distance table. The
    opaque states are closed over, and concrete when it is traced; their
    arrays are operands of that program, not constants
    (:func:`_jit_with_state_operands`), when the likelihood is called
    directly or under an eager ``jax.vmap`` or ``jax.grad``. Inside an
    enclosing jit (a user's ``jax.jit(target.log_likelihood)``, a sampler's
    compiled loop) the arrays that program closes over become its constants
    again, and XLA folds them at compile time (on lss's 350k-galaxy mock,
    about 18 GiB of host memory). ``target.log_likelihood.as_pytree_callable()``
    is the same likelihood with the states, GW samples and distance table as
    pytree leaves: passed as an argument of the enclosing program
    (``jax.jit(lambda f, x: f(x))(f, x)``), they stay arguments. Core's
    TinyNS and NumPyro adapters use it. Dynesty's batched pool
    (``dynesty_batch``) evaluates this likelihood point by point, as it always
    did: each point is this program with the states as operands, so it never
    compiled them as constants, and a ``jit(vmap)`` over a batch would hold
    the batch's per-galaxy intermediates at once.
    ``redshift_model``'s methods are traced, as they already were under
    ``sel_batch_size`` or ``pe_event_block``. Evaluated eagerly, every call
    re-traced the likelihood, and with either option re-compiled its scans.

    The run fingerprint of the target (``ds.infer`` with a checkpoint)
    records the base analysis's own plan semantic (fixed values included),
    its population and angular models, ``n_events``, ``nsamp`` and
    ``n_draw``, the non-default likelihood options and, under
    ``"companion"``, ``provenance`` (a mapping, or a zero-argument callable
    returning one): the redshift model and the opaque states are the
    companion's to describe there. ``identity`` is the target's, as given.
    """

    if not isinstance(base_analysis, Analysis):
        raise TypeError("base_analysis must be the Analysis returned by ds.model")
    if not isinstance(base_analysis.redshift, SpectralRedshift):
        raise ValueError("base_analysis must be catalog-free SpectralRedshift")
    if not isinstance(gw_pe, GWEvent) or not isinstance(gw_selection, GWEvent):
        raise TypeError("gw_pe and gw_selection must be darksirens.gw.GWEvent objects")
    selection_mc_correction = check_selection_mc_correction(selection_mc_correction)
    # The target's jit traces the injections, where the reducer cannot count
    # them; they are concrete here.
    _require_ndraw_covers_injections(gw_selection, n_draw)
    if base_analysis.angular_model != "isotropic":
        # An anisotropic model reads every sample's direction. Events built
        # without one (make_gw_event's zeros placeholder: a selection store
        # without ra and dec, bound for an isotropic analysis) would weight
        # every injection as if it lay at n = (0, 0, 0), silently.
        for name, event in (("gw_pe", gw_pe), ("gw_selection", gw_selection)):
            require_unit_directions(
                event,
                what=f"make_host_density_target's {name}",
                angular_model=base_analysis.angular_model,
            )

    extension_plan = _parameter_spec(redshift_model)
    combined_plan = combine_parameter_plans(
        base_analysis.parameters,
        extension_plan,
    )
    n_base = len(base_analysis.parameters.labels)
    pop = base_analysis.population
    if isinstance(provenance, Mapping):
        # Fail at construction, not at the first checkpoint.
        canonical_semantic(provenance, "make_host_density_target(provenance=...)")
    elif provenance is not None and not callable(provenance):
        raise TypeError(
            "provenance must be a mapping or a zero-argument callable returning one"
        )

    from darksirens.runtime_binding import _decode_theta

    @threads_distance_table(
        jit=functools.partial(
            _jit_with_state_operands, states=(pe_state, selection_state, auxiliary_state)
        )
    )
    def evaluate(theta, gw_pe, gw_selection, distance_table=None):
        cosmology, population, _catalog, angular = _decode_theta(
            base_analysis,
            theta[:n_base],
            z_depth=None,
        )
        redshift_params = theta[n_base:]
        return host_density_log_likelihood(
            cosmology,
            population,
            redshift_params,
            gw_pe,
            pe_state,
            gw_selection,
            selection_state,
            n_events,
            nsamp,
            n_draw,
            redshift_model=redshift_model,
            pop_model=pop.model_name,
            auxiliary_state=auxiliary_state,
            shared_beta=pop.shared_beta,
            shared_spin=pop.shared_spin,
            shared_gamma=pop.shared_gamma,
            angular_model=base_analysis.angular_model,
            angular_params=angular,
            sel_batch_size=sel_batch_size,
            pe_event_block=pe_event_block,
            selection_neff_soft_guard=selection_neff_soft_guard,
            max_likelihood_variance=max_likelihood_variance,
            selection_mc_correction=selection_mc_correction,
            return_diagnostics=False,
            **dict(base_analysis.parameters.z_horizons),
        )

    n_theta = len(combined_plan.labels)

    def checked(theta):
        theta = jnp.asarray(theta)
        if theta.ndim != 1 or int(theta.shape[0]) != n_theta:
            raise ValueError(
                f"theta must have shape ({n_theta},), got {tuple(theta.shape)}"
            )
        return theta

    def evaluate_operands(
        state_operands, gw_pe, gw_selection, distance_table, ambient_extras, theta
    ):
        return evaluate.jitted(
            checked(theta),
            gw_pe,
            gw_selection,
            distance_table=distance_table,
            _ambient_extras=ambient_extras,
            _state_operands=state_operands,
        )

    log_likelihood = _HostDensityLogLikelihood(
        lambda theta: evaluate(checked(theta), gw_pe, gw_selection),
        evaluate_operands,
        evaluate.jitted.state_operands,
        gw_pe,
        gw_selection,
    )

    def target_provenance():
        block = {
            "analysis_parameters": parameter_plan_semantic(base_analysis.parameters),
            "population": {
                "model": str(pop.model_name),
                "shared_beta": bool(pop.shared_beta),
                "shared_spin": bool(pop.shared_spin),
                "shared_gamma": bool(pop.shared_gamma),
            },
            "angular_model": str(base_analysis.angular_model),
            "samples": {
                "n_events": int(n_events),
                "nsamp": int(nsamp),
                "n_draw": float(n_draw),
            },
            "likelihood_options": likelihood_options_semantic({
                "selection_neff_soft_guard": selection_neff_soft_guard,
                "max_likelihood_variance": max_likelihood_variance,
                "selection_mc_correction": selection_mc_correction,
            }),
        }
        if provenance is not None:
            block["companion"] = provenance() if callable(provenance) else provenance
        return block

    from darksirens.inference.public import _log_prior_volume_fraction

    # ds.infer records the prior-box offset (the angular model's and a
    # partially fixed joint prior pair's) beside the raw logZ.
    return InferenceTarget(
        log_likelihood=log_likelihood,
        parameters=combined_plan,
        identity=identity,
        provenance=target_provenance,
        log_prior_volume_fraction=_log_prior_volume_fraction(base_analysis),
        # Recorded in the ds.infer result: the form of the selection term
        # this likelihood runs, stated whatever it is.
        likelihood_options=stated_likelihood_options({
            "selection_neff_soft_guard": selection_neff_soft_guard,
            "max_likelihood_variance": max_likelihood_variance,
            "selection_mc_correction": selection_mc_correction,
        }),
    )


class _HostDensityLogLikelihood:
    """A host-density target's log-likelihood: ``theta -> log L``.

    Calling it is the target's one jitted program, its opaque states'
    arrays passed as operands (:func:`_jit_with_state_operands`).
    :meth:`as_pytree_callable` is the same likelihood as a
    :class:`jax.tree_util.Partial` whose leaves are those arrays, the GW
    samples, the distance table and the ambient jit channels, so a caller
    that traces it inside its own program and receives it as an argument
    (core's TinyNS and NumPyro adapters, or
    ``jax.jit(lambda f, x: f(x))(target.log_likelihood.as_pytree_callable(),
    x)``) compiles them as arguments, not constants.
    """

    #: Core's NumPyro adapter passes :meth:`as_pytree_callable` to the model
    #: as its argument (``jit_model_args=True``); it closes over every other
    #: likelihood, as before
    #: (:data:`darksirens.inference.numpyro_adapter.NUMPYRO_MODEL_ARGUMENT_ATTRIBUTE`).
    numpyro_model_argument = True
    #: Dynesty's batched pool evaluates this likelihood point by point (its
    #: ``"rows"`` form), not as ``jit(vmap)`` of :meth:`as_pytree_callable`
    #: (:data:`darksirens.inference.dynesty_batched.POINT_BY_POINT_ATTRIBUTE`).
    dynesty_batch_point_by_point = True

    def __init__(self, call, evaluate_operands, state_operands, gw_pe, gw_selection):
        self._call = call
        self._evaluate_operands = evaluate_operands
        self._state_operands = state_operands
        self._gw_pe = gw_pe
        self._gw_selection = gw_selection

    def __call__(self, theta):
        return self._call(theta)

    def as_pytree_callable(self):
        """This likelihood as a pytree callable whose data are leaves, not constants.

        Calling the returned :class:`jax.tree_util.Partial` with ``theta``
        returns exactly ``self(theta)``. The distance table and the ambient
        channels are snapshots taken here: build it again after changing them.
        """
        from darksirens.cosmology.distances import (
            _AMBIENT_JIT_CHANNELS,
            resolve_distance_table,
        )

        return jax.tree_util.Partial(
            self._evaluate_operands,
            self._state_operands(),
            self._gw_pe,
            self._gw_selection,
            resolve_distance_table(None),
            tuple(resolve() for resolve, _ in _AMBIENT_JIT_CHANNELS),
        )


__all__ = [
    "HostDensityLikelihoodDiagnostics",
    "RedshiftModel",
    "host_density_log_likelihood",
    "make_host_density_target",
]
