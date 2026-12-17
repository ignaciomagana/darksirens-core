"""Where the likelihood guards fire over the prior, from a few prior draws.

The selection guard (:func:`darksirens.selection.gw.selection_log_correction`)
makes the likelihood ``-inf`` (or, with the soft guard, steeply penalised)
wherever the Monte-Carlo estimate of the log-likelihood is too noisy to
trust. A sampler then never visits that part of the prior, and nothing in its
output says so. Before sampling, :func:`guard_report` evaluates the bound
likelihood's diagnostics at a few prior draws, names the guard that fired at
each, and records the range of the sampled parameters where it fired.

The report reads the likelihood's own diagnostics record and repeats the
guard's arithmetic in NumPy; it never changes the likelihood, the sampler's
RNG streams or NumPy's global RNG state.

It also checks that the injection campaign covers the detectable volume
(:func:`selection_coverage`). The selection integral ``mu`` is estimated
from the detected injections, which is unbiased only if the campaign's draw
distribution covers the detectable population at every cosmology the
sampler visits: at fixed ``dL`` a larger ``H0`` is a larger redshift and a
heavier detector-frame mass, so the detectable population reaches further
out as ``H0`` grows. A campaign that stops inside that region under-counts
``mu`` by an amount that grows with ``H0``, biasing the posterior high, and
``N_eff`` and the selection guard cannot see it (the missing injections take
their weight with them). The report measures, at its prior draws and at the
corners of the cosmology prior, the share of ``mu`` carried by the injections
in the outermost ``COVERAGE_SHELL`` of the detected injections' distance
range: a complete campaign's detections thin out there, a truncated one's
pile up against its edge. ``N_obs`` times that share is about the
log-likelihood bias, and the report warns when it exceeds
``COVERAGE_WARN_NATS``.

``ds.infer`` runs it for an ordinary analysis and, since
:data:`TARGET_GUARD_REPORT_ATTRIBUTES` exists, for an
:class:`~darksirens.InferenceTarget` that exposes what it reads from a
binding (see :func:`darksirens.inference.public.infer`). The coverage check
reads a core binding's injections, which a target does not expose, so a
target's report has no ``selection_coverage``.

A binding with a ``log_mu_table`` reads no injections and has no coverage check:
a table inherits the coverage of the injections it was built from. Its report
records the table's error budget, which says nothing about coverage.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np

# Prior draws evaluated by default (the size of the nested-sampler preflight).
GUARD_REPORT_DRAWS = 32
# One warning when more than this fraction of the draws is guarded.
GUARD_WARN_FRACTION = 0.05

#: Capability marker: ``ds.infer`` runs :func:`guard_report` for an
#: :class:`~darksirens.InferenceTarget` that exposes these attributes, the ones
#: the report reads from a binding (a ``diagnostics(theta)`` method returning
#: the likelihood's diagnostics record, ``n_events``,
#: ``max_likelihood_variance`` and ``selection_neff_soft_guard``), and records
#: it in ``result["guard_report"]``. A companion that runs its own report when
#: it builds a target can skip that report when this name exists. A target may
#: also state ``selection_mc_correction``, which the report records; it is not
#: part of the marker, so a target that omits it keeps its report, which then
#: records the form as ``"unstated"`` (:data:`UNSTATED_SELECTION_MC_CORRECTION`).
TARGET_GUARD_REPORT_ATTRIBUTES = (
    "diagnostics",
    "n_events",
    "max_likelihood_variance",
    "selection_neff_soft_guard",
)

# The guards a report names, in the order it lists them.
GUARD_NAMES = ("selection_neff", "pe_mc_variance")
_GUARD_MEANING = {
    "selection_neff": (
        "the injection effective sample size N_eff is too small even with no "
        "PE variance (N_eff <= max(5 N_obs, N_obs^2 / max_likelihood_variance)); "
        "more detected injections move it"
    ),
    "pe_mc_variance": (
        "the summed per-event PE Monte-Carlo variance uses up the "
        "max_likelihood_variance budget the selection term needs; more PE "
        "samples per event move it"
    ),
}
_OTHER = "non_finite_other"

# The outer share of the detected injections' distance range [0, max dL]
# whose selection weight the coverage check measures.
COVERAGE_SHELL = 0.1
# One warning when N_obs times the largest weight share of that shell (about
# the log-likelihood bias of a campaign that stops there) exceeds this.
COVERAGE_WARN_NATS = 0.1
# One warning when N_obs times a log mu table's sigma_log_mu exceeds this.
LOG_MU_TABLE_WARN_NATS = 0.1
_COSMOLOGY_LABELS = ("H0", "Om0", "w0", "wa")

#: The form a report records for a bound object or target that states no
#: ``selection_mc_correction``. Such an object's likelihood need not run
#: ``"farr"`` (core's default has been ``"none"`` since 2026-10-31), so its
#: report must not read as a ``"farr"`` one, which records no form.
UNSTATED_SELECTION_MC_CORRECTION = "unstated"
_ABSENT = object()


def _stated_attribute(source, name):
    """``source.<name>``, or ``None`` when ``source`` has no such attribute.

    An attribute the class or instance defines (a property included) is read
    as it is, and an error reading it propagates, ``AttributeError``
    included. One served by ``__getattr__`` (a delegating target) is read
    too; an ``AttributeError`` from there means it is absent.
    """
    import inspect

    if inspect.getattr_static(source, name, _ABSENT) is not _ABSENT:
        return getattr(source, name)
    try:
        return getattr(source, name)
    except AttributeError:
        return None


def stated_selection_mc_correction(source):
    """The selection Monte-Carlo form ``source`` states, or ``"unstated"``.

    The one rule for both the guard report and a target's
    ``result["likelihood_options"]`` (:func:`target_likelihood_options`), so
    the two never name different forms. ``source`` is a binding, a target or
    anything the report reads. Two places may state the form: an attribute
    ``selection_mc_correction`` and the entry of that name in a
    ``likelihood_options`` mapping (:class:`~darksirens.InferenceTarget`),
    each read with :func:`_stated_attribute`; ``None`` states nothing. One
    stated form is the answer; two that agree are; two that differ raise
    ``ValueError``, as does an error reading either (``ds.infer`` then skips
    the advisory report with a warning instead of writing a form nobody
    stated, and the result records the form as unreadable). A source that
    states neither gives :data:`UNSTATED_SELECTION_MC_CORRECTION`.
    """
    from collections.abc import Mapping

    name = "selection_mc_correction"
    attribute = _stated_attribute(source, name)
    options = _stated_attribute(source, "likelihood_options")
    listed = options.get(name) if isinstance(options, Mapping) else None
    attribute = None if attribute is None else str(attribute)
    listed = None if listed is None else str(listed)
    if attribute is not None and listed is not None and attribute != listed:
        raise ValueError(
            f"this target states two forms of the selection term: "
            f"selection_mc_correction={attribute!r} and "
            f"likelihood_options['selection_mc_correction']={listed!r}"
        )
    form = attribute if attribute is not None else listed
    return UNSTATED_SELECTION_MC_CORRECTION if form is None else form


def target_likelihood_options(target):
    """What a target's ``ds.infer`` result records as ``likelihood_options``.

    The target's ``likelihood_options`` mapping, when it has one, with its
    ``selection_mc_correction`` set to :func:`stated_selection_mc_correction`
    (``"unstated"`` when the target states no form); otherwise
    ``{"selection_mc_correction": <form>}`` when the target states a form;
    otherwise ``None`` (no key: a target that states nothing has the result it
    always had). A form that cannot be read, or two that differ, is recorded
    as ``"unreadable (<error type>)"``: the run is not stopped for a record.
    The form recorded is the one the guard report records (``"farr"`` is a
    report's absent key), or the report is skipped.
    """
    from collections.abc import Mapping

    name = "selection_mc_correction"
    try:
        options = _stated_attribute(target, "likelihood_options")
    except Exception:
        options = None
    try:
        form = stated_selection_mc_correction(target)
    except Exception as exc:
        form = f"unreadable ({type(exc).__name__})"
    if isinstance(options, Mapping):
        out = dict(options)
        out[name] = form
        return out
    if form == UNSTATED_SELECTION_MC_CORRECTION:
        return None
    return {name: form}


def classify_guard(diagnostics, n_events, max_likelihood_variance):
    """Name the guard that fired at one diagnostics record, or ``None``.

    ``diagnostics`` is the record a bound likelihood returns with
    ``return_diagnostics=True``. The guard fires when ``n_eff`` is not above
    ``max(5 N_obs, N_obs^2 / (max_likelihood_variance - sum_i sigma_i^2))``
    (a NaN fires it, as in the likelihood). It is ``"selection_neff"`` when
    ``n_eff`` fails the bound with no PE variance at all, and
    ``"pe_mc_variance"`` when it would pass that bound, i.e. when the
    per-event PE variances used up the budget (always so when they exhaust it,
    i.e. come within ``1e-12`` of ``max_likelihood_variance`` or exceed it,
    whatever ``n_eff`` is).
    """
    from darksirens.selection.gw import _MIN_VARIANCE_BUDGET

    n = float(n_events)
    pe_variance = float(np.sum(np.asarray(diagnostics.event_mc_variance, dtype=float)))
    n_eff = float(np.asarray(diagnostics.n_eff, dtype=float))
    cap = float(max_likelihood_variance)
    budget = max(cap - pe_variance, _MIN_VARIANCE_BUDGET)
    exhausted = budget <= _MIN_VARIANCE_BUDGET
    if not math.isnan(budget) and not exhausted and n_eff > max(5.0 * n, n * n / budget):
        return None
    if n_eff > max(5.0 * n, n * n / max(cap, _MIN_VARIANCE_BUDGET)):
        return "pe_mc_variance"
    return "selection_neff"


def _ranges(points, labels):
    points = np.asarray(points, dtype=float).reshape(-1, len(labels))
    return {
        label: [float(points[:, i].min()), float(points[:, i].max())]
        for i, label in enumerate(labels)
    }


def _summary(points, n_draws, labels):
    return {
        "count": len(points),
        "fraction": len(points) / n_draws,
        "ranges": _ranges(points, labels),
    }


def selection_coverage(bound, thetas, *, shell: float = COVERAGE_SHELL, log_mu=None):
    """Share of the selection integral carried by the outermost detected injections.

    ``bound`` is a :class:`~darksirens.runtime_binding.BoundAnalysis` and
    ``thetas`` its coordinates. The shell is the injections with
    ``dL > (1 - shell) * max dL`` of the valid detected injections. At each
    ``theta`` the share is ``1 - mu_inner / mu``, with ``mu_inner`` the
    selection integral without the shell (the same compiled diagnostics
    program, the shell's injections marked invalid). Returns ``(dL_edge,
    dL_max, shares)``, ``shares`` an array with NaN where ``mu`` is not
    finite, or ``None`` when the store has no valid injection. ``log_mu``
    optionally holds each ``theta``'s ``log mu`` already evaluated (``None``
    where not), which then is not evaluated again.

    A share well above zero says the campaign's detections pile up against
    its distance edge: it probably stops inside the detectable volume, and
    ``N_obs`` times the share is about the bias of the log-likelihood there.

    A binding with a ``log_mu_table`` raises ``ValueError``: it reads no
    injections.
    """
    import jax.numpy as jnp

    if getattr(bound, "log_mu_table", None) is not None:
        raise ValueError(
            "a binding with a log_mu_table reads no injections: there is no "
            "injection coverage to check"
        )
    selection = bound.gw_selection
    dL = np.asarray(selection.dL, dtype=float)
    valid = np.asarray(selection.valid, dtype=bool)
    live = valid & (np.asarray(selection.prior_wt, dtype=float) > 0.0) & np.isfinite(dL)
    if not live.any():
        return None
    dL_max = float(dL[live].max())
    dL_edge = (1.0 - float(shell)) * dL_max
    inner = selection._replace(valid=jnp.asarray(valid & ~(dL > dL_edge)))
    shares = []
    known = [None] * len(thetas) if log_mu is None else list(log_mu)
    for theta, full in zip(thetas, known):
        theta = jnp.asarray(theta)
        if full is None:
            full = float(np.asarray(bound.diagnostics(theta).log_mu, dtype=float))
        part = float(np.asarray(bound._diagnostics_at(theta, inner).log_mu, dtype=float))
        if not np.isfinite(full):
            shares.append(np.nan)
        else:
            # -expm1(part - full) = 1 - mu_inner / mu (1 when no weight is inside).
            share = float(-np.expm1(part - full)) if np.isfinite(part) else 1.0
            shares.append(min(max(share, 0.0), 1.0))
    return dL_edge, dL_max, np.asarray(shares, dtype=float)


def _cosmology_corners(prior_transform, labels):
    """The prior's edges in each sampled cosmological parameter, the rest at the median."""
    import jax.numpy as jnp

    corners = []
    for i, label in enumerate(labels):
        if label not in _COSMOLOGY_LABELS:
            continue
        for edge in (0.0, 1.0):
            u = np.full(len(labels), 0.5)
            u[i] = edge
            corners.append(np.asarray(prior_transform(jnp.asarray(u)), dtype=float))
    return corners


def _coverage_report(bound, prior_transform, labels, points, log_mus):
    if not hasattr(bound, "_diagnostics_at"):
        return None  # not a core binding: its injections are not visible here
    corners = _cosmology_corners(prior_transform, labels)
    probed = list(points) + corners
    found = selection_coverage(
        bound, probed, log_mu=list(log_mus) + [None] * len(corners)
    )
    if found is None:
        return None
    dL_edge, dL_max, shares = found
    finite = np.isfinite(shares)
    if not finite.any():
        return None
    k = int(np.argmax(np.where(finite, shares, -np.inf)))
    share = float(shares[k])
    return {
        "shell": COVERAGE_SHELL,
        "dL_edge": dL_edge,
        "dL_max": dL_max,
        "points": int(finite.sum()),
        "max_edge_share": share,
        "max_edge_nats": float(bound.n_events) * share,
        "at": {label: float(probed[k][i]) for i, label in enumerate(labels)},
    }


def _describe(name, entry):
    ranges = ", ".join(f"{label} in [{lo:.4g}, {hi:.4g}]" for label, (lo, hi) in entry["ranges"].items())
    return f"{name} on {entry['count']} draws ({ranges})"


def guard_report(
    bound,
    prior_transform,
    labels,
    *,
    n_draws: int = GUARD_REPORT_DRAWS,
    seed: int = 0,
    warn_fraction: float = GUARD_WARN_FRACTION,
    for_target: bool = False,
):
    """Evaluate ``bound``'s guards at ``n_draws`` prior draws and report them.

    ``bound`` is a :class:`~darksirens.runtime_binding.BoundAnalysis`;
    ``prior_transform`` maps the unit cube to the prior. The draws come from
    an RNG of their own derived from ``seed``. Returns a JSON-native dict:

    - ``n_draws``, ``guard_mode`` (``"hard"``: ``-inf``; ``"soft"``:
      penalised), ``max_likelihood_variance``, and
      ``selection_mc_correction`` unless ``bound`` states ``"farr"``: the
      form it states, or ``"unstated"`` when it states none
      (:func:`stated_selection_mc_correction`; a target need not name its
      form, and its likelihood need not run ``"farr"``). A report without
      the key is a ``"farr"`` binding's or target's, or one written before
      the form existed (core ran only ``"farr"`` then), or one that core
      wrote from 2026-10-31 (its default became ``"none"``) to 2026-11-07
      (this rule) for a target that stated no form: that report may come
      from a run of ``"none"``, and only the run's own record (its
      provenance, or the target's code) can say;
    - ``guarded`` and ``guarded_fraction``: the draws where a guard fired;
    - ``fired``: for each guard that fired (``"selection_neff"``,
      ``"pe_mc_variance"``, see :func:`classify_guard`), its ``count``,
      ``fraction`` and the ``ranges`` ``{label: [min, max]}`` of the draws
      where it fired;
    - ``non_finite_other``: the same for draws whose likelihood is not
      finite with no guard firing (for example an event with no support),
      present only when there are some;
    - ``probed_ranges``: ``{label: [min, max]}`` over every draw;
    - ``selection_coverage``: the injection-coverage check (module
      docstring, :func:`selection_coverage`) over the draws and the corners
      of the cosmology prior: ``shell``, ``dL_edge`` and ``dL_max`` (Mpc),
      the number of ``points`` with a finite ``mu``, the largest
      ``max_edge_share`` of ``mu`` in the shell, ``max_edge_nats`` (``N_obs``
      times it) and the coordinates ``at`` which it was found.

    Warns once (``UserWarning``) when more than ``warn_fraction`` of the
    draws is guarded, naming the guard and where it fired, and once when
    ``max_edge_nats`` exceeds ``COVERAGE_WARN_NATS``. The guarded-draws
    warning says how to accept a larger Monte-Carlo variance: through
    ``infer(..., max_likelihood_variance=<cap>)`` for an ordinary analysis,
    or, with ``for_target=True`` (``ds.infer`` passes it for an
    :class:`~darksirens.InferenceTarget`, which refuses that argument),
    through the target's builder, which sets the cap when it builds the
    target. ``for_target`` changes only that sentence, never the report.

    When ``bound`` reads ``log mu`` from a log mu table, there is no coverage
    check and no ``selection_coverage``: the table inherits the coverage of the
    injections it was built from. ``log_mu_table`` records the table's
    ``sigma_log_mu`` (its largest Monte-Carlo error and its interpolation
    error, added in quadrature) and ``sigma_nats`` (``N_obs`` times it). The
    guards act on the table's error at each draw. This entry bounds it over the
    whole table and warns once when ``sigma_nats`` exceeds
    ``LOG_MU_TABLE_WARN_NATS``.
    """
    import jax.numpy as jnp

    from darksirens.selection.gw import FARR_SELECTION_MC_CORRECTION

    labels = tuple(str(label) for label in labels)
    n_draws = int(n_draws)
    rng = np.random.default_rng(int(seed) ^ 0x6A4D)
    max_variance = float(bound.max_likelihood_variance)

    t0 = time.perf_counter()
    points = []
    verdicts = []
    log_mus = []
    for _ in range(n_draws):
        theta = np.asarray(prior_transform(jnp.asarray(rng.random(len(labels)))), dtype=float)
        record = bound.diagnostics(jnp.asarray(theta))
        verdict = classify_guard(record, bound.n_events, max_variance)
        if verdict is None and not np.isfinite(float(np.asarray(record.log_likelihood))):
            verdict = _OTHER
        points.append(theta)
        verdicts.append(verdict)
        log_mu = getattr(record, "log_mu", None)
        log_mus.append(None if log_mu is None else float(np.asarray(log_mu, dtype=float)))

    fired = {}
    for name in GUARD_NAMES + (_OTHER,):
        hits = [p for p, v in zip(points, verdicts) if v == name]
        if hits:
            fired[name] = _summary(hits, n_draws, labels)
    other = fired.pop(_OTHER, None)
    guarded = sum(entry["count"] for entry in fired.values())

    report = {
        "n_draws": n_draws,
        "guard_mode": "soft" if bound.selection_neff_soft_guard else "hard",
        "max_likelihood_variance": max_variance,
        "guarded": guarded,
        "guarded_fraction": guarded / n_draws,
        "fired": fired,
        "probed_ranges": _ranges(points, labels),
    }
    correction = stated_selection_mc_correction(bound)
    if correction != FARR_SELECTION_MC_CORRECTION:
        report["selection_mc_correction"] = correction
    if other is not None:
        report["non_finite_other"] = other
    table = getattr(bound, "log_mu_table", None)
    if table is None:
        coverage = _coverage_report(bound, prior_transform, labels, points, log_mus)
    else:
        coverage = None
        sigma = float(table.sigma_log_mu)
        report["log_mu_table"] = {
            "sigma_log_mu": sigma,
            "sigma_nats": float(bound.n_events) * sigma,
        }
    if coverage is not None:
        report["selection_coverage"] = coverage
    elapsed = time.perf_counter() - t0

    counts = ", ".join(f"{name} {entry['count']}" for name, entry in fired.items())
    print(
        f"[*] guard report: {guarded}/{n_draws} prior draws guarded"
        + (f" ({counts})" if counts else "")
        + f" [{elapsed:.2f} s]",
        flush=True,
    )
    if guarded > warn_fraction * n_draws:
        effect = (
            "penalised (soft guard)" if report["guard_mode"] == "soft" else "-inf"
        )
        details = "; ".join(
            f"{_describe(name, entry)}: {_GUARD_MEANING[name]}" for name, entry in fired.items()
        )
        if for_target:
            # ds.infer refuses max_likelihood_variance for an InferenceTarget.
            cap_advice = (
                "An InferenceTarget's max_likelihood_variance is set when the "
                "target is built (infer refuses it for a target): pass "
                "max_likelihood_variance=<cap> to the target's builder to accept "
                "a larger Monte-Carlo variance; "
            )
        else:
            cap_advice = (
                "infer(..., max_likelihood_variance=<cap>) accepts a larger "
                "Monte-Carlo variance; "
            )
        warnings.warn(
            f"The likelihood guard fired on {guarded}/{n_draws} prior draws "
            f"({100.0 * guarded / n_draws:.0f}%): {details}. The likelihood is "
            f"{effect} there, so the sampler leaves that part of the prior out "
            "of the posterior. result['guard_report'] records it. "
            + cap_advice
            + "infer(..., guard_report=False) skips this check.",
            UserWarning,
            stacklevel=4,
        )
    if coverage is not None and coverage["max_edge_nats"] > COVERAGE_WARN_NATS:
        at = ", ".join(f"{label}={value:.4g}" for label, value in coverage["at"].items())
        warnings.warn(
            f"The injections in the outermost {100.0 * COVERAGE_SHELL:.0f}% of the "
            f"detected injections' distance range (dL > {coverage['dL_edge']:.4g} Mpc, "
            f"up to {coverage['dL_max']:.4g} Mpc) carry {coverage['max_edge_share']:.3g} "
            f"of the selection integral at {at}: N_obs times that is "
            f"{coverage['max_edge_nats']:.3g} nats. The campaign's detections pile up "
            "against its distance edge, so it probably stops inside the detectable "
            "volume of part of the prior, where it under-counts the selection "
            "integral by about that much or more (more at larger H0); N_eff and the "
            "selection guard cannot see it. Extend the injection campaign in "
            "distance and redshift beyond the detection horizon at the largest H0 "
            "of the prior. result['guard_report']['selection_coverage'] records it.",
            UserWarning,
            stacklevel=4,
        )
    if table is not None and report["log_mu_table"]["sigma_nats"] > LOG_MU_TABLE_WARN_NATS:
        entry = report["log_mu_table"]
        warnings.warn(
            f"The log mu table's error reaches {entry['sigma_log_mu']:.3g} "
            "(Monte-Carlo and interpolation errors combined): N_obs times that is "
            f"{entry['sigma_nats']:.3g} nats on the log-likelihood. The guards "
            "remove only the part of the prior where it exceeds their bound. "
            "Rebuild the table with more injections per node or a finer grid. "
            "result['guard_report']['log_mu_table'] records it.",
            UserWarning,
            stacklevel=4,
        )
    return report


__all__ = [
    "COVERAGE_SHELL",
    "COVERAGE_WARN_NATS",
    "GUARD_NAMES",
    "GUARD_REPORT_DRAWS",
    "GUARD_WARN_FRACTION",
    "LOG_MU_TABLE_WARN_NATS",
    "TARGET_GUARD_REPORT_ATTRIBUTES",
    "UNSTATED_SELECTION_MC_CORRECTION",
    "classify_guard",
    "guard_report",
    "selection_coverage",
    "stated_selection_mc_correction",
    "target_likelihood_options",
]
