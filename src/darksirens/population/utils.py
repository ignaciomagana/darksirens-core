from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import ensure_compile_time_eval, jit

# Every scientific module that builds float64 module-level grids enables x64
# locally before those arrays exist (cosmology/_grid.py, cosmology/distances.py,
# catalog/*.py, selection/*.py).  This module was the one exception, and the
# mass/q/chi grids at the bottom of the file are built AT IMPORT and latched
# into lru_caches, so importing darksirens.population before the runtime is
# configured froze them at float32 for the process lifetime while
# jax.config.jax_enable_x64 went on reporting True.
jax.config.update("jax_enable_x64", True)

# ======================================================================
# Configurable normalisation grids
# ======================================================================

M_LO: float = 1.0
M_HI: float = 200.0


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < 2:
        raise ValueError(f"{name} must be >= 2, got {parsed}")
    return parsed


def _env_int_opt(name: str, default: int | None) -> int | None:
    """Optional int env var: unset -> ``default``; ``"0"`` or ``"none"`` -> None."""
    value = os.environ.get(name)
    if value is None:
        return default
    if value.strip().lower() in ("0", "none", "off", ""):
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < 2:
        raise ValueError(f"{name} must be >= 2, got {parsed}")
    return parsed


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not parsed > 0.0:
        raise ValueError(f"{name} must be > 0, got {parsed}")
    return parsed


def _min_pairing_m1_grid(m_lo: float, pairing_m_hi: float, n_q: int) -> int:
    """Smallest pairing m1-grid size whose cells are narrower than one q-interval.

    The opt-in grid's support-edge cell is guarded by a SINGLE q-interval
    trapezoid term (``PairingModel.__call__``).  That guard is only close to the
    true normaliser while the q-support inside the edge cell,
    ``1 - m_min/m1 < 1 - exp(-dlog m1)``, fits in one q-interval, i.e.

        log(pairing_m_hi / m_lo) / (N_grid - 1)  <=  1 / (n_q - 1).

    HISTORICAL: this floor existed only to keep the old fixed-q-grid edge clamp
    (removed 2026-08-28) inside its factor-of-two bound.  The per-sample
    Gauss-Legendre edge rule that replaced it is accurate for ANY relative sizing
    of the two grids, so the floor is now only a mild over-resolution of the m1
    grid; it is kept so that an existing ``--pairing_norm_grid`` request keeps
    resolving the same nodes.

    Nothing enforced that coupling, so a small ``--pairing_norm_grid`` (or a
    FINER ``--norm_nq``, which naively should be more accurate) silently
    reintroduced the blow-up the guard exists to prevent: measured at N_grid = 64
    with the default n_q = 200, ``PowerLawPairing`` densities inside the first
    supported cell were 6.1e8 x (+20 nats) above a 2e6-node reference.  Settings
    therefore RAISE the node count to this floor -- the same auto-sizing policy
    as :func:`size_pairing_grid_to_support`, and cheap (1024 -> 1056 at the
    defaults, O(N_grid * n_q) work per proposal).
    """
    return 1 + int(math.ceil(math.log(pairing_m_hi / m_lo) * (int(n_q) - 1)))


# Node count of EACH Gauss-Legendre panel the pairing normaliser is integrated on
# (see ``PairingModel._panel_norm``).  Since 2026-09-06 the topmost panel of both
# production pairings carries NO nodes at all -- above the taper shoulder their
# kernel is a bare ``q**beta`` and ``PairingModel._plateau_integral`` returns its
# exact integral -- so those two models spend this many nodes per sample, not
# twice it.  Deliberately a module constant and NOT a setting: the rule is
# calibrated as a whole (32 nodes on the taper panel, plus either 32 more or a
# closed form on the plateau) against a converged reference, it is exercised on
# every likelihood call, and a knob here would let a run silently pick a rule
# nobody measured.  ``pairing_edge_nq``
# remains configurable because it only serves the opt-in grid branch's rare
# near-edge samples.
#
# RAISED 16 -> 32 on 2026-09-06 because 16 did not hold the taper panel: see
# :func:`get_pairing_panel_quadrature` for the measured corner and the cost.
PAIRING_PANEL_NQ: int = 32

#: How the pairing normaliser factors its scale out of the q-quadrature (see
#: ``PairingModel._panel_norm``): ``"analytic"`` (default since 2026-10-01)
#: uses the model's closed-form upper bound (``PairingModel._scale_bound``)
#: where it has one, so the node values feed a single reduction; the density
#: equals the historical one to rounding (|dlogL| <= 2.2e-11 on the real
#: 259-event likelihood) at about half the time and a third of the memory.
#: ``"node_max"`` is the historical arithmetic, the maximum of the integrand
#: over every quadrature node; set it to reproduce a run made before the
#: change bit for bit, or to resume its checkpoint.
PAIRING_SCALES = ("node_max", "analytic")

#: Where the pairing normaliser is integrated (see ``PairingModel.__call__``):
#: ``"per_sample"`` runs the q-quadrature for every PE sample and injection
#: (the historical rule, and the default before 2026-10-02); ``"per_point"``
#: integrates the low-mass taper once per likelihood point and evaluates each
#: sample in closed form or from a small per-point table
#: (``PairingModel._per_point_density``).  Only pairings that declare the
#: ``q**beta`` times secondary-mass-taper structure
#: (``PairingModel._kernel_power``, i.e. ``PowerLawPairing`` and
#: ``GWTC5FiducialBPL2PeaksPairing``) take ``"per_point"``; every other
#: pairing keeps the per-sample quadrature.  ``"auto"`` (default since
#: 2026-10-02) is ``"per_point"`` wherever it applies and ``"per_sample"``
#: otherwise: with the opt-in ``pairing_m1_grid`` set (which an explicit
#: ``"per_point"`` refuses) it is the m1 grid, exactly as under
#: ``"per_sample"``.  Set ``"per_sample"`` to reproduce a run made before the
#: change bit for bit, or to resume its checkpoint; a run made before
#: 2026-10-01 also needs ``pairing_scale="node_max"`` (:data:`PAIRING_SCALES`).
PAIRING_NORMS = ("per_sample", "per_point", "auto")

#: How the Golomb 1G models integrate the progenitor IMF against the
#: remnant-mass kernel (``GolombRemnantMass1G._eval_1g_unnorm``): ``"grid"``
#: (default, the frozen reference's rule) is a trapezoid on the fixed mass
#: grid; ``"split"`` (opt-in) puts the nodes relative to the sampled edges
#: ``M_tr`` and ``M_tr + 2 Delta`` and spaces them in ``ln M_I`` finely
#: enough for the narrowest kernel the prior allows (see
#: :data:`GOLOMB_SPLIT_NODES`).
GOLOMB_QUADRATURES = ("grid", "split")

#: Node counts of ``golomb_quadrature="split"``: trapezoid nodes uniform in
#: ``ln M_I`` on ``[m_lo, 20]`` (below the fixed IMF break) and on
#: ``[20, M_tr]``, and Gauss-Legendre nodes in ``M_I`` on
#: ``[M_tr, M_tr + 2 Delta]``, where the remnant map is the quadratic that
#: peaks at the disruption edge.  The ln-spacing is at most 0.008 over the
#: shipped prior (``M_tr <= 50``), about six nodes per kernel width at the
#: ``sigma = 0.05`` prior floor.
GOLOMB_SPLIT_NODES = (384, 128, 64)

#: How exactly a population density is normalised (see
#: ``NormalizationGridSettings``): ``"legacy"`` (default) is correct up to a
#: factor that depends on the hyperparameters only, which cancels in a
#: likelihood with one population; ``"exact"`` (opt-in) makes the density
#: integrate to one, which a likelihood whose catalog branches carry
#: different populations (``per_catalog_population``) needs.
POPULATION_NORMS = ("legacy", "exact")

# Grid of the per-point taper table (``pairing_norm="per_point"``), in
# lambda = log s, s = (m1 - m_edge)/(m_shoulder - m_edge) the primary mass's
# position inside the secondary-mass taper window.  Three segments of
# equal-width cells:
#
# * FLOOR: lambda in [PAIRING_TAPER_FLOOR_LAMBDA, lambda_cap), where
#   ``sfilter_low`` sits on its floor 1/(exp(cap) + 1) and the integrand is a
#   smooth power law (cells of width about PAIRING_TAPER_FLOOR_H).  Below the
#   segment the table is continued with slope one, which is exact to O(s).
# * BAND: PAIRING_TAPER_BAND_N cells of width PAIRING_TAPER_BAND_H just above
#   lambda_cap, where the taper turns on (width in lambda about 1/cap).
# * MAIN: the rest, up to the shoulder s = 1, in PAIRING_TAPER_MAIN_N cells.
#
# lambda_cap (``sfilter_low_floor_fraction``) is a kink of the integrand; it is
# the shared edge of the first two segments, so no cell straddles it.  Each
# cell's integral takes PAIRING_TAPER_CELL_NQ Gauss-Legendre nodes, and log of
# the cumulative integral is interpolated by quintic Hermite with exact first
# and second derivatives at the nodes.  Like PAIRING_PANEL_NQ these are module
# constants, not settings: the rule is calibrated as a whole (see
# PairingModel._per_point_density for the measured accuracy).
PAIRING_TAPER_FLOOR_LAMBDA: float = -40.0
PAIRING_TAPER_FLOOR_H: float = 0.1
PAIRING_TAPER_BAND_N: int = 300
PAIRING_TAPER_BAND_H: float = 1.0e-3
PAIRING_TAPER_MAIN_N: int = 480
PAIRING_TAPER_CELL_NQ: int = 8


@dataclass(frozen=True)
class NormalizationGridSettings:
    """Settings controlling GW-population normalisation quadrature grids.

    The mass, mass-ratio, and spin normalisations are evaluated on cached
    trapezoid grids.  Values can be configured with ``configure_normalization_grids``
    or the environment variables ``DARKSIRENS_GW_N_MASS``,
    ``DARKSIRENS_GW_N_Q``, and ``DARKSIRENS_GW_N_CHI``.

    ``pairing_m1_grid`` is an OPT-IN accuracy knob (default None = exact; env
    ``DARKSIRENS_GW_PAIRING_M1_GRID``, an int to enable, ``0`` or ``none`` to
    explicitly disable): when set to an int N the pairing model's
    per-sample q-normalisation is interpolated from an N-node static m1 grid
    instead of integrated exactly per sample (see ``get_pairing_m1_grid`` and
    ``PairingModel.__call__``).  Samples the interpolant cannot resolve -- those
    near the normaliser's SUPPORT EDGE, where I(m1) ~ eps exp(-dm/eps) has an
    essential singularity -- are not interpolated at all but integrated on their
    OWN support with the Gauss-Legendre rule below.

    ``pairing_edge_nq`` (env ``DARKSIRENS_GW_PAIRING_EDGE_NQ``) is the node count
    PER PANEL of that per-sample edge rule and ``pairing_edge_tol`` (env
    ``DARKSIRENS_GW_PAIRING_EDGE_TOL``) the interpolation-error budget, in nats,
    that decides which samples take it: a grid node is TRUSTED when the second
    difference of log I over 8 -- the linear-interpolation error bound on a
    uniform-in-log-m1 grid -- is within ``pairing_edge_tol`` and no zero-support
    node lies within one cell.  Since 2026-09-05 the edge rule is the SAME
    two-panel Gauss-Legendre split as the exact branch (see
    ``get_pairing_panel_quadrature`` and ``PairingModel._panel_norm``), just at
    ``pairing_edge_nq`` nodes per panel instead of ``PAIRING_PANEL_NQ``.  Measured
    over 50 (m_min, dm_min, beta) prior draws, worst |Delta log density| against a
    composite-Gauss-Legendre reference (256+32 sub-panels, self-converged to
    2e-16) in the 24 grid cells above the support edge: 22.6 nats with the
    pre-2026-08-28 fixed-q-grid clamp, 2.6e-3 with ``pairing_edge_nq = 24`` --
    against 7.6e-3 for the EXACT branch itself at 16 nodes per panel (3.1e-2
    for the 200-node uniform q-trapezoid the panel split replaced, which did not
    resolve the taper boundary layer at all).  Those two figures were recorded
    when ``PAIRING_PANEL_NQ`` was 16; on 2026-09-06 it became 32 and this
    default moved 24 -> 48 with it, keeping the same 1.5x ratio and therefore
    the same by-construction argument below.  ``pairing_edge_nq`` therefore may
    not drop BELOW ``PAIRING_PANEL_NQ`` and ``__post_init__`` rejects a value
    that does: it is what makes "the grid branch is never worse than the exact
    branch it approximates" hold BY CONSTRUCTION for the samples that take this
    rule -- a strictly finer rule on an identical panel split -- rather than by
    calibration; at 8 nodes per panel it degrades to 6.2e-1 nats.  (For the
    TRUSTED samples, which take ``jnp.interp`` of log I and are constrained by no
    node count, that invariant holds by MEASUREMENT only: the smallest margin
    measured over the corner sweep is 1.45x, at m_min = 2, dm_min = 10, beta = 0
    with N_grid = 2048, against 199x at the other end.)  The invariant itself is
    asserted in this tree by
    ``tests/test_pairing_norm_grid.py::test_support_edge_cell_is_bounded_and_one_sided``
    and its dense-sweep sibling; the coupling above is asserted by
    ``test_settings_enforce_the_pairing_grid_q_grid_coupling``.  Raising it costs
    ``2 * pairing_edge_nq``
    ``_eval_unnorm`` evaluations per sample (against ``2 * PAIRING_PANEL_NQ`` for
    the exact branch).  Lowering ``pairing_edge_tol`` routes more samples onto
    that rule, which since the panel split is no longer a trade: measured at
    beta = -2 with a narrow taper over the bulk of the support, the rule alone is
    1.8e-6 nats against 3.2e-4 for the interpolant (whose residual there is not
    interpolation at all but the 16-node panel rule its grid nodes are built on --
    the two agree to every printed digit).  It used to be the other way round
    (0.19 nats for the single-panel rule against 2e-5 for the interpolant); that
    warning belonged to the pre-2026-09-05 rule and no longer applies.

    ``pairing_m_hi`` is the UPPER bound of that opt-in pairing m1 grid.  It is a
    SEPARATE knob from the mass-grid ceiling ``m_hi`` precisely so that sizing
    the pairing grid to a mass model whose primary-mass support extends past
    ``m_hi`` (e.g. ``gwtc5_fiducial_bpl2peaks`` with a fixed high-mass edge at
    300 Msun) never perturbs the mass-normalisation grid of any other model.
    A sample above the ceiling takes the per-sample normaliser instead of the
    interpolant (``PairingModel.__call__``; ``jnp.interp`` would clamp it to
    the end node, which biased the normaliser inside a wider model's support),
    so a ceiling below a model's support costs accuracy nowhere;
    :func:`size_pairing_grid_to_support` /
    :func:`assert_pairing_grid_covers_support` keep the interpolant covering
    the support.

    ``pairing_norm`` (env ``DARKSIRENS_GW_PAIRING_NORM``) is ``"auto"``
    (default since 2026-10-02), ``"per_point"`` or ``"per_sample"``.
    ``"per_point"`` integrates the pairing's secondary-mass taper once per
    likelihood point instead of once per sample
    (``PairingModel._per_point_density``); ``"per_sample"`` is the
    historical per-sample quadrature; ``"auto"`` is ``"per_point"`` wherever
    it applies (a pairing that declares ``_kernel_power``, with no
    ``pairing_m1_grid``) and ``"per_sample"`` otherwise (see
    :data:`PAIRING_NORMS`).  ``"per_point"`` is a different answer to the
    question ``pairing_m1_grid`` answers, and an explicit ``"per_point"``
    refuses the m1 grid; under ``"auto"`` the m1 grid, when set, wins.
    The m1 grid interpolates ``log N`` on a STATIC log-m1 grid spanning
    ``[m_lo, pairing_m_hi]``, so a sampled support edge cuts through its cells
    and every sample still pays a per-sample Gauss-Legendre edge rule (it is a
    select, evaluated for all rows).  ``"per_point"`` uses no static m1 grid:
    above the taper shoulder ``N`` is algebraically the default's own rule
    (one scalar per point plus the closed-form plateau), and inside the taper
    window it reads a table in support-relative coordinates, so no cell ever
    straddles the edge.  It needs no support sizing and no ``pairing_m_hi``.

    ``pairing_scale`` (env ``DARKSIRENS_GW_PAIRING_SCALE``) is ``"analytic"``
    (default since 2026-10-01) or ``"node_max"``, the historical arithmetic
    (see :data:`PAIRING_SCALES`).  A run made before 2026-10-01 is reproduced
    bit for bit, and its checkpoint resumed, with ``pairing_scale="node_max"``
    together with ``pairing_norm="per_sample"`` (and the catalog settings of
    :mod:`darksirens.catalog.settings`).

    ``golomb_quadrature`` (env ``DARKSIRENS_GW_GOLOMB_QUADRATURE``) is
    ``"grid"`` (default) or the opt-in ``"split"`` (see
    :data:`GOLOMB_QUADRATURES`).  Under ``"grid"`` the Golomb 1G density is a
    trapezoid on the fixed mass grid (h = 0.4 Msun), which has two known
    errors: the disruption edge ``M_tr + 2 Delta``, where the integrand drops
    from its maximum to zero, is a sampled location the fixed nodes cross, so
    ``log p_pop`` jumps by up to 2 nats per 30 bump samples whenever it
    crosses a node (every 0.4 Msun of ``M_tr`` or ``2 Delta``) and is flat in
    between; and below ``M_tr`` a kernel narrower than the node spacing
    (``sigma m < h``) is seen at one node only, which inflates ``phi_1G`` at
    low mass by about ``h / (sqrt(2 pi) sigma m)`` (3.4x at 1 Msun for
    ``sigma = 0.05``).  ``"split"`` removes both: no node crosses a sampled
    edge, and the narrowest kernel spans several nodes.  The mass grid the
    density is then evaluated on and interpolated from is unchanged.

    ``population_norm`` (env ``DARKSIRENS_GW_POPULATION_NORM``) is
    ``"legacy"`` (default) or the opt-in ``"exact"`` (see
    :data:`POPULATION_NORMS`).  Under ``"legacy"`` two population families
    integrate to a hyperparameter-dependent constant rather than to one,
    which cancels in a likelihood with a single population but biases the
    relative branch weights when catalog branches carry different
    populations: a grammar mixture's component without a low-mass edge of its
    own (the Gaussian ``peak``) is normalised over the whole mass grid while
    its pairing, which uses the mixture's edge ``m_min``, removes all of its
    mass below ``m_min`` (``powerlaw+peak`` integrates to 0.88 at an in-prior
    corner); and the GWTC-3 and GWTC-5 fiducial masses form each component's
    kept fraction as ``1 - deficit`` (the GWTC-5 MultiPeak mass forms the
    whole mixture's the same way), so a steep power law almost entirely
    inside the taper window loses up to 19% of its kept fraction to the
    window quadrature, and the MultiPeak normaliser can clip to 0.
    ``"exact"`` normalises the edge-less component over ``[m_min, m_hi]`` and
    integrates the kept part directly.
    """

    n_mass: int = _env_int("DARKSIRENS_GW_N_MASS", 500)
    n_q: int = _env_int("DARKSIRENS_GW_N_Q", 200)
    n_chi: int = _env_int("DARKSIRENS_GW_N_CHI", 200)
    pairing_m1_grid: int | None = _env_int_opt("DARKSIRENS_GW_PAIRING_M1_GRID", None)
    pairing_edge_nq: int = _env_int("DARKSIRENS_GW_PAIRING_EDGE_NQ", 48)
    pairing_edge_tol: float = _env_float("DARKSIRENS_GW_PAIRING_EDGE_TOL", 1.0e-4)
    pairing_scale: str = os.environ.get("DARKSIRENS_GW_PAIRING_SCALE", "analytic")
    pairing_norm: str = os.environ.get("DARKSIRENS_GW_PAIRING_NORM", "auto")
    golomb_quadrature: str = os.environ.get("DARKSIRENS_GW_GOLOMB_QUADRATURE", "grid")
    population_norm: str = os.environ.get("DARKSIRENS_GW_POPULATION_NORM", "legacy")
    m_lo: float = M_LO
    m_hi: float = M_HI
    pairing_m_hi: float = M_HI
    q_lo: float = 0.0
    q_hi: float = 1.0
    chi_lo: float = -1.0
    chi_hi: float = 1.0

    def __post_init__(self):
        for name in ("n_mass", "n_q", "n_chi"):
            value = int(getattr(self, name))
            if value < 2:
                raise ValueError(f"{name} must be >= 2, got {value}")
            object.__setattr__(self, name, value)
        # None = exact per-sample q-integration; an int is the m1-grid node count.
        if self.pairing_m1_grid is not None:
            pg = int(self.pairing_m1_grid)
            if pg < 2:
                raise ValueError(f"pairing_m1_grid must be >= 2 or None, got {pg}")
            object.__setattr__(self, "pairing_m1_grid", pg)
        pe = int(self.pairing_edge_nq)
        # The grid branch's near-edge rule is the exact branch's own panel split
        # at MORE nodes per panel; below PAIRING_PANEL_NQ it stops being a finer
        # rule and the "never worse than the branch it approximates" invariant
        # inverts (measured: 6.2e-1 nats at 8 nodes per panel against 7.6e-3 for
        # the exact branch).  Fail closed rather than silently degrade.
        if pe < PAIRING_PANEL_NQ:
            raise ValueError(
                f"pairing_edge_nq must be >= PAIRING_PANEL_NQ "
                f"({PAIRING_PANEL_NQ}), got {pe} "
                f"(env DARKSIRENS_GW_PAIRING_EDGE_NQ)"
            )
        object.__setattr__(self, "pairing_edge_nq", pe)
        if self.pairing_scale not in PAIRING_SCALES:
            raise ValueError(
                f"pairing_scale must be one of {PAIRING_SCALES}, got "
                f"{self.pairing_scale!r} (env DARKSIRENS_GW_PAIRING_SCALE)"
            )
        if self.pairing_norm not in PAIRING_NORMS:
            raise ValueError(
                f"pairing_norm must be one of {PAIRING_NORMS}, got "
                f"{self.pairing_norm!r} (env DARKSIRENS_GW_PAIRING_NORM)"
            )
        if self.golomb_quadrature not in GOLOMB_QUADRATURES:
            raise ValueError(
                f"golomb_quadrature must be one of {GOLOMB_QUADRATURES}, got "
                f"{self.golomb_quadrature!r} (env DARKSIRENS_GW_GOLOMB_QUADRATURE)"
            )
        if self.population_norm not in POPULATION_NORMS:
            raise ValueError(
                f"population_norm must be one of {POPULATION_NORMS}, got "
                f"{self.population_norm!r} (env DARKSIRENS_GW_POPULATION_NORM)"
            )
        # The two options answer the same question differently: the m1 grid
        # interpolates the per-sample normaliser from static nodes, "per_point"
        # replaces the per-sample quadrature it approximates.  Refuse an
        # explicit pair rather than let one silently override the other; the
        # "auto" default yields to the m1 grid, which is always explicit
        # (see per_point_pairing_norm).
        if self.pairing_norm == "per_point" and self.pairing_m1_grid is not None:
            raise ValueError(
                "pairing_norm='per_point' and pairing_m1_grid are mutually "
                "exclusive: set pairing_m1_grid=None (env "
                "DARKSIRENS_GW_PAIRING_M1_GRID=none) to use the per-point "
                "normaliser, or pairing_norm='per_sample' to use the m1 grid"
            )
        pt = float(self.pairing_edge_tol)
        if not pt > 0.0:
            raise ValueError(f"pairing_edge_tol must be > 0, got {pt}")
        object.__setattr__(self, "pairing_edge_tol", pt)
        for lo_name, hi_name in (("m_lo", "m_hi"), ("q_lo", "q_hi"), ("chi_lo", "chi_hi")):
            lo = float(getattr(self, lo_name))
            hi = float(getattr(self, hi_name))
            if not hi > lo:
                raise ValueError(f"{hi_name} must be greater than {lo_name}: {lo} >= {hi}")
            object.__setattr__(self, lo_name, lo)
            object.__setattr__(self, hi_name, hi)
        pairing_m_hi = float(self.pairing_m_hi)
        if not pairing_m_hi > self.m_lo:
            raise ValueError(
                f"pairing_m_hi must be greater than m_lo: {self.m_lo} >= {pairing_m_hi}"
            )
        object.__setattr__(self, "pairing_m_hi", pairing_m_hi)
        if self.pairing_m1_grid is not None:
            object.__setattr__(self, "pairing_m1_grid",
                               max(int(self.pairing_m1_grid),
                                   _min_pairing_m1_grid(self.m_lo, pairing_m_hi,
                                                        self.n_q)))

    def to_dict(self) -> dict[str, int | float | str]:
        out = asdict(self)
        # "node_max" is the arithmetic every run before 2026-10-01 used, whose
        # fingerprints carry no pairing_scale entry: leaving it out for that
        # value keeps them matching, while a run under the "analytic" default
        # records it, so resuming an old checkpoint under the new default is
        # refused as a settings change (set "node_max" to resume it).
        if out["pairing_scale"] == "node_max":
            del out["pairing_scale"]
        # "per_sample" is the rule every run before 2026-10-02 used by
        # default, whose fingerprints carry no pairing_norm entry: leaving it
        # out for that value keeps them matching.  "per_point" and the "auto"
        # default are recorded as set, so resuming an old checkpoint under the
        # new default is refused as a settings change (set "per_sample" to
        # resume it), and a "per_point" checkpoint is not resumed under the
        # per-sample normaliser, or the reverse.
        if out["pairing_norm"] == "per_sample":
            del out["pairing_norm"]
        # The two opt-ins are recorded only when set: every run made without
        # them evaluated the defaults, so their fingerprints keep matching.
        if out["golomb_quadrature"] == "grid":
            del out["golomb_quadrature"]
        if out["population_norm"] == "legacy":
            del out["population_norm"]
        return out

    def per_point_pairing_norm(self) -> bool:
        """Whether a pairing that declares ``_kernel_power`` takes ``"per_point"``.

        True for ``pairing_norm="per_point"``, and for ``"auto"`` unless the
        opt-in ``pairing_m1_grid`` is set (an explicit ``"per_point"`` with
        the m1 grid is refused at construction).
        """

        if self.pairing_norm == "per_point":
            return True
        return self.pairing_norm == "auto" and self.pairing_m1_grid is None


_NORMALIZATION_GRID_SETTINGS = NormalizationGridSettings()


def normalization_grid_settings() -> NormalizationGridSettings:
    """Return the active GW-population normalisation-grid settings."""

    return _NORMALIZATION_GRID_SETTINGS


_SENTINEL = object()


def configure_normalization_grids(
    *,
    n_mass: int | None = None,
    n_q: int | None = None,
    n_chi: int | None = None,
    pairing_m1_grid: int | None | object = _SENTINEL,
    pairing_m_hi: float | None = None,
    pairing_edge_nq: int | None = None,
    pairing_edge_tol: float | None = None,
    pairing_scale: str | None = None,
    pairing_norm: str | None = None,
    golomb_quadrature: str | None = None,
    population_norm: str | None = None,
) -> NormalizationGridSettings:
    """Update cached normalisation-grid sizes and clear derived grids.

    Every argument follows the same convention: omitting it (or the default
    sentinel) leaves the current setting untouched; a value overrides it.
    To ENABLE the pairing m1-grid pass an int for ``pairing_m1_grid``.  To
    explicitly DISABLE it (revert to exact per-sample q-normalisation), pass
    ``pairing_m1_grid=None``.  ``pairing_m_hi`` raises the opt-in pairing
    grid's upper bound (see :func:`size_pairing_grid_to_support`); callers
    should normally use that helper rather than setting the bound directly.
    ``pairing_scale`` is ``"analytic"`` (default) or ``"node_max"``; see
    :data:`PAIRING_SCALES`. ``pairing_norm`` is ``"auto"`` (default),
    ``"per_point"`` or ``"per_sample"``; see :data:`PAIRING_NORMS`.
    ``golomb_quadrature`` is ``"grid"`` (default) or the opt-in ``"split"``;
    see :data:`GOLOMB_QUADRATURES`. ``population_norm`` is ``"legacy"``
    (default) or the opt-in ``"exact"``; see :data:`POPULATION_NORMS`. Like
    every setting here they are read when a likelihood is traced, so configure
    them before binding the analysis.
    """

    global _NORMALIZATION_GRID_SETTINGS, _PAIRING_SIZING, N_MASS, N_Q, N_CHI

    updates = {}
    for key, value in {"n_mass": n_mass, "n_q": n_q, "n_chi": n_chi,
                        "pairing_m_hi": pairing_m_hi,
                        "pairing_edge_nq": pairing_edge_nq,
                        "pairing_edge_tol": pairing_edge_tol,
                        "pairing_scale": pairing_scale,
                        "pairing_norm": pairing_norm,
                        "golomb_quadrature": golomb_quadrature,
                        "population_norm": population_norm}.items():
        if value is not None:
            updates[key] = value
    if pairing_m1_grid is not _SENTINEL:
        updates["pairing_m1_grid"] = pairing_m1_grid
    if updates:
        # A configuration applies to what the caller configured, not to a
        # pairing grid a model's support grew: the next sizing starts again
        # from the result (see size_pairing_grid_to_support).
        base = _pairing_sizing_base(_NORMALIZATION_GRID_SETTINGS)
        _NORMALIZATION_GRID_SETTINGS = replace(base, **updates)
        _PAIRING_SIZING = None
        _clear_grid_caches()

    # Backward-compatible scalar aliases for callers that inspect the values
    # after configuration.  Population code should use get_*_grid() directly.
    N_MASS = _NORMALIZATION_GRID_SETTINGS.n_mass
    N_Q = _NORMALIZATION_GRID_SETTINGS.n_q
    N_CHI = _NORMALIZATION_GRID_SETTINGS.n_chi
    return _NORMALIZATION_GRID_SETTINGS


#: ``(sized, base)`` of the last grid :func:`size_pairing_grid_to_support` grew:
#: ``sized`` is the settings object it installed and ``base`` the configured
#: settings it grew them from.  Matched by identity, so settings installed any
#: other way (``configure_normalization_grids``, a direct assignment) are their
#: own base.
_PAIRING_SIZING: tuple | None = None


def _pairing_sizing_base(s: NormalizationGridSettings) -> NormalizationGridSettings:
    """The configured settings ``s`` was sized from (``s`` itself if it was not)."""
    if _PAIRING_SIZING is not None and _PAIRING_SIZING[0] is s:
        return _PAIRING_SIZING[1]
    return s


def configured_normalization_grid_settings() -> NormalizationGridSettings:
    """The configured settings, before any pairing m1 grid sizing grew them.

    What a likelihood's numerics depend on: the grid a trace uses is sized
    from these for its own model (:func:`pairing_grid_settings_for_support`).
    """
    return _pairing_sizing_base(normalization_grid_settings())


def pairing_grid_settings_for_support(
    m1_support_max: float, base: NormalizationGridSettings | None = None
) -> NormalizationGridSettings:
    """The settings :func:`size_pairing_grid_to_support` installs for a support.

    Pure: computed from the CONFIGURED settings (not from a grid an earlier,
    wider model grew), so the result depends on ``m1_support_max`` and the
    configuration only.  ``base`` sizes from other configured settings (a
    binding's, as it was bound) instead of the current ones.
    """
    if base is None:
        base = configured_normalization_grid_settings()
    else:
        base = _pairing_sizing_base(base)
    if base.pairing_m1_grid is None:
        return base
    support = float(m1_support_max)
    if support <= base.pairing_m_hi:
        return base
    old_span = math.log(base.pairing_m_hi / base.m_lo)
    new_span = math.log(support / base.m_lo)
    new_n = int(math.ceil(base.pairing_m1_grid * new_span / old_span))
    return replace(base, pairing_m1_grid=new_n, pairing_m_hi=support)


def size_pairing_grid_to_support(m1_support_max: float) -> NormalizationGridSettings:
    """Size the opt-in pairing m1 grid so it covers a mass model's m1 support.

    No-op when the pairing grid is disabled (``pairing_m1_grid is None``).  When
    the configured ``pairing_m_hi`` covers ``m1_support_max`` the configured
    grid is used; otherwise the upper bound is raised to ``m1_support_max`` and
    the node COUNT is scaled up in proportion to the added log-range, so log
    spacing is preserved and the per-node density (hence the documented
    interpolation accuracy near the ``m_min`` log-kink) does NOT drop as the
    range grows.  The sizing always starts from the configured grid
    (:func:`pairing_grid_settings_for_support`): a model whose support ends at
    or below the configured ceiling gets the configured ``[m_lo,
    pairing_m_hi]`` grid bit-for-bit even after a wider model grew it earlier
    in the same process (it used to keep the grown 300 Msun grid, so its
    numerics depended on what had been bound before it).
    """
    global _NORMALIZATION_GRID_SETTINGS, _PAIRING_SIZING
    s = normalization_grid_settings()
    target = pairing_grid_settings_for_support(m1_support_max)
    if target == s:
        return s
    base = _pairing_sizing_base(s)
    _NORMALIZATION_GRID_SETTINGS = target
    _PAIRING_SIZING = None if target is base else (target, base)
    _clear_grid_caches()
    return target


def assert_pairing_grid_covers_support(
    m1_support_max: float, *, model_name: str = ""
) -> None:
    """Fail loudly if the opt-in pairing grid does not cover an m1 support.

    The check that the grid was sized for the model: with the grid enabled,
    samples at ``pairing_m_hi < m1 <= m1_support_max`` lie above the
    interpolant.  They take the per-sample normaliser (``PairingModel.__call__``),
    so they are not biased; before 2026-10-20 ``jnp.interp`` clamped them to the
    endpoint normaliser (measured up to ~0.4 in log density for
    ``gwtc5_fiducial_bpl2peaks`` at m1=299 with a 200 Msun ceiling).  Raises
    ``ValueError``.  No-op when the grid is disabled.
    """
    s = normalization_grid_settings()
    if s.pairing_m1_grid is None:
        return
    support = float(m1_support_max)
    # Tiny tolerance: a bound sized exactly to the support is fine.
    if s.pairing_m_hi + 1.0e-6 < support:
        who = f" of population model {model_name!r}" if model_name else ""
        raise ValueError(
            f"pairing-normalisation grid upper bound pairing_m_hi={s.pairing_m_hi} "
            f"does not cover the primary-mass support{who} "
            f"(m1_support_max={support}): samples with "
            f"{s.pairing_m_hi} < m1 <= {support} lie above the interpolation "
            "grid and take the per-sample normaliser instead. Size the grid to "
            "the model "
            "(darksirens.population.ensure_pairing_grid_covers(name), or "
            "size_pairing_grid_to_support(m1_support_max)) or disable it "
            "(DARKSIRENS_GW_PAIRING_M1_GRID=none, or "
            "configure_normalization_grids(pairing_m1_grid=None)) for the exact "
            "per-sample q-normalisation."
        )


# ── Trace-safe cached grids ──────────────────────────────────────────────────
# The grid builders below are ``lru_cache``d and compute with ``jnp`` ops.  If
# the FIRST call after a cache clear (``configure_normalization_grids`` clears
# them) happens INSIDE a jit trace -- as it does for the lazily-normalising
# ``gwtc5_fiducial_bpl2peaks`` model, whose ``_norm`` first touches
# ``get_mass_grid`` inside the selection scan -- a naive ``jnp.linspace`` would
# cache a ``DynamicJaxprTracer`` that then leaks into the next trace
# (``jax.errors.UnexpectedTracerError``).  ``ensure_compile_time_eval`` forces
# each builder to evaluate to a CONCRETE array (bit-identical to the plain
# ``jnp`` result, x64 preserved), so the cached value is a trace-independent
# constant that is safe to reuse across traces.
@lru_cache(maxsize=8)
def _linspace(lo: float, hi: float, n: int):
    with ensure_compile_time_eval():
        return jnp.linspace(lo, hi, int(n))


def _clear_grid_caches() -> None:
    _linspace.cache_clear()
    get_mass_grid.cache_clear()
    get_q_grid.cache_clear()
    get_chi_grid.cache_clear()
    get_m1_q_mesh.cache_clear()
    get_pairing_m1_grid.cache_clear()
    get_pairing_edge_quadrature.cache_clear()


@lru_cache(maxsize=1)
def get_mass_grid():
    s = normalization_grid_settings()
    return _linspace(s.m_lo, s.m_hi, s.n_mass)


@lru_cache(maxsize=1)
def get_q_grid():
    s = normalization_grid_settings()
    return _linspace(s.q_lo, s.q_hi, s.n_q)


@lru_cache(maxsize=1)
def get_chi_grid():
    s = normalization_grid_settings()
    return _linspace(s.chi_lo, s.chi_hi, s.n_chi)


@lru_cache(maxsize=1)
def get_m1_q_mesh():
    # ensure_compile_time_eval so the meshgrid is concrete even when this cache
    # is first filled inside a jit trace (see _linspace note).
    with ensure_compile_time_eval():
        return jnp.meshgrid(get_mass_grid(), get_q_grid(), indexing="ij")


@lru_cache(maxsize=1)
def get_pairing_m1_grid():
    """Static LOG-spaced m1 grid for the opt-in pairing q-normalisation.

    Spans ``[m_lo, pairing_m_hi]``; log spacing clusters nodes at low m1 where
    the pairing normaliser I(m1) turns on fastest.  Callers evaluate I on these
    nodes once per proposal and interpolate per sample inside the span; a
    sample outside it takes the per-sample normaliser (``jnp.interp`` would
    clamp it to the grid end, which is wrong wherever the mass model still has
    support).  :func:`~darksirens.population.ensure_pairing_grid_covers`, which
    :func:`~darksirens.population.registry.pop_model_parser` and
    :func:`~darksirens.runtime_binding.bind_analysis` call, sizes
    ``pairing_m_hi`` to the model (:func:`size_pairing_grid_to_support`) so the
    interpolant covers its support.  Only meaningful when ``pairing_m1_grid``
    is configured (not None).
    """
    s = normalization_grid_settings()
    n = s.pairing_m1_grid
    if n is None:
        raise ValueError(
            "get_pairing_m1_grid requires pairing_m1_grid to be configured; "
            "it is None (exact per-sample q-normalisation)."
        )
    # ensure_compile_time_eval so a cold-cache first eval inside a jit trace
    # yields a concrete constant, not a leaking tracer (see _linspace note).
    with ensure_compile_time_eval():
        return jnp.exp(jnp.linspace(jnp.log(s.m_lo), jnp.log(s.pairing_m_hi), int(n)))


@lru_cache(maxsize=4)
def _gauss_legendre_01(n: int):
    x, w = np.polynomial.legendre.leggauss(int(n))
    # ensure_compile_time_eval for the same reason as _linspace: a cold-cache
    # first evaluation inside a jit trace must yield CONCRETE constants, not
    # tracers that leak into the next trace.
    with ensure_compile_time_eval():
        return jnp.asarray(0.5 * (x + 1.0)), jnp.asarray(0.5 * w)


def get_pairing_panel_quadrature():
    """Gauss-Legendre nodes/weights on (0, 1) for ONE pairing normaliser panel.

    ``PairingModel.__call__`` integrates ``N(m1) = int p(q|m1) dq`` over the
    support ``(q_cut, 1]`` as TWO panels split at the taper shoulder
    ``q_a = m_shoulder/m1``: the integrand is a Planck-taper boundary layer below
    ``q_a`` and the bare (analytic) pairing kernel above it, so a single smooth
    rule has to resolve a corner that neither side actually has.  Splitting there
    gives Gauss-Legendre two analytic pieces and lets a per-sample rule of a few
    dozen nodes beat the 200-node uniform trapezoid this replaced by four orders
    of magnitude on the H0-CORRELATED part of the residual, which is the
    statistic the cosmology actually sees (measured; see
    ``PairingModel._panel_nodes`` and the module note on ``pairing_edge_tol``).

    THOSE NUMBERS ARE FOR A ``q**beta`` KERNEL -- the pairing both production
    models use, and what the panel above the shoulder is analytic in.  A kernel
    with a feature narrower than a panel is not resolved by any fixed-node
    rule and must declare that feature's edges through
    ``PairingModel._panel_edges`` (``GaussianPairing`` does); the node count
    itself stays a constant.

    BEING ANALYTIC THERE, THAT PANEL IS NO LONGER QUADRATURED AT ALL for the two
    production models: ``PairingModel._plateau_integral`` returns
    ``(1 - q_a**(beta+1))/(beta+1)`` exactly, so these nodes are spent only on
    the taper boundary layer.  That is not just cheaper, it closes a hole: at
    steep negative ``beta`` the plateau integrand is a boundary layer at ``q_a``
    itself, which shrinks like 1/m1, so GL-16's residual there GROWS with m1 and
    is coherent across the mass population.  Measured on the 259-event dark-siren
    likelihood at (beta_q, m2_low, delta_m2) = (-1.9, 3.05, 1.15), the
    Gauss-Legendre plateau tilted logL by 0.93 nats peak-to-peak across the H0
    prior [20, 140] (slope -1.04 nats) against 2.0e-4 (slope -2.8e-5) with the
    closed form.

    32 IS A MEASURED FLOOR, NOT A DEFAULT TO TUNE, AND 16 WAS BELOW IT.  What
    sets the node count is the taper panel, whose boundary layer narrows as m1
    approaches ``m_min``: below the shoulder the whole q-support sits inside the
    Planck taper, the plateau panel has zero width, and the residual left there
    is coherent across the mass population -- so it tilts logL with H0 rather
    than averaging out.  Measured end to end on the 259-event dark-siren
    likelihood against a GL-256-per-panel reference, peak-to-peak over H0 in
    [20, 140] with every other label pinned (nats)::

        coordinate (beta_q, m2_low, delta_m2)        GL-16     GL-32
        (-1.95, 3.05, 9.50), worst of 13 corners   6.98e-02  5.16e-06
        (-1.95, 3.05, 8.00), worst of a 25-pt map  1.16e-01  8.50e-06
        registered fiducial                        1.09e-03  3.17e-07

    At 16 the worst corner is 1.4x OVER the campaign's 0.05-nat H0-tilt budget
    and four of those 25 map points exceed it -- low ``m2_low``, wide taper,
    steep negative ``beta_q``, a band inside the shipped prior rather than a
    needle.  At 32 nothing on either map, or on the spectral configuration,
    exceeds 1e-05.  The cost, measured on an H100 NVL as three interleaved
    launches per arm on the final tree, is 16 -> 32 = +1.05 ms per likelihood
    call on the 259-event dark-siren configuration (10.869 -> 11.920 ms,
    1.097x, peak device memory unchanged at 9.923 GiB) and +0.92 ms on the
    259-event spectral one (2.594 -> 3.517 ms, 1.356x, peak 0.644 -> 0.772
    GiB).  Spectral pays the larger FRACTION because that call has no catalog
    term for the pairing work to hide behind.  GL-48 (3.4e-09) and a 4x GL-16
    composite (64 nodes, 8.3e-07) buy accuracy nobody needs for roughly another
    1.6 ms.  A maintainer lowering this constant must re-run that scan: nothing
    in this tree bounds this rule against a converged INDEPENDENT reference over
    the prior box, so the node count is pinned only incidentally, by
    ``tests/data/population_registry_golden.json`` (lowering it to 16 shifts
    log_p_pop on the golden probes by 2.1e-9 nats and to 8 by 4.9e-6, both above
    that file's 1e-12 rtol).

    The node set is static -- it depends on no setting -- so the quadrature is a
    compile-time constant and a proposal never retraces on it.
    """
    return _gauss_legendre_01(PAIRING_PANEL_NQ)


@lru_cache(maxsize=1)
def get_pairing_edge_quadrature():
    """Gauss-Legendre nodes/weights on (0, 1) for ONE panel of the edge rule.

    ``PairingModel.__call__``'s grid branch integrates I(m1) on the SAMPLE'S OWN
    support wherever the m1 interpolant is not trustworthy.  Since 2026-09-05 it
    does so with the SAME two-panel split as the exact branch
    (``PairingModel._panel_norm``), only at ``pairing_edge_nq`` nodes per panel
    instead of ``PAIRING_PANEL_NQ`` (``NormalizationGridSettings.__post_init__``
    rejects a smaller value) -- which is what makes the grid branch provably
    never worse than the branch it approximates ON THE SAMPLES THAT TAKE IT: a
    strictly finer rule on an identical panel split cannot be the coarser of the
    two.  The trusted, interpolated samples are constrained by measurement rather
    than by node count.  Both halves are asserted in this tree by
    ``tests/test_pairing_norm_grid.py::test_support_edge_cell_is_bounded_and_one_sided``
    and ``::test_support_edge_dense_sweep_bounded_and_one_sided``.

    The integrand below the shoulder is the taper boundary layer
    ``S(m_min + t (m1 - m_min))``, of width ``A^-1 = (m1 - m_min)/dm_min`` in
    ``t``; Gauss-Legendre resolves a layer of width ``1/A`` with ~``sqrt(A)``
    nodes where a uniform rule needs ~``A`` of them, which is what makes a
    per-sample quadrature affordable at all (measured, worst |Delta log I| over
    the near-edge region across corner hyperparameters: 1.3e-3 for 16 GL nodes
    against 1.4 for 16 uniform-trapezoid nodes).  The nodes are open, so the
    exact support edge -- where the Planck taper is identically zero and its
    derivatives are singular -- is never evaluated.
    """
    s = normalization_grid_settings()
    return _gauss_legendre_01(s.pairing_edge_nq)


def get_golomb_top_quadrature():
    """Gauss-Legendre nodes/weights on (0, 1) for the top panel of ``golomb_quadrature="split"``.

    ``GOLOMB_SPLIT_NODES[2]`` nodes on ``[M_tr, M_tr + 2 Delta]``, where the
    remnant map is smooth and its kernel never narrower than
    ``sigma M_tr`` (1 Msun at the shipped prior's floors).
    """
    return _gauss_legendre_01(GOLOMB_SPLIT_NODES[2])


def sfilter_low_cap(dtype) -> float:
    """The exponent cap of :func:`sfilter_low` in ``dtype`` (see ``_sfilter_expo_cap``)."""
    return min(130.0, 0.9 * math.log(float(np.finfo(np.dtype(dtype)).max)))


def sfilter_low_floor_fraction(dtype) -> float:
    r"""Window fraction below which :func:`sfilter_low` sits on its floor.

    ``sfilter_low(m_min + u dm, m_min, dm)`` is ``1/(exp(e(u)) + 1)`` with
    ``e(u) = 1/u - 1/(1 - u)`` clipped to the dtype's cap (see
    ``_sfilter_expo_cap``), so for ``0 < u < u_cap`` it is the constant
    ``1/(exp(cap) + 1)``.  ``u_cap`` solves ``e(u) = cap`` and depends on the
    dtype only (130 in float64, about 79.85 in float32), never on the taper
    parameters.
    """
    cap = sfilter_low_cap(dtype)
    return 2.0 / ((cap + 2.0) + math.sqrt(cap * cap + 4.0))


class PairingTaperTable(NamedTuple):
    """Static grid of the per-point taper table; see :func:`get_pairing_taper_table`."""

    lam_floor: jnp.ndarray   # floor-segment nodes, lam_min .. lam_c (float64)
    lam_upper: jnp.ndarray   # band + main nodes, lam0 .. 0 (float64)
    origins: tuple           # first node of each segment (floor, band, main)
    widths: tuple            # cell width of each segment
    counts: tuple            # cell count of each segment
    lam_mid: float           # floor/band boundary used per sample
    lam_split: float         # band/main boundary
    t: jnp.ndarray           # per-cell Gauss-Legendre nodes on (0, 1)
    w: jnp.ndarray           # and weights


@lru_cache(maxsize=4)
def get_pairing_taper_table(dtype_name: str) -> PairingTaperTable:
    """Static grid of the per-point pairing taper table (``pairing_norm="per_point"``).

    Nodes in ``lambda = log s`` (see the ``PAIRING_TAPER_*`` constants).  The
    floor segment ends a relative ``sqrt(eps)`` BELOW the floor point
    :func:`sfilter_low_floor_fraction` of the per-sample dtype and the band
    starts the same distance above it, so every node is strictly on one side of
    the taper's kink and the derivatives the table stores there are the
    one-sided ones of that side.  The grid depends on the dtype only: it is a
    compile-time constant, so a proposal never retraces on it.
    """
    dt = np.dtype(dtype_name)
    lam_cap = math.log(sfilter_low_floor_fraction(dt))
    margin = math.sqrt(float(np.finfo(dt).eps))
    lam_c, lam0 = lam_cap - margin, lam_cap + margin
    lam_min = PAIRING_TAPER_FLOOR_LAMBDA
    n_floor = int(math.ceil((lam_c - lam_min) / PAIRING_TAPER_FLOOR_H))
    h_floor = (lam_c - lam_min) / n_floor
    lam_split = lam0 + PAIRING_TAPER_BAND_N * PAIRING_TAPER_BAND_H
    h_main = -lam_split / PAIRING_TAPER_MAIN_N
    lam_floor = lam_min + h_floor * np.arange(n_floor + 1)
    lam_floor[-1] = lam_c
    lam_upper = np.concatenate([
        lam0 + PAIRING_TAPER_BAND_H * np.arange(PAIRING_TAPER_BAND_N + 1),
        lam_split + h_main * np.arange(1, PAIRING_TAPER_MAIN_N + 1),
    ])
    lam_upper[-1] = 0.0
    t, w = _gauss_legendre_01(PAIRING_TAPER_CELL_NQ)
    with ensure_compile_time_eval():
        return PairingTaperTable(
            lam_floor=jnp.asarray(lam_floor, dtype=jnp.float64),
            lam_upper=jnp.asarray(lam_upper, dtype=jnp.float64),
            origins=(lam_min, lam0, lam_split),
            widths=(h_floor, PAIRING_TAPER_BAND_H, h_main),
            counts=(n_floor, PAIRING_TAPER_BAND_N, PAIRING_TAPER_MAIN_N),
            lam_mid=lam_cap, lam_split=lam_split, t=t, w=w)


# Backward-compatible aliases.  They reflect import-time/default settings;
# configure_normalization_grids updates scalar aliases and code should prefer
# get_mass_grid(), get_q_grid(), and get_chi_grid() for live grids.
N_MASS: int = _NORMALIZATION_GRID_SETTINGS.n_mass
N_Q: int = _NORMALIZATION_GRID_SETTINGS.n_q
N_CHI: int = _NORMALIZATION_GRID_SETTINGS.n_chi
MASS_GRID = get_mass_grid()
Q_GRID = get_q_grid()
CHI_GRID = get_chi_grid()
# Indexing instead of tuple-unpacking keeps this importable when jax is
# replaced by an autodoc mock during documentation builds.
_M1_Q_MESH = get_m1_q_mesh()
M1_MESH = _M1_Q_MESH[0]
Q_MESH = _M1_Q_MESH[1]

# ======================================================================
# Smooth edge filters
# ======================================================================
def _sfilter_expo_cap(x):
    # Bound the taper's dynamic range so that NO downstream product, square,
    # or reciprocal of S (or of q-integrals of S) can overflow in forward or
    # reverse mode, under ANY XLA fusion order. The historical cap of 500
    # left S ~ exp(-500) ~ 7e-218 in the taper toe: well-conditioned RATIOS
    # of such values are fine op-by-op, but compiled backward passes fuse
    # them into transient 0 * inf = NaN (measured: one bright-mock injection
    # at m1src = m_min + 0.01 poisoned the full hyperparameter gradient, and
    # only under jit). exp(-130) is physically indistinguishable from
    # exp(-500) — both vanish against any O(1) density in every logsumexp —
    # while exp(+-130)^2 stays ~180 orders of magnitude inside float64.
    # The dtype-aware minimum keeps float32 safe too (exp caps near 88).
    return jnp.minimum(130.0, 0.9 * jnp.log(jnp.finfo(jnp.result_type(x)).max))


# Floor for the taper's division denominators: a sample or q-grid node can
# land within ~1e-300 of the window edge (measured: 1 in 105,170 bright-mock
# injections), making dm/delta OVERFLOW to inf before the clip — and although
# the clip's select zeroes the cotangent, mul's VJP multiplies by the stored
# inf, so the whole gradient goes NaN. At/above the floor the filter is
# bit-identical; below it the filter is saturated anyway (expo >> cap).
# 1e-140 (not 1e-290): at exactly delta == 0 the floored value must keep
# dm/delta^2 FINITE in the clip's backward pass (0 * inf = NaN at the exact
# window edge, e.g. round fiducial edges meeting round mock masses); both
# regimes clip to the cap, so the forward value is unchanged.
_SFILTER_DELTA_FLOOR = 1e-140


def _floor_signed(x):
    """Push |x| out of the overflow-producing range, preserving sign."""
    mag = jnp.maximum(jnp.abs(x), _SFILTER_DELTA_FLOOR)
    return jnp.where(x < 0, -mag, mag)


@jit
def sfilter_low(m, m_min, dm):
    delta = m - m_min
    safe_d = jnp.where(delta > 0, jnp.maximum(delta, _SFILTER_DELTA_FLOOR), 1.0)
    safe_dm = jnp.where(dm > 0, dm, 1.0)
    cap = _sfilter_expo_cap(safe_d)
    expo = jnp.clip(
        safe_dm / safe_d + safe_dm / _floor_signed(safe_d - safe_dm),
        -cap, cap
    )
    S = 1.0 / (jnp.exp(expo) + 1.0)
    S = jnp.where(m <= m_min, 0.0, S)
    # The shoulder is also decided from the rounded delta the exponent uses:
    # fl(m - m_min) can equal dm while m < fl(m_min + dm) (m_min = 2.05,
    # dm = 8.05, m = 10.1), and the second term's denominator is then 0, so
    # the exponent clipped to +cap and S was 3.5e-57 at that one float
    # instead of its limit 1. Every other input gives the same value as before.
    S = jnp.where((m >= m_min + dm) | (delta >= dm), 1.0, S)
    return S

@jit
def sfilter_high(m, m_max, dm):
    delta = m_max - m
    safe_d = jnp.where(delta > 0, jnp.maximum(delta, _SFILTER_DELTA_FLOOR), 1.0)
    safe_dm = jnp.where(dm > 0, dm, 1.0)
    cap = _sfilter_expo_cap(safe_d)
    expo = jnp.clip(
        safe_dm / safe_d + safe_dm / _floor_signed(safe_d - safe_dm),
        -cap, cap
    )
    S = 1.0 / (jnp.exp(expo) + 1.0)
    S = jnp.where(m >= m_max, 0.0, S)
    # Mirror of sfilter_low's shoulder: also decided from the rounded delta.
    S = jnp.where((m <= m_max - dm) | (delta >= dm), 1.0, S)
    return S
