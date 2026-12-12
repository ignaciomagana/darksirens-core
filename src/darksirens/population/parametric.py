"""Parametric building blocks for compact-binary population models.

This module defines the simple analytic distributions used by the population
registry.  Each class implements one of the abstract component interfaces from
:mod:`darksirens.population.base` and deliberately returns an *unnormalised*
density from ``_eval_unnorm``.  The base classes perform numerical
normalisation on fixed JAX grids so that the same component can be evaluated for
posterior samples and selection injections.

The ``ParamSpec`` fields stored on every dataclass describe the ordering,
labels, and prior bounds of the component parameters.  Registry constructors
combine these specs into a single inference vector; the methods here therefore
expect ``t`` to be ordered exactly as returned by ``param_specs``.

Frame convention
----------------
Every mass argument in this module is a SOURCE-frame mass in solar masses -- the
normalisation grids are source-frame, and the callers pass source-frame masses
(``log_p_pop(m1src, q, z, chieff, ...)``, after ``m1src = m1det / (1 + z)``, in
:func:`darksirens.likelihood.weights.log_target_density_m1det_q_dL` and the
per-sample weights beside it).  The detector-frame conversion and its
``(1 + z)`` mass Jacobian are the likelihood's responsibility, never a
component's.
"""

import math
from dataclasses import dataclass, field

import jax.numpy as jnp
from jax.scipy.special import erf, erfc

from .base import (
    MassComponent,
    PairingModel,
    ParamSpec,
    SpinModel,
    log_madau_dickinson_rate,
    pack_specs,
)
from .components import (
    ALPHA,
    ALPHA_BPL,
    BETA,
    CHI_MU,
    CHI_SIGMA,
    DM_MAX,
    DM_MIN,
    GAUSS_MU,
    GAUSS_SIGMA,
    M_BREAK,
    M_MAX,
    M_MIN,
    ParamBlueprint,
    component,
    mass_token,
)
from .utils import (
    GOLOMB_SPLIT_NODES,
    get_golomb_top_quadrature,
    get_mass_grid,
    get_q_grid,
    normalization_grid_settings,
    sfilter_high,
    sfilter_low,
)


@mass_token("powerlaw", plural="powerlaws", short="PL", params=(
    ParamBlueprint("alpha", r"\alpha", ALPHA, 2.3),
    ParamBlueprint("m_min", r"m_{\min}", M_MIN, 5.0),
    ParamBlueprint("m_max", r"m_{\max}", M_MAX, 80.0),
    ParamBlueprint("dm_min", r"\delta m_{\min}", DM_MIN, 3.0),
    ParamBlueprint("dm_max", r"\delta m_{\max}", DM_MAX, 10.0),
))
@dataclass
class PowerLaw(MassComponent):
    """Smoothed primary-mass power law.

    Parameters are ``alpha``, ``m_min``, ``m_max``, ``dm_min``, and ``dm_max``.
    The unnormalised density is proportional to ``m**(-alpha)`` inside the mass
    range, with logistic low- and high-mass tapering supplied by
    :func:`sfilter_low` and :func:`sfilter_high`.  The component is useful as a
    baseline black-hole primary-mass spectrum or as one element of a mixture.
    """

    alpha_spec: ParamSpec
    m_min_spec: ParamSpec
    m_max_spec: ParamSpec
    dm_min_spec: ParamSpec
    dm_max_spec: ParamSpec

    @property
    def param_specs(self):
        """Return parameter metadata in the order consumed by ``_eval_unnorm``."""
        return [
            self.alpha_spec,
            self.m_min_spec,
            self.m_max_spec,
            self.dm_min_spec,
            self.dm_max_spec,
        ]

    @property
    def m1_support_max(self) -> float:
        """Support ends at the sampled high-mass edge (``sfilter_high`` is 0 for
        ``m >= m_max``), so the largest possible support is the ``m_max`` prior
        upper bound."""
        return float(self.m_max_spec.high)

    @property
    def support(self):
        """No grid mask: this component carries BOTH its own edges.

        ``_eval_unnorm`` multiplies by ``sfilter_low * sfilter_high``, which is
        exactly zero outside the SAMPLED ``[m_min, m_max]``, and ``_norm``
        below is the analytic integral over that same interval -- not over the
        normalisation grid.  Masking to the grid would therefore be a lie in
        both directions: inert when ``m_max`` sits below the ceiling, and a
        silent truncation of real, already-normalised support when it does not
        (``m_max`` may be sampled up to :attr:`m1_support_max`).
        """
        return (None, None)

    def _norm(self, theta):
        """Exact-in-the-edges normalisation (see :func:`_tapered_edge_norm`)."""
        a, mmin, mmax, dmmin, dmmax = (theta[0], theta[1], theta[2],
                                       theta[3], theta[4])
        return _tapered_edge_norm(
            lambda m: self._eval_unnorm(m, theta),
            lambda lo, hi: _powerlaw_segment_norm(lo, hi, 1.0, a),
            mmin, dmmin, mmax, dmmax,
        )

    def _eval_unnorm(self, m, t):
        """Evaluate the tapered unnormalised density at source-frame mass ``m``."""
        a, mmin, mmax, dmmin, dmmax = t[0], t[1], t[2], t[3], t[4]
        S = sfilter_low(m, mmin, dmmin) * sfilter_high(m, mmax, dmmax)
        return S * m ** (-a)


@mass_token("brokenpowerlaw", plural="brokenpowerlaws", short="BPL", params=(
    ParamBlueprint("alpha1", r"\alpha_1", ALPHA_BPL, 2.0),
    ParamBlueprint("alpha2", r"\alpha_2", ALPHA_BPL, 4.0),
    ParamBlueprint("m_break", r"m_{\rm break}", M_BREAK, 30.0),
    ParamBlueprint("m_min", r"m_{\min}", M_MIN, 5.0),
    ParamBlueprint("m_max", r"m_{\max}", M_MAX, 80.0),
    ParamBlueprint("dm_min", r"\delta m_{\min}", DM_MIN, 3.0),
    ParamBlueprint("dm_max", r"\delta m_{\max}", DM_MAX, 10.0),
))
@dataclass
class BrokenPowerLaw(MassComponent):
    """Two-slope primary-mass power law with a continuous break.

    Below ``m_break`` the spectrum follows ``m**(-alpha1)``.  Above the break it
    follows ``m**(-alpha2)`` multiplied by the continuity factor
    ``m_break**(alpha2 - alpha1)``.  Low- and high-mass smoothing parameters
    apply in the same way as :class:`PowerLaw`.
    """

    alpha1_spec: ParamSpec
    alpha2_spec: ParamSpec
    m_break_spec: ParamSpec
    m_min_spec: ParamSpec
    m_max_spec: ParamSpec
    dm_min_spec: ParamSpec
    dm_max_spec: ParamSpec

    @property
    def param_specs(self):
        """Return parameter metadata in broken-power-law order."""
        return [
            self.alpha1_spec,
            self.alpha2_spec,
            self.m_break_spec,
            self.m_min_spec,
            self.m_max_spec,
            self.dm_min_spec,
            self.dm_max_spec,
        ]

    @property
    def m1_support_max(self) -> float:
        """Support ends at the sampled high-mass edge; the largest possible value
        is the ``m_max`` prior upper bound."""
        return float(self.m_max_spec.high)

    @property
    def support(self):
        """No grid mask -- same ``sfilter_low * sfilter_high`` edges and same
        analytic ``[m_min, m_max]`` normaliser as :class:`PowerLaw`."""
        return (None, None)

    def _norm(self, theta):
        """Exact-in-the-edges normalisation (see :func:`_tapered_edge_norm`)."""
        a1, a2, mb, mmin, mmax, dmmin, dmmax = (theta[0], theta[1], theta[2],
                                                theta[3], theta[4], theta[5],
                                                theta[6])
        # This component's plateau is ``m**-a1`` / ``mb**(a2-a1) m**-a2``, i.e.
        # ``mb**-a1`` times broken_powerlaw_norm's ``(m/mb)**-a`` integrand.
        return _tapered_edge_norm(
            lambda m: self._eval_unnorm(m, theta),
            lambda lo, hi: (mb ** (-a1)
                            * broken_powerlaw_norm(a1, a2, mb, lo, hi)),
            mmin, dmmin, mmax, dmmax,
        )

    def _eval_unnorm(self, m, t):
        """Evaluate the smoothed, continuous broken power law at ``m``."""
        a1, a2, mb, mmin, mmax, dmmin, dmmax = (
            t[0],
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6],
        )
        S = sfilter_low(m, mmin, dmmin) * sfilter_high(m, mmax, dmmax)
        join = mb ** (a2 - a1)
        p = jnp.where(m < mb, m ** (-a1), join * m ** (-a2))
        return S * p


@mass_token("peak", plural="peaks", short="G", params=(
    ParamBlueprint("mu", r"\mu", GAUSS_MU, 35.0),
    ParamBlueprint("sigma", r"\sigma", GAUSS_SIGMA, 5.0),
))
@dataclass
class Gaussian(MassComponent):
    """Unnormalised Gaussian primary-mass peak.

    This component is typically mixed with a power-law continuum to model an
    excess around a characteristic mass.  It has parameters ``mu`` and
    ``sigma`` and does not include explicit truncation; normalisation over the
    global mass grid is handled by :class:`MassComponent`.
    """

    mu_spec: ParamSpec
    sigma_spec: ParamSpec

    @property
    def param_specs(self):
        """Return ``mu`` and ``sigma`` parameter specs."""
        return [self.mu_spec, self.sigma_spec]

    def _norm(self, theta):
        """Exact ``int_{m_lo}^{m_hi} exp(-(m-mu)^2/2sigma^2) dm``.

        Same normalisation domain as the base class's grid trapezoid (the
        component has no truncation of its own), but exact.  The trapezoid is
        spectrally accurate for a peak whose tails vanish inside the grid
        (rounding level at ``sigma = 1`` Msun against h = 0.4); its error
        comes from the truncation at the grid ends, at most 4.0e-4 over the
        ``GAUSS_MU`` x ``GAUSS_SIGMA`` box (``mu = 5``, ``sigma = 2.4``), and it
        entered the mixture as a rescaling of this component's weight relative
        to the exactly normalised power laws.
        """
        grid = get_mass_grid()
        return truncated_gaussian_norm(theta[0], theta[1], grid[0], grid[-1])

    def _norm_above(self, theta, m_lo):
        """Exact normaliser over ``[m_lo, m_hi]`` (``population_norm="exact"``)."""
        grid = get_mass_grid()
        return truncated_gaussian_norm(theta[0], theta[1],
                                       jnp.clip(m_lo, grid[0], grid[-1]), grid[-1])

    def _eval_unnorm(self, m, t):
        """Evaluate the Gaussian peak at primary mass ``m``."""
        mu, sig = t[0], t[1]
        return jnp.exp(-0.5 * ((m - mu) / sig) ** 2)


# ── Analytic truncated-component normalisers ─────────────────────────────────
# Components whose truncation edge is a SAMPLED parameter cannot be normalised by
# a trapezoid over a fixed mass grid: the hard ``m >= m_low`` mask makes the
# quadrature a step function of ``m_low`` (it jumps whenever the edge crosses a
# node) and kills the ``d/dm_low`` channel entirely (a boolean mask has zero
# derivative), while a grid with h = 0.6 Msun cannot resolve a peak with
# sigma <~ h/2 at all.  The closed forms below are exact for every parameter
# value and differentiable in the truncation edge.

_SQRT2 = math.sqrt(2.0)
_SQRT_PI_2 = math.sqrt(0.5 * math.pi)
_NORM_SIGMA_FLOOR = 1.0e-12


def _pos(n):
    """Divide-safe normaliser: a zero/negative norm leaves the density untouched
    (its numerator is zero there too), matching ``MassComponent.__call__``."""
    return jnp.where(n > 0.0, n, 1.0)


def truncated_gaussian_norm(mu, sigma, lo, hi):
    r"""Exact :math:`\int_{lo}^{hi} \exp[-(m-\mu)^2/(2\sigma^2)]\,dm`.

    Equals :math:`\sigma\sqrt{2\pi}\,[\Phi((hi-\mu)/\sigma) - \Phi((lo-\mu)/\sigma)]`.
    The difference of CDFs is formed through ``erfc`` on whichever side keeps it
    well conditioned (both arguments positive, both negative, or straddling), so
    it stays accurate for a peak far outside ``[lo, hi]`` instead of cancelling
    two values of 1.  Every branch is finite for any finite input -- ``erfc``
    saturates at 0/2 -- so no ``where``-guard is needed and the gradients (which
    carry a ``exp(-x^2)`` factor) underflow to 0 rather than blowing up.

    A zero ``sigma`` is inside the GWTC-5 priors; it is floored to 1e-12 exactly
    as the density is, so the pair (density, normaliser) stays consistent and the
    component degenerates to a vanishing spike rather than 0/0.
    """
    s = jnp.maximum(sigma, _NORM_SIGMA_FLOOR)
    a = (lo - mu) / (s * _SQRT2)
    b = (hi - mu) / (s * _SQRT2)
    diff = jnp.where(
        a >= 0.0,
        erfc(a) - erfc(b),
        jnp.where(b <= 0.0, erfc(-b) - erfc(-a), erf(b) - erf(a)),
    )
    return s * _SQRT_PI_2 * jnp.maximum(diff, 0.0)


def _powerlaw_segment_norm(lo, hi, m_break, alpha):
    r"""Exact :math:`\int_{lo}^{hi} (m/m_{\rm break})^{-\alpha}\,dm` (0 if hi <= lo).

    Written as :math:`m_b e^{uL_{lo}} \,\mathrm{expm1}(u d)/u` with
    :math:`u = 1-\alpha`, :math:`L = \log(m/m_b)`, :math:`d = L_{hi} - L_{lo}`,
    so the :math:`\alpha \to 1` limit is the removable one
    (:math:`\to m_b \log(hi/lo)`); a short series replaces the ratio for
    :math:`|ud| < 10^{-6}` to keep it finite AND differentiable in ``alpha``
    there.
    """
    lo_s = jnp.maximum(lo, _NORM_SIGMA_FLOOR)
    hi_s = jnp.maximum(hi, lo_s)
    u = 1.0 - alpha
    d = jnp.log(hi_s / lo_s)
    ud = u * d
    small = jnp.abs(ud) < 1.0e-6
    ud_s = jnp.where(small, 1.0, ud)
    ratio = jnp.where(small,
                      d * (1.0 + 0.5 * ud + ud * ud / 6.0),
                      d * jnp.expm1(ud_s) / ud_s)
    seg = m_break * jnp.exp(u * jnp.log(lo_s / m_break)) * ratio
    return jnp.where(hi > lo, seg, 0.0)


#: Lower clamp on the plateau panel's left edge ``q_lo = m_shoulder / m1``.  It
#: exists only so ``log(q_lo)`` and ``q_lo**beta`` stay finite for a degenerate
#: ``m_shoulder = 0``; no physical configuration reaches it (it needs a primary
#: mass 1e12 times the secondary-mass shoulder), and where the true integral
#: diverges -- ``beta <= -1`` with an open support edge -- there is no finite
#: answer to be had from any rule.
_PLATEAU_Q_FLOOR = 1.0e-12
#: Cap on ``log(sup)``.  ``sup`` is only the scale the quadrature is factored by,
#: so a cap costs accuracy but never validity; it keeps a nonsense ``beta``
#: (|beta| > 25 at the floor above -- the prior is [-2, 7]) from producing an inf
#: scale, whose VJP would be ``inf * 0``.
_PLATEAU_SUP_LOG_CAP = 700.0


def _powerlaw_taper_scale_bound(pairing, m1, q_cut, m_min, dm_min, theta):
    r"""``max(q_cut**beta, 1) * p_unnorm(1 | m1)``: a bound on ``q**beta S(q m1)``.

    For ``q`` in ``(q_cut, 1]``, ``q**beta <= max(q_cut**beta, 1)`` because a
    power law is monotone, and ``S(q m1) <= S(m1)`` because the low-mass taper
    never decreases (checked on 400 random tapers x 200,001 masses). So the
    product bounds the integrand. ``p_unnorm(1 | m1)`` is ``S(m1)``, or 0 below
    the cut, so the bound falls with the integrand in the taper toe and keeps
    its underflow protection. Above the shoulder it reduces to the plateau
    supremum ``max(q_cut**beta, 1)``.
    """
    beta = theta[0]
    taper = pairing._eval_unnorm(m1, jnp.ones_like(m1), m_min, dm_min, theta)
    safe_q = jnp.where(q_cut > 0.0, q_cut, 1.0)
    q_sup = jnp.exp(jnp.maximum(beta * jnp.log(safe_q), 0.0))
    return q_sup * taper


def _powerlaw_plateau_integral(q_lo, beta):
    r"""Exact :math:`\int_{q_{lo}}^{1} q^\beta\,dq` and :math:`\sup q^\beta` on it.

    This is :meth:`PairingModel._plateau_integral` for every pairing whose kernel
    above the taper shoulder is a bare ``q**beta`` -- both production models.
    Written as :math:`-L\,\mathrm{expm1}(x)/x` with :math:`L = \log q_{lo}` and
    :math:`x = (\beta+1)L`, so the :math:`\beta \to -1` limit is the removable
    one (:math:`\to -\log q_{lo}`) rather than a 0/0; a short series replaces the
    ratio for :math:`|x| < 10^{-6}`, which keeps it finite AND differentiable in
    ``beta`` there.  ``beta = -1`` is INSIDE the shipped prior [-2, 7] and
    ``beta`` is sampled, so a dead branch there would poison its cotangent.

    The supremum is taken at an endpoint because ``q**beta`` is monotone:
    ``max(q_lo**beta, 1) = exp(max(beta log q_lo, 0))``.  It is returned as 0.0
    on a zero-width panel so that a taper-toe row, whose whole integrand is
    ~exp(-500)-tiny, is not rescaled by an O(1) bound (see
    :meth:`PairingModel._plateau_integral`).
    """
    q_s = jnp.clip(q_lo, _PLATEAU_Q_FLOOR, 1.0)
    L = jnp.log(q_s)
    x = (beta + 1.0) * L
    small = jnp.abs(x) < 1.0e-6
    x_s = jnp.where(small, 1.0, x)
    ratio = jnp.where(small,
                      -L * (1.0 + 0.5 * x + x * x / 6.0),
                      -L * jnp.expm1(x_s) / x_s)
    wide = q_lo < 1.0
    return (jnp.where(wide, ratio, 0.0),
            jnp.where(wide,
                      jnp.exp(jnp.clip(beta * L, 0.0, _PLATEAU_SUP_LOG_CAP)),
                      0.0))


def _tapered_edge_norm(eval_unnorm, plateau_norm, m_min, dm_min, m_max, dm_max):
    r"""Normaliser of a component tapered between SAMPLED edges, edge-exact.

    Splits the support ``[m_min, m_max]`` into the two taper windows and the
    plateau between them::

        N = int_{m_min}^{w_1} S p dm + int_{w_1}^{w_2} p dm + int_{w_2}^{m_max} S p dm

    with ``w_1 = m_min + dm_min``, ``w_2 = m_max - dm_max`` and ``S = 1``
    identically on the plateau.  ``plateau_norm(lo, hi)`` supplies the plateau in
    closed form; the two windows are integrated on WINDOW-RELATIVE nodes
    (``m = a + t (b - a)``, ``t`` uniform on [0, 1] -- the same trick
    :meth:`GWTC5FiducialBPL2PeaksMass._taper_window_grid` uses), so the nodes
    follow the sampled window instead of being crossed by it.  ``w_1`` is clipped
    into the support and ``w_2`` floored at ``w_1``, so overlapping windows
    (allowed by the curated ``m_max`` overrides) neither double-count nor leave a
    gap: the whole support is then covered by the two window integrals of the
    FULL tapered integrand.

    Why not the base class's fixed grid: with ``dm_min`` below the mass-grid
    spacing (h = 0.4 Msun at n_mass = 500, against a DM_MIN prior floor of 0.01)
    the quadrature sees a hard edge at a SAMPLED location, so the normaliser is a
    staircase in ``m_min`` -- measured on ``powerlaw+peak``: exactly flat over
    each 0.4-Msun cell with 10.2% drops at every node crossing, 0.112-nat
    discontinuities in ``log_p_pop``, and ``d log p/d m_min`` = 0 inside a cell
    (1.37 at a node) against a dense-quadrature reference of 0.27.
    """
    t = jnp.linspace(0.0, 1.0, get_mass_grid().size)
    hi = jnp.maximum(m_max, m_min)
    w1 = jnp.clip(m_min + dm_min, m_min, hi)
    w2 = jnp.clip(m_max - dm_max, w1, hi)

    def _window(a, b):
        m = a + t * (b - a)
        return jnp.trapezoid(eval_unnorm(m), m)

    return _window(m_min, w1) + plateau_norm(w1, w2) + _window(w2, hi)


def broken_powerlaw_norm(alpha1, alpha2, m_break, lo, hi):
    r"""Exact normaliser of the two-slope power law on ``[lo, hi]``.

    Matches ``(m/m_break)**-alpha1`` on ``[lo, min(m_break, hi))`` and
    ``(m/m_break)**-alpha2`` on ``[max(m_break, lo), hi)``, i.e. exactly the
    support the model's masks impose, for any ordering of ``lo``, ``m_break``
    and ``hi``.
    """
    brk = jnp.clip(m_break, lo, hi)
    return (_powerlaw_segment_norm(lo, brk, m_break, alpha1)
            + _powerlaw_segment_norm(brk, hi, m_break, alpha2))


@dataclass
class GWTC5FiducialBPL2PeaksMass(MassComponent):
    r"""GWTC-5 fiducial Broken Power Law + 2 Peaks primary-mass model.

    This is the DefaultBBH mass model from GWTC-5 Table 5 / Eqs. B10--B14:
    a normalized broken power law plus two truncated Gaussian peaks, with the
    full mixture multiplied by the low-mass Planck taper
    ``S(m_1 | m_{1,low}, delta_m_1)``.  The high-mass edge is fixed to
    ``m_high = 300 Msun`` and is therefore not sampled.

    Parameter order is ``alpha_1``, ``alpha_2``, ``m_break``, ``mu_1``,
    ``sigma_1``, ``mu_2``, ``sigma_2``, ``m_1_low``, ``delta_m_1``,
    ``lambda_0``, and ``lambda_1``.
    """

    alpha1_spec: ParamSpec
    alpha2_spec: ParamSpec
    m_break_spec: ParamSpec
    mu1_spec: ParamSpec
    sigma1_spec: ParamSpec
    mu2_spec: ParamSpec
    sigma2_spec: ParamSpec
    m1_low_spec: ParamSpec
    delta_m1_spec: ParamSpec
    lambda0_spec: ParamSpec
    lambda1_spec: ParamSpec
    m_high: float = 300.0

    @property
    def param_specs(self):
        return [
            self.alpha1_spec,
            self.alpha2_spec,
            self.m_break_spec,
            self.mu1_spec,
            self.sigma1_spec,
            self.mu2_spec,
            self.sigma2_spec,
            self.m1_low_spec,
            self.delta_m1_spec,
            self.lambda0_spec,
            self.lambda1_spec,
        ]

    @property
    def m1_support_max(self) -> float:
        """Support runs up to the FIXED high-mass edge ``m_high`` (300 Msun by
        default); the broken power law and both Gaussian peaks are cut to
        ``m < m_high``.  This exceeds the default ``M_HI`` ceiling, so the
        opt-in pairing grid must be sized to it."""
        return float(self.m_high)

    @property
    def support(self):
        """This model declares its OWN 300 Msun ceiling, above the M_HI = 200
        normalisation grid, and normalises up to it: :meth:`_norm` is closed
        form over ``[m1_low, m_high]`` plus a quadrature over the taper window
        only, so no fixed grid is involved.  Masking to the shared grid would delete real,
        correctly-normalised support between 200 and 300 Msun -- the documented
        exception the common mask must not swallow (review PHY-08).  The
        component's own ``m < m_high`` cut makes this bound inert; it is
        declared so the metadata is truthful rather than absent."""
        return (None, float(self.m_high))

    def _bpl_raw(self, m, alpha1, alpha2, m_break, m1_low):
        below = (m >= m1_low) & (m < m_break)
        above = (m >= m_break) & (m < self.m_high)
        p_below = (m / m_break) ** (-alpha1)
        p_above = (m / m_break) ** (-alpha2)
        return jnp.where(below, p_below, jnp.where(above, p_above, 0.0))

    def _trunc_gauss_raw(self, m, mu, sigma, m1_low):
        sigma_safe = jnp.maximum(sigma, 1.0e-12)
        support = (m >= m1_low) & (m < self.m_high)
        return jnp.where(support, jnp.exp(-0.5 * ((m - mu) / sigma_safe) ** 2), 0.0)

    def _taper_window_grid(self, m1_low, delta_m1):
        """Quadrature nodes across the low-mass taper window.

        The nodes are placed RELATIVE to the window, ``m = m1_low + t*delta_m1``
        with ``t`` uniform on [0, 1], so they follow the (sampled) window instead
        of being crossed by it: the taper deficit in :meth:`_norm` is then a
        smooth function of ``m1_low`` and ``delta_m1`` with no node-crossing
        steps, and a zero-width window integrates to exactly 0.
        """
        t = jnp.linspace(0.0, 1.0, get_mass_grid().size)
        width = jnp.maximum(jnp.minimum(m1_low + delta_m1, self.m_high) - m1_low, 0.0)
        return m1_low + t * width

    def _component_norms(self, t):
        """Exact normalisers of the three components over ``[m1_low, m_high]``."""
        alpha1, alpha2, m_break, mu1, sigma1, mu2, sigma2, m1_low = t[:8]
        return (
            broken_powerlaw_norm(alpha1, alpha2, m_break, m1_low, self.m_high),
            truncated_gaussian_norm(mu1, sigma1, m1_low, self.m_high),
            truncated_gaussian_norm(mu2, sigma2, m1_low, self.m_high),
        )

    def _mixture_pretaper(self, m, t):
        """``sum_i lambda_i p_i(m)`` with each ``p_i`` EXACTLY normalised over
        ``[m1_low, m_high]``; the caller applies the low-mass taper."""
        alpha1, alpha2, m_break, mu1, sigma1, mu2, sigma2, m1_low = t[:8]
        lambda0, lambda1 = t[9], t[10]
        n_bpl, n_g1, n_g2 = self._component_norms(t)
        bpl = self._bpl_raw(m, alpha1, alpha2, m_break, m1_low) / _pos(n_bpl)
        g1 = self._trunc_gauss_raw(m, mu1, sigma1, m1_low) / _pos(n_g1)
        g2 = self._trunc_gauss_raw(m, mu2, sigma2, m1_low) / _pos(n_g2)
        return lambda0 * bpl + lambda1 * g1 + (1.0 - lambda0 - lambda1) * g2

    def _norm(self, theta) -> jnp.ndarray:
        r"""Normalisation of the tapered mixture -- exact up to the taper window.

        Each component is now normalised analytically over ``[m1_low, m_high]``,
        so :math:`\int p_i\,dm = 1` exactly and the ONLY quadrature left is the
        probability the low-mass taper removes,

            D_i = \int_{m1_low}^{m1_low+\delta m_1} p_i(m)\,[1 - S(m)]\,dm,

        over a window-relative grid (see :meth:`_taper_window_grid`).  Each
        ``1 - D_i`` is clipped to [0, 1] so an unresolvably narrow peak sitting
        inside the taper window can never drive the normalisation negative.
        """
        alpha1, alpha2, m_break, mu1, sigma1, mu2, sigma2, m1_low, delta_m1, lambda0, lambda1 = theta
        lambda2 = 1.0 - lambda0 - lambda1
        valid_weights = (lambda0 >= 0.0) & (lambda1 >= 0.0) & (lambda2 >= 0.0)

        n_bpl, n_g1, n_g2 = self._component_norms(theta)
        m_w = self._taper_window_grid(m1_low, delta_m1)
        if normalization_grid_settings().population_norm == "exact":
            # Opt-in: the kept part integrated directly, the window by the
            # same quadrature plus the closed-form rest above it.  ``1 - D``
            # subtracts the window rule's O(h^2) error from a number near 1,
            # which a component almost entirely inside the window turns into
            # a large relative error of what it keeps (see
            # NormalizationGridSettings; 1.2e-3 on this normaliser at the
            # worst of 300 prior draws).
            keep = sfilter_low(m_w, m1_low, delta_m1)
            top = m_w[-1]

            def kept(raw, n, rest):
                inside = jnp.trapezoid(raw * keep, m_w)
                return jnp.where(n > 0.0, jnp.clip((inside + rest) / _pos(n), 0.0, 1.0), 0.0)

            total = (
                lambda0 * kept(self._bpl_raw(m_w, alpha1, alpha2, m_break, m1_low), n_bpl,
                               broken_powerlaw_norm(alpha1, alpha2, m_break, top, self.m_high))
                + lambda1 * kept(self._trunc_gauss_raw(m_w, mu1, sigma1, m1_low), n_g1,
                                 truncated_gaussian_norm(mu1, sigma1, top, self.m_high))
                + lambda2 * kept(self._trunc_gauss_raw(m_w, mu2, sigma2, m1_low), n_g2,
                                 truncated_gaussian_norm(mu2, sigma2, top, self.m_high))
            )
            return jnp.where(valid_weights, total, 0.0)
        cut = 1.0 - sfilter_low(m_w, m1_low, delta_m1)

        def kept(raw, n):
            deficit = jnp.trapezoid(raw * cut, m_w) / _pos(n)
            return jnp.where(n > 0.0, jnp.clip(1.0 - deficit, 0.0, 1.0), 0.0)

        total = (
            lambda0 * kept(self._bpl_raw(m_w, alpha1, alpha2, m_break, m1_low), n_bpl)
            + lambda1 * kept(self._trunc_gauss_raw(m_w, mu1, sigma1, m1_low), n_g1)
            + lambda2 * kept(self._trunc_gauss_raw(m_w, mu2, sigma2, m1_low), n_g2)
        )
        return jnp.where(valid_weights, total, 0.0)

    def _eval_unnorm(self, m, t):
        m1_low, delta_m1, lambda0, lambda1 = t[7], t[8], t[9], t[10]
        lambda2 = 1.0 - lambda0 - lambda1
        valid_weights = (lambda0 >= 0.0) & (lambda1 >= 0.0) & (lambda2 >= 0.0)
        tapered = self._mixture_pretaper(m, t) * sfilter_low(m, m1_low, delta_m1)
        return jnp.where(valid_weights, tapered, 0.0)


@dataclass
class GWTC5FiducialBPL2PeaksPairing(PairingModel):
    r"""GWTC-5 fiducial low-mass-tapered mass-ratio power law.

    The conditional mass-ratio distribution follows ``q**beta_q`` and applies
    the separate secondary-mass taper ``S(m_2 | m_{2,low}, delta_m_2)`` from
    GWTC-5 Table 5.  This intentionally keeps ``delta_m_2`` independent from
    the primary-mass taper ``delta_m_1``.
    """

    beta_spec: ParamSpec
    m2_low_spec: ParamSpec
    delta_m2_spec: ParamSpec

    @property
    def param_specs(self):
        return [self.beta_spec, self.m2_low_spec, self.delta_m2_spec]

    def _taper_shoulder(self, m_min, dm_min, theta):
        """This model tapers on its OWN ``(m2_low, delta_m2)``, not the caller's.

        ``_eval_unnorm`` below deletes ``m_min``/``dm_min``, so the normaliser's
        panel split (``PairingModel._panel_nodes``) has to read the same
        ``theta`` entries or it lands off the shoulder the integrand has.  The
        production caller passes ``m2_low`` as ``m_min`` and they coincide, but
        ``MixtureModel.component_densities`` would hand a shared pairing the MASS
        component's ``(mmin, dmmin)`` instead.
        """
        del m_min, dm_min
        m2_low, delta_m2 = theta[1], theta[2]
        return m2_low, m2_low + delta_m2

    def _plateau_integral(self, m1, q_lo, m_min, dm_min, theta):
        """The kernel above ``m2_low + delta_m2`` is a bare ``q**beta_q``.

        ``sfilter_low`` returns a literal 1.0 at and above the shoulder and the
        ``m2 < m2_low`` cut cannot fire there, so ``_eval_unnorm`` restricted to
        the plateau panel IS ``q**beta_q`` -- verified bitwise over 4000 prior
        draws x 16 panel nodes, worst relative deviation exactly 0.0.
        """
        del m1, m_min, dm_min
        return _powerlaw_plateau_integral(q_lo, theta[0])

    def _scale_bound(self, m1, q_cut, m_min, dm_min, theta):
        """``max(q_cut**beta, 1) * p_unnorm(1 | m1)``; see :func:`_powerlaw_taper_scale_bound`."""
        return _powerlaw_taper_scale_bound(self, m1, q_cut, m_min, dm_min, theta)

    def _kernel_power(self, theta):
        """``q**beta_q`` times the secondary-mass taper on ``(m2_low, delta_m2)``."""
        return theta[0]

    def _eval_unnorm(self, m1, q, m_min, dm_min, theta):
        del m_min, dm_min
        beta_q, m2_low, delta_m2 = theta
        m2 = q * m1
        safe_q = jnp.where(q > 0.0, q, 1.0)
        p = jnp.where(q > 0.0, safe_q ** beta_q, 0.0)
        p = p * sfilter_low(m2, m2_low, delta_m2)
        return jnp.where(m2 < m2_low, 0.0, p)


class GWTC5FiducialBPL2PeaksPopulationModel:
    """GWTC-5 fiducial DefaultBBH Broken Power Law + 2 Peaks model.

    ``spin_component`` may be overridden with any :class:`SpinModel`.  The
    default is a truncated Gaussian in chi_eff (the ``gwtc5_fiducial_bpl2peaks``
    preset), which is not GWTC-5.0's spin model.  GWTC-5.0's Default BBH spin
    model is in the component spins (arXiv:2605.27226 Eqs. B15-B16, Table 6):
    :class:`~darksirens.population.component_spin.GWTC5DefaultSpinModel`, which
    the ``gwtc5_bpl2peaks_component_spin`` preset passes in.  A spin component
    with ``consumes_spin_block`` takes the event's ``(a1, a2, cost1, cost2)``
    block (``spin=``) in place of chi_eff, so it needs a component-basis gwcat
    pair; the mass, pairing and rate factors are the same objects either way.
    """

    def __init__(self, spin_component=None):
        self.mass_component = GWTC5FiducialBPL2PeaksMass(
            ParamSpec(r"$\alpha_1$", -4.0, 12.0),
            ParamSpec(r"$\alpha_2$", -4.0, 12.0),
            ParamSpec(r"$m_{\rm break}$", 20.0, 50.0),
            ParamSpec(r"$\mu_1$", 5.0, 20.0),
            ParamSpec(r"$\sigma_1$", 0.0, 10.0),
            ParamSpec(r"$\mu_2$", 25.0, 60.0),
            ParamSpec(r"$\sigma_2$", 0.0, 10.0),
            ParamSpec(r"$m_{1,{\rm low}}$", 3.0, 10.0),
            ParamSpec(r"$\delta m_1$", 0.0, 10.0),
            ParamSpec(r"$\lambda_0$", 0.0, 1.0),
            ParamSpec(r"$\lambda_1$", 0.0, 1.0),
        )
        self.pairing_component = GWTC5FiducialBPL2PeaksPairing(
            ParamSpec(r"$\beta_q$", -2.0, 7.0),
            ParamSpec(r"$m_{2,{\rm low}}$", 3.0, 10.0),
            ParamSpec(r"$\delta m_2$", 0.0, 10.0),
        )
        self.spin_component = spin_component if spin_component is not None else TruncatedGaussianSpin(
            ParamSpec(r"$\mu_\chi$", 0.0, 1.0),
            ParamSpec(r"$\sigma_\chi$", 0.005, 1.0),
        )
        self.gamma_spec = ParamSpec(r"$\gamma$", -10.0, 10.0)

    @property
    def param_specs(self):
        return [
            *self.mass_component.param_specs,
            *self.pairing_component.param_specs,
            *self.spin_component.param_specs,
            self.gamma_spec,
        ]

    @property
    def constraint_groups(self):
        """Joint prior constraints for the constraint-preserving cube maps.

        ``log_p_pop`` rejects lambda0 + lambda1 > 1 and m2_low > m1_low, but
        rejection alone leaves 75% of the nominal unit cube with zero
        likelihood: nested proposals waste 3 of 4 draws and the evidence is
        shifted by log(1/4) relative to the normalized constrained prior.
        Declaring the constraints here lets ``make_prior_transform`` map the
        cube ONTO the constrained region, so the sampled prior is the
        normalized Table 5 density on it (uniform on the weight simplex, the
        conditional below on the low-mass pair); the ``valid`` mask in
        ``log_p_pop`` remains as a backstop for samplers that build their own
        prior (numpyro) and for overridden bounds.  That backstop is a
        SUPPORT statement only -- it cannot restore a density -- so the
        numpyro backend does not lean on it for the low-mass pair: it samples
        ``m2_low ~ U(lo, m1_low)`` as a dependent site, which is Table 5's
        conditional (``run_sampler`` says so at startup), and keeps rejection
        for the weight simplex only.

        The low-mass pair uses ``conditional_upper``, NOT ``ordered_le``,
        because Table 5 quotes a CONDITIONAL prior --
        ``m1_low ~ U(3, 10)``, ``m2_low ~ U(3, m1_low)``, joint density
        ``1/(7 (m1_low - 3))`` -- and not the uniform density on the ordered
        triangle a sort would give.  The two live on the same support and so
        look interchangeable, but they differ by the m1_low-dependent factor
        ``1/(m1_low - 3)``: the sort's marginal is ``p(m1_low) ~ (m1_low - 3)``,
        which is 2x Table 5's density at m1_low = 10 and 0.14x at 3.5.  That
        tilt is not a normalization -- it pushes the minimum BH mass up, moving
        the low-mass end of the selection function and hence beta and H0 for a
        dark-siren run (review F-115).  ``conditional_upper`` applies
        ``m2_low = 3 + u (m1_low - 3)`` in the cube, which IS Table 5.
        """
        return (
            ("simplex", (r"$\lambda_0$", r"$\lambda_1$")),
            ("conditional_upper", (r"$m_{2,{\rm low}}$", r"$m_{1,{\rm low}}$")),
        )

    def prior_bounds(self):
        return pack_specs(*self.param_specs)

    def prepare(self, theta, dtype):
        """Per-likelihood-point pairing state for ``log_p_pop(..., prepared=)``, or ``None``."""
        n_m = self.mass_component.n_params
        tp = theta[n_m : n_m + self.pairing_component.n_params]
        return self.pairing_component.prepare(tp[1], tp[2], tp, dtype)

    def log_p_pop(self, m1, q, z, chieff, theta, spin=None, prepared=None):
        idx = 0
        tm = theta[idx : idx + self.mass_component.n_params]
        idx += self.mass_component.n_params
        tp = theta[idx : idx + self.pairing_component.n_params]
        idx += self.pairing_component.n_params
        ts = theta[idx : idx + self.spin_component.n_params]
        gamma = theta[idx + self.spin_component.n_params]

        m1_low = tm[7]
        lambda0, lambda1 = tm[9], tm[10]
        m2_low = tp[1]
        valid = (lambda0 + lambda1 <= 1.0) & (m2_low <= m1_low)

        if getattr(self.spin_component, "consumes_spin_block", False):
            # A component-spin block (chosen in Python, so the chi_eff program
            # below is unchanged): the mass and pairing product as below, the
            # spin density added in log space, where its closed form lives.
            if spin is None:
                raise TypeError(
                    f"{type(self.spin_component).__name__} requires the event "
                    "spin block (a1, a2, cost1, cost2): the paired gwcat store "
                    "must be exported in the component spin basis."
                )
            mass_norm = self.mass_component._norm(tm)
            p = (
                self.mass_component(m1, tm, norm=mass_norm)
                * self.pairing_component(m1, q, m2_low, tp[2], tp, prepared=prepared)
            )
            p = jnp.where(valid, p, 0.0)
            log_p = jnp.where(p > 0.0, jnp.log(jnp.maximum(p, jnp.finfo(p.dtype).tiny)), -jnp.inf)
            return log_p + self.spin_component.log_prob(spin, ts) + (gamma - 1.0) * jnp.log1p(z)

        mass_norm = self.mass_component._norm(tm)
        spin_norm = self.spin_component._norm(ts)
        p = (
            self.mass_component(m1, tm, norm=mass_norm)
            * self.pairing_component(m1, q, m2_low, tp[2], tp, prepared=prepared)
            * self.spin_component(chieff, ts, norm=spin_norm)
        )
        p = jnp.where(valid, p, 0.0)
        log_p = jnp.where(p > 0.0, jnp.log(jnp.maximum(p, jnp.finfo(p.dtype).tiny)), -jnp.inf)
        return log_p + (gamma - 1.0) * jnp.log1p(z)


# ---------------------------------------------------------------------------
# GWTC-3 fiducial POWER LAW + PEAK (arXiv:2111.03634, Table VI / Eqs. B4-B7)
# ---------------------------------------------------------------------------
# The published model, verbatim, as a counterpart to the curated
# ``powerlaw+peak`` composition in registry.py -- which is a TUNED mixture
# (w_G = 0.90 in the 35 Msun peak, an untapered Gaussian, per-component
# high-mass smoothing) and reproduces nothing published.  The two differ in
# structure, not only in numbers, which is why this is a bespoke class rather
# than another ``Curated`` entry: Eq. B4 multiplies the WHOLE mixture by the
# low-mass taper, and the grammar's mixture applies each component's own
# smoothing instead.

@dataclass
class GWTC3PowerLawPeakMass(MassComponent):
    r"""GWTC-3 fiducial Power Law + Peak primary-mass model.

    Equation B4 of arXiv:2111.03634 exactly::

        pi(m1) = [(1 - lambda_peak) P(m1 | -alpha, m_max)
                  + lambda_peak G(m1 | mu_m, sigma_m)] S(m1 | m_min, delta_m)

    with ``P`` the normalized power law of spectral index ``-alpha`` cut off at
    ``m_max``, ``G`` the normalized Gaussian, and ``S`` the Eq. B5/B6 taper
    rising from 0 to 1 across ``(m_min, m_min + delta_m)`` --
    :func:`~darksirens.population.utils.sfilter_low` term for term.

    Parameter order follows Table VI with the mass-ratio slope removed (it
    lives on the pairing component): ``alpha``, ``m_min``, ``m_max``,
    ``lambda_peak``, ``mu_m``, ``sigma_m``, ``delta_m``.

    Two structural points worth stating, because they are where an
    "obvious" reimplementation drifts from the paper:

    * The taper multiplies the SUM.  The Gaussian is tapered too, so lowering
      ``m_min`` does not just uncover more power law -- it uncovers peak as
      well.  The curated ``powerlaw+peak`` mixture leaves its Gaussian
      untapered, which is a different density however the weights are set.
    * ``G`` is "a normalized Gaussian distribution" (Eq. B4), i.e. normalized
      over the real line and NOT truncated at ``m_max``, so the model keeps a
      Gaussian tail above the power law's cut-off.  That is the paper's
      statement and it is what is implemented here; with the Table VI priors
      (``mu_m <= 50``, ``sigma_m <= 10``) the tail beyond the ``M_HI = 200``
      normalisation ceiling is below 1e-45 of the mixture, so the analytic
      normaliser below and any grid integral over ``[M_LO, M_HI]`` agree to
      far better than machine precision on the sampled region.
    """

    alpha_spec: ParamSpec
    m_min_spec: ParamSpec
    m_max_spec: ParamSpec
    lambda_peak_spec: ParamSpec
    mu_m_spec: ParamSpec
    sigma_m_spec: ParamSpec
    delta_m_spec: ParamSpec

    @property
    def support(self):
        """No mask: Eq. B4's ``G`` is normalized over the REAL LINE and is
        deliberately not truncated at ``m_max``, so this model's upper tail is
        the paper's statement, not a leak (see the class docstring).  It is the
        documented exception the common finite-support mask must not swallow
        (review PHY-08); the analytic ``_norm`` below integrates that same real
        line, so masking would break the normalisation it is paired with."""
        return (None, None)

    @property
    def param_specs(self):
        return [
            self.alpha_spec,
            self.m_min_spec,
            self.m_max_spec,
            self.lambda_peak_spec,
            self.mu_m_spec,
            self.sigma_m_spec,
            self.delta_m_spec,
        ]

    def _powerlaw_pdf(self, m, alpha, m_min, m_max):
        """``P(m | -alpha, m_max)``: normalized over ``[m_min, m_max]``.

        Table VI's priors are disjoint (``m_min`` in [2, 10], ``m_max`` in
        [30, 100]), so ``m_max > m_min`` always and the segment normaliser is
        never degenerate -- no ordering constraint group is needed for this
        pair, unlike the GWTC-5 model's two low-mass edges.
        """
        norm = _powerlaw_segment_norm(m_min, m_max, 1.0, alpha)
        raw = jnp.where((m >= m_min) & (m <= m_max), m ** (-alpha), 0.0)
        return raw / _pos(norm)

    def _gaussian_pdf(self, m, mu, sigma):
        """``G(m | mu_m, sigma_m)``: the normalized Gaussian of Eq. B4."""
        s = jnp.maximum(sigma, _NORM_SIGMA_FLOOR)
        # sigma sqrt(2 pi) == 2 sigma sqrt(pi/2), reusing the module constant.
        return jnp.exp(-0.5 * ((m - mu) / s) ** 2) / (2.0 * s * _SQRT_PI_2)

    def _mixture_pretaper(self, m, t):
        """``(1 - lambda) P + lambda G``, each member exactly normalized."""
        alpha, m_min, m_max, lam, mu, sigma = t[0], t[1], t[2], t[3], t[4], t[5]
        return ((1.0 - lam) * self._powerlaw_pdf(m, alpha, m_min, m_max)
                + lam * self._gaussian_pdf(m, mu, sigma))

    def _taper_window_grid(self, m_min, delta_m):
        """Quadrature nodes across the taper window, placed RELATIVE to it
        (``m = m_min + t delta_m``, ``t`` uniform on [0, 1]) so the deficit in
        :meth:`_norm` follows the sampled window instead of being crossed by
        it, and a ``delta_m = 0`` window (the prior floor) integrates to
        exactly 0 rather than to one stray cell.  Same construction as
        :meth:`GWTC5FiducialBPL2PeaksMass._taper_window_grid`."""
        t = jnp.linspace(0.0, 1.0, get_mass_grid().size)
        width = jnp.maximum(delta_m, 0.0)
        return m_min + t * width

    def _norm(self, theta) -> jnp.ndarray:
        r"""Normalisation of the tapered mixture -- exact up to the taper window.

        Both components are normalized in closed form, so the only quadrature
        left is the probability the taper removes,

            D_i = \int p_i(m) [1 - S(m | m_min, delta_m)] dm,

        which for the power law is confined to the window ``[m_min, m_min +
        delta_m]`` (it is zero below ``m_min`` anyway) but for the Gaussian
        also includes ALL of its mass below ``m_min`` -- the taper is zero
        there and the Gaussian is not truncated.  Dropping that piece would
        over-normalise every draw whose peak sits near the low-mass edge.  It
        is available exactly as ``Phi((m_min - mu)/sigma)``, so only the window
        integral is numerical.  Each ``1 - D_i`` is clipped to [0, 1] so
        rounding in the window quadrature can never drive the mixture
        normalisation negative.
        """
        alpha, m_min, m_max, lam, mu, sigma, delta_m = theta
        m_w = self._taper_window_grid(m_min, delta_m)
        if normalization_grid_settings().population_norm == "exact":
            # Opt-in: the kept part integrated directly (see the GWTC-5
            # model's _norm): measured at alpha = 10.8, m_min = 3.24,
            # delta_m = 9.11 (inside Table VI) the default ``1 - D`` keeps
            # 1.18e-3 of the power law against a true 1.46e-3, and this
            # normaliser is 0.37% low.
            keep = sfilter_low(m_w, m_min, delta_m)
            top = m_w[-1]
            s = jnp.maximum(sigma, _NORM_SIGMA_FLOOR)
            pl_rest = (_powerlaw_segment_norm(top, m_max, 1.0, alpha)
                       / _pos(_powerlaw_segment_norm(m_min, m_max, 1.0, alpha)))
            kept_pl = jnp.clip(jnp.trapezoid(self._powerlaw_pdf(m_w, alpha, m_min, m_max) * keep, m_w)
                               + pl_rest, 0.0, 1.0)
            # P(m > top) of the untruncated Gaussian, through erfc.
            kept_g = jnp.clip(jnp.trapezoid(self._gaussian_pdf(m_w, mu, s) * keep, m_w)
                              + 0.5 * erfc((top - mu) / (s * _SQRT2)), 0.0, 1.0)
            return (1.0 - lam) * kept_pl + lam * kept_g
        cut = 1.0 - sfilter_low(m_w, m_min, delta_m)

        def kept(pdf, below=0.0):
            deficit = below + jnp.trapezoid(pdf * cut, m_w)
            return jnp.clip(1.0 - deficit, 0.0, 1.0)

        s = jnp.maximum(sigma, _NORM_SIGMA_FLOOR)
        # Phi((m_min - mu)/sigma), written through erfc so a peak far above
        # m_min underflows to 0 instead of cancelling two values near 1.
        gauss_below_edge = 0.5 * erfc((mu - m_min) / (s * _SQRT2))

        kept_pl = kept(self._powerlaw_pdf(m_w, alpha, m_min, m_max))
        kept_g = kept(self._gaussian_pdf(m_w, mu, s), below=gauss_below_edge)
        return (1.0 - lam) * kept_pl + lam * kept_g

    def _eval_unnorm(self, m, t):
        m_min, delta_m = t[1], t[6]
        return self._mixture_pretaper(m, t) * sfilter_low(m, m_min, delta_m)


class GWTC3PowerLawPeakPopulationModel:
    """GWTC-3 fiducial Power Law + Peak model (arXiv:2111.03634, Table VI).

    ``spin_component`` may be overridden with any :class:`SpinModel`; a model
    with ``consumes_spin_block`` (the 4-D :class:`ComponentSpinModel`) makes
    this the Table VI mass model x a component-spin model, which the chi_eff
    parameterisation could not represent (see __init__ note).  The Table XII
    Default spin model is ``ComponentSpinModel(..., tilt_mixture="binary")``;
    the default ``"per_spin"`` form (what the ``gwtc3_plpeak_component_spin``
    preset uses) has the same one-tilt marginal but a different joint tilt
    density.
    """

    def __init__(self, spin_component=None):
        # Prior bounds are Table VI verbatim; see the registry entry for the
        # provenance of the fiducial vector.
        self.mass_component = GWTC3PowerLawPeakMass(
            ParamSpec(r"$\alpha$", -4.0, 12.0),
            ParamSpec(r"$m_{\min}$", 2.0, 10.0),
            ParamSpec(r"$m_{\max}$", 30.0, 100.0),
            ParamSpec(r"$\lambda_{\rm peak}$", 0.0, 1.0),
            ParamSpec(r"$\mu_m$", 20.0, 50.0),
            ParamSpec(r"$\sigma_m$", 1.0, 10.0),
            ParamSpec(r"$\delta_m$", 0.0, 10.0),
        )
        # Eq. B7: pi(q | beta_q, m1, m_min, delta_m) ~ q**beta_q S(q m1 |
        # m_min, delta_m) -- exactly PowerLawPairing, evaluated at the mass
        # model's OWN (m_min, delta_m).
        self.pairing_component = PowerLawPairing(ParamSpec(r"$\beta_q$", -2.0, 7.0))
        # NOT from Table VI, and deliberately the repo's DEFAULT spin block
        # (same bounds as registry._default_spin) rather than an invented one.
        # The GWTC-3 Default spin model (Table XII) is a Beta distribution in
        # component spin magnitude plus a cos-tilt mixture; this likelihood
        # works in chi_eff, so the two parameterisations cannot be identified
        # and dressing one up as the other would be a fabrication.  The rate
        # law is likewise the repo's (1+z)^(gamma-1); only the fiducial gamma
        # is taken from the paper (its kappa), which the registry entry notes.
        # (With DS-08's ComponentSpinModel passed in instead, the Table XII
        # Default spin model IS representable, as tilt_mixture="binary"; the
        # chi_eff default below is unchanged.)
        self.spin_component = spin_component if spin_component is not None else TruncatedGaussianSpin(
            ParamSpec(r"$\mu_\chi$", CHI_MU.lo, CHI_MU.hi, name="mu_chi"),
            ParamSpec(r"$\sigma_\chi$", CHI_SIGMA.lo, CHI_SIGMA.hi, name="sigma_chi"),
        )
        self.gamma_spec = ParamSpec(r"$\gamma$", -10.0, 10.0)

    @property
    def param_specs(self):
        return [
            *self.mass_component.param_specs,
            *self.pairing_component.param_specs,
            *self.spin_component.param_specs,
            self.gamma_spec,
        ]

    @property
    def constraint_groups(self):
        """No joint prior constraints -- deliberately, and this is the place to
        say why rather than leave the absence to be read as an oversight.

        The GWTC-5 fiducial model carries two low-mass edges (``m_1,low`` and
        ``m_2,low``) whose Table 5 prior is CONDITIONAL, which is what the
        ``conditional_upper`` cube map in
        :func:`~darksirens.inference.prior.make_prior_transform` exists for.
        Table VI has ONE minimum mass: the same ``m_min`` sets the primary-mass
        taper (Eq. B4) and the mass-ratio taper (Eq. B7), and the paper says so
        explicitly -- "a single minimum mass is imposed upon all BH".  There is
        therefore no ordered pair to constrain here.  Adding a second low-mass
        parameter so that a cube map would have something to act on would
        invent a parameter the model does not have; leaving ``ordered_le`` on a
        pair that does not exist would be worse.  ``m_min`` and ``m_max`` are
        not an ordered pair either: their Table VI priors, U(2, 10) and
        U(30, 100), are disjoint, so ``m_max > m_min`` holds identically and no
        prior volume is wasted.
        """
        return ()

    def prior_bounds(self):
        return pack_specs(*self.param_specs)

    def prepare(self, theta, dtype):
        """Per-likelihood-point pairing state for ``log_p_pop(..., prepared=)``, or ``None``."""
        n_m = self.mass_component.n_params
        tm = theta[:n_m]
        tp = theta[n_m : n_m + self.pairing_component.n_params]
        return self.pairing_component.prepare(tm[1], tm[6], tp, dtype)

    def log_p_pop(self, m1, q, z, chieff, theta, spin=None, prepared=None):
        idx = 0
        tm = theta[idx : idx + self.mass_component.n_params]
        idx += self.mass_component.n_params
        tp = theta[idx : idx + self.pairing_component.n_params]
        idx += self.pairing_component.n_params
        ts = theta[idx : idx + self.spin_component.n_params]
        gamma = theta[idx + self.spin_component.n_params]

        # Eq. B7 shares the mass model's taper parameters; passing anything
        # else here (a separate secondary-mass edge, say) would be a different
        # model from the published one.
        m_min, delta_m = tm[1], tm[6]

        mass_norm = self.mass_component._norm(tm)
        spin_norm = self.spin_component._norm(ts)
        if getattr(self.spin_component, "consumes_spin_block", False):
            p_spin = self.spin_component(chieff, ts, norm=spin_norm, spin=spin)
        else:
            p_spin = self.spin_component(chieff, ts, norm=spin_norm)
        p = (
            self.mass_component(m1, tm, norm=mass_norm)
            * self.pairing_component(m1, q, m_min, delta_m, tp, prepared=prepared)
            * p_spin
        )
        log_p = jnp.where(p > 0.0, jnp.log(jnp.maximum(p, jnp.finfo(p.dtype).tiny)), -jnp.inf)
        return log_p + (gamma - 1.0) * jnp.log1p(z)


# ============================================================
# GWTC-5 MultiPeak (MLTP) -- arXiv:2605.27227 Sec. 2.3 and Table 5, with the
# equations of arXiv:2509.04348 (GWTC-4.0 cosmology) App. C, Eqs. C1-C9.
# ============================================================
# Same structure as GWTC3PowerLawPeakMass (one low-mass taper multiplying the
# WHOLE mixture), with two peaks instead of one and the peaks truncated on
# ``[m_min, m_max]`` as Eq. C9 writes.  icarogw 2.0.3 ``massprior_MultiPeak``
# (wrappers.py) truncates them on ``[m_min, mu + 5 sigma]`` instead, so its
# peaks can reach above ``m_max``; see GWTC5MultiPeakPopulationModel.

@dataclass
class GWTC5MultiPeakMass(MassComponent):
    r"""GWTC-5 MultiPeak primary-mass model: Eq. C9 of arXiv:2509.04348 for
    the bracket, times the low-mass taper ``S`` that Eq. C4 applies to the
    whole primary-mass density of the PLP and MLTP models::

        pi(m1) = [(1 - lambda_g) P(m1 | -alpha, m_min, m_max)
                  + lambda_g lambda_low G(m1 | mu_low, sigma_low)
                  + lambda_g (1 - lambda_low) G(m1 | mu_high, sigma_high)]
                 x S(m1 | m_min, delta_m)

    ``P`` is the power law and each ``G`` a Gaussian, all normalised on
    ``[m_min, m_max]``; ``S`` is the Eq. C5-C6 low-mass taper, identical to
    :func:`~darksirens.population.utils.sfilter_low`.

    Parameter order is GWTC-5 Table 5 with the mass-ratio slope removed (it
    lives on the pairing component): ``alpha``, ``m_min``, ``m_max``,
    ``delta_m``, ``mu_low``, ``sigma_low``, ``mu_high``, ``sigma_high``,
    ``lambda_g``, ``lambda_low``.

    A peak whose mass on ``[m_min, m_max]`` underflows to zero (inside Table 5:
    ``mu = 100``, ``sigma = 0.4``, ``m_max = 50``) contributes nothing, and
    :meth:`_norm` renormalises the rest instead of dividing by zero.
    """

    alpha_spec: ParamSpec
    m_min_spec: ParamSpec
    m_max_spec: ParamSpec
    delta_m_spec: ParamSpec
    mu_low_spec: ParamSpec
    sigma_low_spec: ParamSpec
    mu_high_spec: ParamSpec
    sigma_high_spec: ParamSpec
    lambda_g_spec: ParamSpec
    lambda_low_spec: ParamSpec

    @property
    def param_specs(self):
        return [
            self.alpha_spec,
            self.m_min_spec,
            self.m_max_spec,
            self.delta_m_spec,
            self.mu_low_spec,
            self.sigma_low_spec,
            self.mu_high_spec,
            self.sigma_high_spec,
            self.lambda_g_spec,
            self.lambda_low_spec,
        ]

    def _powerlaw_pdf(self, m, alpha, m_min, m_max):
        """``P(m | -alpha, m_min, m_max)``: normalized over ``[m_min, m_max]``.

        Table 5's ``m_min`` U(2, 10) and ``m_max`` U(50, 200) are disjoint, so
        the segment is never degenerate.
        """
        norm = _powerlaw_segment_norm(m_min, m_max, 1.0, alpha)
        raw = jnp.where((m >= m_min) & (m <= m_max), m ** (-alpha), 0.0)
        return raw / _pos(norm)

    def _peak_pdf(self, m, mu, sigma, m_min, m_max):
        """Gaussian normalized over ``[m_min, m_max]`` (Eq. C9), and whether it
        carries any mass there in floating point."""
        s = jnp.maximum(sigma, _NORM_SIGMA_FLOOR)
        norm = truncated_gaussian_norm(mu, s, m_min, m_max)
        raw = jnp.where((m >= m_min) & (m <= m_max),
                        jnp.exp(-0.5 * ((m - mu) / s) ** 2), 0.0)
        return raw / _pos(norm), norm > 0.0

    def _mixture_weights(self, lambda_g, lambda_low):
        """Weights of (power law, low peak, high peak) in Eq. C9."""
        w_pl = 1.0 - lambda_g
        w_lo = lambda_g * lambda_low
        w_hi = lambda_g * (1.0 - lambda_low)
        return w_pl, w_lo, w_hi

    def _mixture_pretaper(self, m, t):
        """Weighted sum of the three members before the taper, plus the
        mass it carries (1 unless a peak underflows to zero on its window)."""
        alpha, m_min, m_max = t[0], t[1], t[2]
        mu_lo, sig_lo, mu_hi, sig_hi = t[4], t[5], t[6], t[7]
        w_pl, w_lo, w_hi = self._mixture_weights(t[8], t[9])
        g_lo, alive_lo = self._peak_pdf(m, mu_lo, sig_lo, m_min, m_max)
        g_hi, alive_hi = self._peak_pdf(m, mu_hi, sig_hi, m_min, m_max)
        p = (w_pl * self._powerlaw_pdf(m, alpha, m_min, m_max)
             + w_lo * g_lo + w_hi * g_hi)
        mass = (w_pl + jnp.where(alive_lo, w_lo, 0.0)
                + jnp.where(alive_hi, w_hi, 0.0))
        return p, mass

    def _norm(self, theta) -> jnp.ndarray:
        r"""Normalisation of the tapered mixture -- exact up to the taper window.

        Every member is truncated at ``m_min``, so the taper removes mass only
        inside ``[m_min, m_min + delta_m]``; that deficit is the only
        quadrature, on window-relative nodes (same construction as
        :meth:`GWTC3PowerLawPeakMass._taper_window_grid`).  Under the opt-in
        ``population_norm="exact"`` the kept part of each member is integrated
        directly instead, as in :meth:`GWTC3PowerLawPeakMass._norm`.
        """
        m_min, delta_m = theta[1], theta[3]
        t = jnp.linspace(0.0, 1.0, get_mass_grid().size)
        m_w = m_min + t * jnp.maximum(delta_m, 0.0)
        if normalization_grid_settings().population_norm == "exact":
            # Opt-in: the window trapezoid of p * S plus the closed-form mass
            # of each member on [m_min + delta_m, m_max].  The default
            # ``mass - deficit`` below subtracts the window rule's O(h^2)
            # error from a number near 1: at alpha = 12, m_min = 2,
            # delta_m = 10, lambda_g = 0 (inside Table 5) it clips to 0
            # against a true 5.50e-5.
            alpha, m_max = theta[0], theta[2]
            w_pl, w_lo, w_hi = self._mixture_weights(theta[8], theta[9])
            keep = sfilter_low(m_w, m_min, delta_m)
            top = m_w[-1]
            pl_rest = (_powerlaw_segment_norm(top, m_max, 1.0, alpha)
                       / _pos(_powerlaw_segment_norm(m_min, m_max, 1.0, alpha)))
            kept_pl = jnp.clip(jnp.trapezoid(self._powerlaw_pdf(m_w, alpha, m_min, m_max) * keep, m_w)
                               + pl_rest, 0.0, 1.0)

            def kept_peak(mu, sigma):
                g, alive = self._peak_pdf(m_w, mu, sigma, m_min, m_max)
                rest = (truncated_gaussian_norm(mu, sigma, top, m_max)
                        / _pos(truncated_gaussian_norm(mu, sigma, m_min, m_max)))
                return jnp.where(alive, jnp.clip(jnp.trapezoid(g * keep, m_w) + rest, 0.0, 1.0), 0.0)

            return (w_pl * kept_pl + w_lo * kept_peak(theta[4], theta[5])
                    + w_hi * kept_peak(theta[6], theta[7]))
        p_w, mass = self._mixture_pretaper(m_w, theta)
        deficit = jnp.trapezoid(p_w * (1.0 - sfilter_low(m_w, m_min, delta_m)), m_w)
        return jnp.clip(mass - deficit, 0.0, mass)

    def _eval_unnorm(self, m, t):
        p, _ = self._mixture_pretaper(m, t)
        return p * sfilter_low(m, t[1], t[3])


class GWTC5MultiPeakPopulationModel:
    """GWTC-5 MultiPeak mass model with a Madau-Dickinson merger rate.

    Mass and pairing priors are GWTC-5 Table 5 (arXiv:2605.27227, p.30);
    the rate is Eq. A.2 with the Table 8 priors (p.32), evaluated by
    :func:`~darksirens.population.base.log_madau_dickinson_rate`.

    Pairing is GWTC-4 Eq. C8, ``p(m2 | m1) ~ m2^beta S(m2)`` on
    ``[m_min, m1]`` -- exactly :class:`PowerLawPairing` at the mass model's
    own ``(m_min, delta_m)``.  Since every primary-mass member ends at
    ``m_max``, ``m2 <= m1 <= m_max`` always.  icarogw's secondary is a power
    law on ``[m_min, m_max]`` conditioned on ``m1``, which is the same density
    there; the two models differ only through icarogw's peaks, which run to
    ``mu + 5 sigma`` and so can place ``m1`` above ``m_max``.

    ``spin_component`` defaults to the repo's chi_eff block, as for the
    GWTC-3 model.  It is NOT a GWTC-5 spin model: the fiducial MLTP analysis
    keeps the PE spin prior (uniform magnitudes, isotropic tilts), and the
    GAUSSIAN and second spin models of Sec. 2.3 (p.14-15) model component
    spins, which a chi_eff block cannot represent.
    """

    def __init__(self, spin_component=None):
        self.mass_component = GWTC5MultiPeakMass(
            ParamSpec(r"$\alpha$", 1.5, 12.0),
            ParamSpec(r"$m_{\min}$", 2.0, 10.0),
            ParamSpec(r"$m_{\max}$", 50.0, 200.0),
            ParamSpec(r"$\delta_m$", 1.0e-3, 10.0),
            ParamSpec(r"$\mu_{\rm low}$", 5.0, 100.0),
            ParamSpec(r"$\sigma_{\rm low}$", 0.4, 10.0),
            ParamSpec(r"$\mu_{\rm high}$", 5.0, 100.0),
            ParamSpec(r"$\sigma_{\rm high}$", 0.4, 15.0),
            ParamSpec(r"$\lambda_g$", 0.0, 1.0),
            ParamSpec(r"$\lambda_{g,\rm low}$", 0.0, 1.0),
        )
        self.pairing_component = PowerLawPairing(ParamSpec(r"$\beta$", -4.0, 12.0))
        self.spin_component = spin_component if spin_component is not None else TruncatedGaussianSpin(
            ParamSpec(r"$\mu_\chi$", CHI_MU.lo, CHI_MU.hi, name="mu_chi"),
            ParamSpec(r"$\sigma_\chi$", CHI_SIGMA.lo, CHI_SIGMA.hi, name="sigma_chi"),
        )
        self.rate_specs = [
            ParamSpec(r"$\gamma$", 0.0, 12.0, name="gamma"),
            ParamSpec(r"$\kappa$", 0.0, 6.0, name="kappa"),
            ParamSpec(r"$z_{\rm peak}$", 0.0, 4.0, name="z_peak"),
        ]

    @property
    def param_specs(self):
        return [
            *self.mass_component.param_specs,
            *self.pairing_component.param_specs,
            *self.spin_component.param_specs,
            *self.rate_specs,
        ]

    @property
    def constraint_groups(self):
        """None: Table 5 has one ``m_min`` and disjoint ``m_min``/``m_max``
        priors, and imposes no ordering on ``mu_low``/``mu_high``."""
        return ()

    def prior_bounds(self):
        return pack_specs(*self.param_specs)

    def prepare(self, theta, dtype):
        """Per-likelihood-point pairing state for ``log_p_pop(..., prepared=)``, or ``None``."""
        n_m = self.mass_component.n_params
        tm = theta[:n_m]
        tp = theta[n_m : n_m + self.pairing_component.n_params]
        return self.pairing_component.prepare(tm[1], tm[3], tp, dtype)

    def log_p_pop(self, m1, q, z, chieff, theta, spin=None, prepared=None):
        idx = 0
        tm = theta[idx : idx + self.mass_component.n_params]
        idx += self.mass_component.n_params
        tp = theta[idx : idx + self.pairing_component.n_params]
        idx += self.pairing_component.n_params
        ts = theta[idx : idx + self.spin_component.n_params]
        idx += self.spin_component.n_params
        gamma, kappa, z_peak = theta[idx], theta[idx + 1], theta[idx + 2]

        m_min, delta_m = tm[1], tm[3]

        mass_norm = self.mass_component._norm(tm)
        spin_norm = self.spin_component._norm(ts)
        if getattr(self.spin_component, "consumes_spin_block", False):
            p_spin = self.spin_component(chieff, ts, norm=spin_norm, spin=spin)
        else:
            p_spin = self.spin_component(chieff, ts, norm=spin_norm)
        p = (
            self.mass_component(m1, tm, norm=mass_norm)
            * self.pairing_component(m1, q, m_min, delta_m, tp, prepared=prepared)
            * p_spin
        )
        log_p = jnp.where(p > 0.0, jnp.log(jnp.maximum(p, jnp.finfo(p.dtype).tiny)), -jnp.inf)
        return log_p + log_madau_dickinson_rate(z, gamma, kappa, z_peak)


_LOG_SQRT_2PI = 0.9189385332046727
_EPS = 1.0e-30


@dataclass
class GolombRemnantMass1G(MassComponent):
    r"""Golomb--Isi--Farr 1G remnant mass distribution.

    This implements the physical model

        progenitor IMF  p(M_I)
        remnant map     M_I -> M_BH
        lognormal scatter in ln M_BH

    The unnormalised 1G BH mass density is

        phi_1G(m) = int dM_I p(M_I) p(m | M_I),

    where p(M_I) is a broken power law with fixed break 20 Msun,
    and p(m | M_I) is lognormal around the piecewise linear/quadratic
    remnant map.

    There is no minimum black-hole mass: the integral starts at the mass
    grid's lower bound ``m_lo`` (``M_LO = 1`` Msun) and
    :class:`GolombSymmetricMassPopulationModel` is zero below its first node,
    so the population's low-mass edge is that normalisation-grid constant.
    Below ``M_tr`` the density follows the IMF ``(m/20)**-a``, so at the
    registered ``golomb_1g`` fiducial most binaries sit near that edge
    (P(m2 < 3 Msun) = 0.96, P(m1 < 5 Msun) = 0.82), and the selection
    integral depends on how far down the injection set reaches.

    Parameter order
    ---------------
    a
        Low-progenitor-mass IMF slope below 20 Msun.
    b
        High-progenitor-mass IMF slope above 20 Msun.
    m_tr
        Linear-to-quadratic transition mass.
    delta_m
        Difference M_BH,max - M_tr. This enforces M_BH,max > M_tr.
    sigma
        Lognormal scatter in ln M_BH at fixed progenitor mass.
    """

    a_spec: ParamSpec
    b_spec: ParamSpec
    m_tr_spec: ParamSpec
    delta_m_spec: ParamSpec
    sigma_spec: ParamSpec

    @property
    def support(self):
        """No mask: :meth:`_eval_unnorm` interpolates a precomputed
        ``phi_1G`` table with ``left=0.0, right=0.0``, so the model already
        carries its own hard edges wherever that table ends.  The documented
        exception the common finite-support mask must not swallow (PHY-08)."""
        return (None, None)

    @property
    def param_specs(self):
        return [
            self.a_spec,
            self.b_spec,
            self.m_tr_spec,
            self.delta_m_spec,
            self.sigma_spec,
        ]

    def _mean_remnant_mass(self, m_i, m_tr, delta_m):
        """Piecewise Golomb remnant map.

        We parameterise M_BH,max = M_tr + delta_m so that the physical
        constraint M_BH,max > M_tr is automatic when delta_m > 0.
        """
        m_bh_max = m_tr + delta_m
        m_disrupt = 2.0 * m_bh_max - m_tr

        # Original denominator is 4 * (M_tr - M_BH,max) = -4 delta_m.
        denom = -4.0 * jnp.maximum(delta_m, _EPS)

        quad = m_bh_max + (m_i - 2.0 * m_bh_max + m_tr) ** 2 / denom

        mbar = jnp.where(
            m_i < m_tr,
            m_i,
            jnp.where(m_i < m_disrupt, quad, 0.0),
        )

        valid = (delta_m > 0.0) & (m_tr > 0.0)
        return jnp.where(valid & (mbar > 0.0), mbar, 0.0)

    def _progenitor_imf(self, m_i, a, b):
        """Broken power-law progenitor distribution with fixed break 20 Msun."""
        x = jnp.maximum(m_i / 20.0, _EPS)
        return jnp.where(m_i < 20.0, x ** (-a), x ** (-b))

    def _progenitor_split_nodes(self, m_tr, delta_m):
        """Progenitor masses and weights of ``golomb_quadrature="split"``.

        The integral over ``M_I`` in ``[m_lo, m_hi]`` (the domain the default
        trapezoid on the mass grid covers) in three panels whose edges are the
        fixed IMF break at 20 Msun and the SAMPLED ``M_tr`` and
        ``m_disrupt = M_tr + 2 Delta``, above which no remnant forms:

        * ``[m_lo, 20]`` and ``[20, M_tr]``, where the remnant mass is
          ``M_I`` and the kernel in ``ln M_I`` is a Gaussian of width
          ``sigma``: trapezoid nodes uniform in ``ln M_I``;
        * ``[M_tr, m_disrupt]``, the quadratic map up to its peak at the
          disruption edge: Gauss-Legendre nodes in ``M_I``.

        The nodes move with the edges, so ``phi_1G`` is smooth in ``M_tr``
        and ``Delta`` (the fixed grid's nodes are crossed by the edge, where
        the integrand drops from its maximum to zero), and the ln-spacing
        resolves the narrowest kernel of the prior (the fixed grid sees a
        kernel narrower than its 0.4 Msun spacing at one node only).  An edge
        outside ``[m_lo, m_hi]`` is clipped into it, so an empty panel has
        zero weight.
        """
        s = normalization_grid_settings()
        lo, hi = s.m_lo, s.m_hi
        n_lo, n_mid, _ = GOLOMB_SPLIT_NODES
        e_tr = jnp.clip(m_tr, lo, hi)
        e_brk = jnp.minimum(jnp.clip(20.0, lo, hi), e_tr)
        e_dis = jnp.clip(m_tr + 2.0 * delta_m, e_tr, hi)

        def log_trapezoid(a, b, n):
            u = jnp.log(a) + jnp.linspace(0.0, 1.0, n) * (jnp.log(b) - jnp.log(a))
            h = (jnp.log(b) - jnp.log(a)) / (n - 1)
            ends = jnp.zeros(n).at[0].set(0.5).at[-1].set(0.5)
            m_i = jnp.exp(u)
            return m_i, h * (1.0 - ends) * m_i      # dM = M du

        t_top, w_top = get_golomb_top_quadrature()
        m_a, w_a = log_trapezoid(lo, e_brk, n_lo)
        m_b, w_b = log_trapezoid(e_brk, e_tr, n_mid)
        m_c = e_tr + t_top * (e_dis - e_tr)
        w_c = w_top * (e_dis - e_tr)
        return (jnp.concatenate([m_a, m_b, m_c]),
                jnp.concatenate([w_a, w_b, w_c]))

    def _eval_1g_unnorm(self, m, t):
        """Unnormalised 1G BH mass density phi_1G(m).

        ``phi_1G(m) = int IMF(M_I) LN(m | ln mbar(M_I), sigma) dM_I`` over
        ``M_I`` in ``[m_lo, m_hi]``, by default a trapezoid on the mass grid;
        ``golomb_quadrature="split"`` (opt-in) uses
        :meth:`_progenitor_split_nodes` instead (see
        ``NormalizationGridSettings`` for what the default rule gets wrong).
        """
        a, b, m_tr, delta_m, sigma = t

        m_shape = jnp.shape(m)
        m_eval = jnp.reshape(jnp.asarray(m), (-1, 1))

        split = normalization_grid_settings().golomb_quadrature == "split"
        if split:
            m_i_grid, w_i = self._progenitor_split_nodes(m_tr, delta_m)
        else:
            m_i_grid = get_mass_grid()
        m_i = jnp.reshape(m_i_grid, (1, -1))

        mbar = self._mean_remnant_mass(m_i, m_tr, delta_m)
        imf = self._progenitor_imf(m_i, a, b)

        sigma_safe = jnp.maximum(sigma, _EPS)
        log_m = jnp.log(jnp.maximum(m_eval, _EPS))
        log_mbar = jnp.log(jnp.maximum(mbar, _EPS))

        # Lognormal density p(m | M_I). Constants matter only up to final
        # normalisation, but keeping 1/m and 1/sigma gives correct shape.
        log_kernel = (
            -0.5 * ((log_m - log_mbar) / sigma_safe) ** 2
            - jnp.log(jnp.maximum(m_eval, _EPS))
            - jnp.log(sigma_safe)
            - _LOG_SQRT_2PI
        )

        kernel = jnp.exp(log_kernel)
        kernel = jnp.where((m_eval > 0.0) & (mbar > 0.0) & (sigma > 0.0), kernel, 0.0)

        integrand = imf * kernel
        if split:
            phi = jnp.sum(w_i * integrand, axis=-1)
        else:
            phi = jnp.trapezoid(integrand, m_i_grid, axis=-1)

        return jnp.reshape(phi, m_shape)

    def _eval_unnorm(self, m, t):
        return self._eval_1g_unnorm(m, t)


@dataclass
class GolombRemnantMass1GPlusTail(GolombRemnantMass1G):
    r"""Golomb 1G remnant mass distribution plus high-mass power-law tail.

    This implements the non-evolving version of the full mass model:

        phi(m) = phi_1G(m)
               + taper(m | M_BH,max) f_PL phi_1G(M_BH,max)
                 (m / M_BH,max)^(-c)

    The tail approximates 2G/high-mass contamination. I parameterise the
    amplitude by log10_f_pl for sampling stability.

    ``tail_taper`` picks the turn-on.  ``"logistic"`` (default, the frozen
    reference's) never reaches zero: below the window it decays only like
    ``exp(12 m / dm_tail)``, while ``(m / M_BH,max)**-c`` grows toward low
    mass, so for a wide window and a steep tail the product turns up again
    below about ``c dm_tail / 12`` and the "high-mass" tail sets the
    low-mass shape.  Inside the shipped prior box (``c`` up to 8,
    ``dm_tail`` up to 20) it holds 47% of all mass below 10 Msun at
    ``c = 8``, ``dm_tail = 20`` and the fiducial ``log10_f_PL = -1.4``
    (3.7 times ``phi_1G`` at 1 Msun; 96% of all mass at
    ``log10_f_PL = 0``), against 0 at ``c = 4``, ``dm_tail = 5``; more than
    1% of all black holes below 20 Msun in about 2% of the
    ``(c, dm_tail)`` box at the fiducial amplitude.  ``"planck"``
    (opt-in) is :func:`~darksirens.population.utils.sfilter_low` across
    ``[M_BH,max - dm_tail, M_BH,max]``: identically zero below the window,
    one above it.
    """

    c_spec: ParamSpec
    log10_fpl_spec: ParamSpec
    dm_tail_spec: ParamSpec
    tail_taper: str = field(default="logistic", kw_only=True)

    def __post_init__(self):
        if self.tail_taper not in ("logistic", "planck"):
            raise ValueError(
                f"tail_taper must be 'logistic' or 'planck', got {self.tail_taper!r}"
            )

    @property
    def param_specs(self):
        return [
            *super().param_specs,
            self.c_spec,
            self.log10_fpl_spec,
            self.dm_tail_spec,
        ]

    def _tail_taper(self, m, m_bh_max, dm_tail):
        """Smooth turn-on ending at M_BH,max.

        ``"logistic"`` (default) is a logistic approximation to the paper's
        exponential taper: 0.5 at the window's centre, 0.9975 at M_BH,max
        and about ``exp(6 - 12 (M_BH,max - m) / dm_tail)``, small but never
        zero, below the window (see the class docstring for what that does to the
        product with the power law).  ``"planck"`` (opt-in) is exactly 0
        below ``M_BH,max - dm_tail`` and exactly 1 above ``M_BH,max``.
        """
        width = jnp.maximum(dm_tail, _EPS)
        if self.tail_taper == "planck":
            return sfilter_low(m, m_bh_max - width, width)
        x = (m - (m_bh_max - width)) / width
        # Far below the window exp overflows and the logistic is exactly 0,
        # but its VJP is then 0 * inf = NaN, and the normaliser integrates
        # the whole mass grid, so one such node made every sample's gradient
        # NaN (dm_tail <~ 0.6 at the fiducial).  The overflowing rows take
        # 0 directly, with a finite exponent in the unselected branch; every
        # other row is the same expression, so values are unchanged.
        z = -12.0 * (x - 0.5)
        over = jnp.isinf(jnp.exp(z))
        return jnp.where(over, 0.0, 1.0 / (1.0 + jnp.exp(jnp.where(over, 0.0, z))))

    def _eval_unnorm(self, m, t):
        t_1g = t[:5]
        c, log10_fpl, dm_tail = t[5], t[6], t[7]

        a, b, m_tr, delta_m, sigma = t_1g
        m_bh_max = m_tr + delta_m

        phi_1g = self._eval_1g_unnorm(m, t_1g)

        # Relative height of the tail at M_BH,max.
        phi_peak = self._eval_1g_unnorm(m_bh_max, t_1g)
        fpl = 10.0 ** log10_fpl

        m_safe = jnp.maximum(m, _EPS)
        mbh_safe = jnp.maximum(m_bh_max, _EPS)

        taper = self._tail_taper(m_safe, m_bh_max, dm_tail)
        tail = taper * fpl * phi_peak * (m_safe / mbh_safe) ** (-c)

        valid = (delta_m > 0.0) & (sigma > 0.0) & (m_bh_max > 0.0)
        return jnp.where(valid, phi_1g + tail, 0.0)


@dataclass
class GolombSymmetricMassPopulationModel:
    r"""Exact Golomb-style symmetric component-mass population.

    This class follows the public PopulationModel interface:

        param_specs
        prior_bounds()
        log_p_pop(m1, q, z, chieff, theta)

    but does not use MixtureModel, because Golomb's mass model is coupled:

        dN / dm1 dm2 ∝ (m1 + m2)^beta phi(m1) phi(m2).

    Since your likelihood evaluates in (m1, q), this class includes the
    Jacobian m2 = q m1, dm2 = m1 dq:

        p(m1, q) ∝ m1 (m1 + q m1)^beta phi(m1) phi(q m1).

    The 2D normalisation over (m1, q) is computed on the same cached grids.
    """

    mass_component: MassComponent
    spin_component: SpinModel
    beta_spec: ParamSpec
    gamma_spec: ParamSpec

    @property
    def param_specs(self):
        return [
            *self.mass_component.param_specs,
            self.beta_spec,
            *self.spin_component.param_specs,
            self.gamma_spec,
        ]

    @property
    def n_params(self):
        return len(self.param_specs)

    def prior_bounds(self):
        return pack_specs(*self.param_specs)

    def _mass_grid_pdf(self, theta_m):
        """Evaluate the normalised one-body mass pdf on the mass grid once."""
        m_grid = get_mass_grid()
        phi_unnorm = self.mass_component._eval_unnorm(m_grid, theta_m)
        norm = jnp.trapezoid(phi_unnorm, m_grid)
        phi = phi_unnorm / jnp.where(norm > 0.0, norm, 1.0)
        phi = jnp.where(norm > 0.0, phi, 0.0)
        return m_grid, phi

    def _interp_mass_pdf(self, m, m_grid, phi_grid):
        return jnp.interp(m, m_grid, phi_grid, left=0.0, right=0.0)

    def _mass_pair_norm(self, theta_m, beta):
        """Normalise p(m1, q) over the configured mass and q grids."""
        m_grid, phi_grid = self._mass_grid_pdf(theta_m)
        q_grid = get_q_grid()

        m1 = m_grid[:, None]
        q = q_grid[None, :]
        m2 = m1 * q

        phi1 = phi_grid[:, None]
        phi2 = self._interp_mass_pdf(jnp.ravel(m2), m_grid, phi_grid)
        phi2 = jnp.reshape(phi2, jnp.shape(m2))

        mtot = m1 + m2

        # Density in dm1 dq, hence the Jacobian factor m1.
        raw = m1 * phi1 * phi2 * mtot**beta
        raw = jnp.where((q > 0.0) & (q <= 1.0) & (m2 > 0.0), raw, 0.0)

        norm_q = jnp.trapezoid(raw, q_grid, axis=1)
        norm = jnp.trapezoid(norm_q, m_grid)
        return norm

    def _mass_pair_pdf(self, m1, q, theta_m, beta):
        m2 = q * m1
        m_grid, phi_grid = self._mass_grid_pdf(theta_m)

        phi1 = self._interp_mass_pdf(m1, m_grid, phi_grid)
        phi2 = self._interp_mass_pdf(m2, m_grid, phi_grid)

        mtot = m1 + m2
        raw = m1 * phi1 * phi2 * mtot**beta
        raw = jnp.where((q > 0.0) & (q <= 1.0) & (m2 > 0.0), raw, 0.0)

        norm = self._mass_pair_norm(theta_m, beta)
        return raw / jnp.where(norm > 0.0, norm, 1.0)

    def log_p_pop(self, m1, q, z, chieff, theta):
        n_m = self.mass_component.n_params
        n_s = self.spin_component.n_params

        theta_m = theta[:n_m]
        beta = theta[n_m]
        theta_s = theta[n_m + 1 : n_m + 1 + n_s]
        gamma = theta[-1]

        p_mq = self._mass_pair_pdf(m1, q, theta_m, beta)

        spin_norm = self.spin_component._norm(theta_s)
        p_spin = self.spin_component(chieff, theta_s, norm=spin_norm)

        p = p_mq * p_spin
        log_p = jnp.where(p > 0.0, jnp.log(jnp.maximum(p, jnp.finfo(p.dtype).tiny)), -jnp.inf)

        # Keep your current redshift convention:
        # p(z) ∝ (1 + z)^(gamma - 1).
        return log_p + (gamma - 1.0) * jnp.log1p(z)


@component("pl_pairing", kind="pairing", params=(
    ParamBlueprint("beta", r"\beta", BETA, 1.0),
))
@dataclass
class PowerLawPairing(PairingModel):
    """Mass-ratio pairing model proportional to ``q**beta``.

    The model is evaluated conditional on a primary mass ``m1``.  It suppresses
    samples whose secondary mass ``m2 = q * m1`` lies below ``m_min`` using the
    same low-mass smoothing convention as the primary-mass models, then returns
    zero for samples that remain outside the allowed domain.
    """

    beta_spec: ParamSpec

    @property
    def param_specs(self):
        """Return the single ``beta`` parameter spec."""
        return [self.beta_spec]

    def _plateau_integral(self, m1, q_lo, m_min, dm_min, t):
        """The kernel above ``m_min + dm_min`` is a bare ``q**beta``.

        ``sfilter_low`` returns a literal 1.0 at and above the shoulder and the
        ``m2 < m_min`` cut cannot fire there, so ``_eval_unnorm`` restricted to
        the plateau panel IS ``q**beta`` -- verified bitwise over 4000 prior
        draws x 16 panel nodes, worst relative deviation exactly 0.0.
        """
        del m1, m_min, dm_min
        return _powerlaw_plateau_integral(q_lo, t[0])

    def _scale_bound(self, m1, q_cut, m_min, dm_min, theta):
        """``max(q_cut**beta, 1) * p_unnorm(1 | m1)``; see :func:`_powerlaw_taper_scale_bound`."""
        return _powerlaw_taper_scale_bound(self, m1, q_cut, m_min, dm_min, theta)

    def _kernel_power(self, theta):
        """``q**beta`` times the secondary-mass taper on ``(m_min, dm_min)``."""
        return theta[0]

    def _eval_unnorm(self, m1, q, m_min, dm_min, t):
        """Evaluate the unnormalised conditional density ``p(q | m1)``."""
        beta = t[0]
        m2 = q * m1
        # Safe pow: the normalisation q-grid contains q = 0 exactly, where
        # 0**beta = inf for beta < 0; the value is masked below but pow's VJP
        # then yields 0*inf = NaN in d/dbeta for EVERY beta < 0 (prior floor
        # is -2), silently walling NUTS out of beta <= 0. Same double-where
        # idiom as GWTC5FiducialBPL2PeaksPairing above.
        safe_q = jnp.where(q > 0.0, q, 1.0)
        p = jnp.where(q > 0.0, safe_q**beta, 0.0)
        p = sfilter_low(m2, m_min, dm_min) * p
        return jnp.where(m2 < m_min, 0.0, p)


@dataclass
class GaussianPairing(PairingModel):
    """Gaussian mass-ratio pairing model.

    Parameters ``mu_q`` and ``sigma_q`` define a Gaussian in mass ratio ``q``.
    The low-secondary-mass smoothing and hard domain behavior match
    :class:`PowerLawPairing`.
    """

    mu_q_spec: ParamSpec
    sigma_q_spec: ParamSpec

    @property
    def param_specs(self):
        """Return ``mu_q`` and ``sigma_q`` parameter specs."""
        return [self.mu_q_spec, self.sigma_q_spec]

    #: Half-width, in units of ``sigma_q``, of the panel this model puts around
    #: ``mu_q``.  5 sigma leaves 5.7e-7 of the Gaussian's mass outside that panel
    #: -- and the neighbouring panels integrate that tail anyway, they just do it
    #: less accurately.
    _PANEL_SIGMA_SPAN = 5.0

    def _panel_edges(self, m1, m_min, dm_min, theta):
        r"""Split the q-support at ``mu_q -/+ 5 sigma_q`` as well.

        Unlike both production pairings, this kernel has a FEATURE -- a Gaussian
        of width ``sigma_q`` -- that can be far narrower than the panel above the
        taper shoulder, and Gauss-Legendre cannot see a feature it straddles no
        nodes of.  Measured against a Gauss-Kronrod reference (scipy.quad,
        epsrel 1e-13, broken at the panel edges), worst |Delta log p| over nine
        (mu_q, sigma_q, m_min, dm_min, m1) corners with sigma_q from 0.001 to
        0.5: 2.7e+01 nats with the base class's two panels, 6.7e-7 with these
        edges declared.  At the single corner the review flagged
        (mu_q = 0.5, sigma_q = 0.02, m_min = 5, dm_min = 3, m1 = 60) it is
        2.7e-1 -> 9.8e-8, and 5.5e-1 -> 9.8e-8 at dm_min = 0.05.  Wide kernels
        are unaffected: at the ``sigma_q = 0.2`` the test suite exercises, both
        rules are already at 4e-13.

        5 sigma is the measured optimum of the span, not a round number: the
        same corner sweep gives 2.7e-3 (3 sigma), 6.3e-5 (4), 6.7e-7 (5),
        4.9e-6 (6), 7.2e-4 (8) -- too narrow truncates the core into the outer
        panels, too wide stops resolving it inside the central one.

        The edges are clipped and sorted by :meth:`PairingModel._panel_nodes`,
        so a ``mu_q`` below the shoulder or above 1 costs a zero-width panel,
        not a wrong answer.
        """
        del m1, m_min, dm_min
        mu, sig = theta[0], theta[1]
        half = self._PANEL_SIGMA_SPAN * sig
        return (mu - half, mu + half)

    def _eval_unnorm(self, m1, q, m_min, dm_min, t):
        """Evaluate the unnormalised conditional density ``p(q | m1)``."""
        mu, sig = t[0], t[1]
        m2 = q * m1
        p = jnp.exp(-0.5 * ((q - mu) / sig) ** 2)
        p = sfilter_low(m2, m_min, dm_min) * p
        return jnp.where(m2 < m_min, 0.0, p)


@component("spin", kind="spin", params=(
    ParamBlueprint("mu_chi", r"\mu_\chi", CHI_MU, 0.0),
    ParamBlueprint("sigma_chi", r"\sigma_\chi", CHI_SIGMA, 0.1),
))
@dataclass
class TruncatedGaussianSpin(SpinModel):
    """Gaussian effective-spin distribution truncated to ``[-1, 1]``.

    The component uses parameters ``mu_chi`` and ``sigma_chi``.  It returns zero
    outside the physically allowed effective-spin range and is normalised over
    the shared spin grid by :class:`SpinModel`.
    """

    mu_chi_spec: ParamSpec
    sigma_chi_spec: ParamSpec

    @property
    def param_specs(self):
        """Return ``mu_chi`` and ``sigma_chi`` parameter specs."""
        return [self.mu_chi_spec, self.sigma_chi_spec]

    def _eval_unnorm(self, chieff, t):
        """Evaluate the unnormalised truncated Gaussian in effective spin."""
        mu, sig = t[0], t[1]
        p = jnp.exp(-0.5 * ((chieff - mu) / sig) ** 2)
        return jnp.where((chieff >= -1.0) & (chieff <= 1.0), p, 0.0)
