"""Evaluation settings of the dark-siren catalog terms.

``kernel_layout`` and ``missing_density`` change how the terms are laid out
in memory rather than what they compute.  ``kernel_window`` and ``sigma_eff_floor``
change actual values. 

``kernel_layout``
    ``"galaxy_list"`` evaluates each galaxy's 24-node kernel normaliser
    ``Z_i`` on the flat list of real galaxies in chunks and scatters the
    result into the padded layout the per-sample evaluator reads (see
    :func:`darksirens.catalog.redshift.with_galaxy_index`).  ``"padded"``
    evaluates ``Z_i`` on the padded ``(N_rows, N_max)`` catalog, padding
    slots included.  

``missing_density``
    ``"grid"`` materializes the per-row completeness ``C(z)`` and
    missing-host density ``dN_miss(z)`` on the full ``(N_rows, 1000)``
    redshift grid on every proposal.  ``"gather"`` keeps only their
    row-by-redshift factors and evaluates ``dN_miss`` at the two grid nodes
    each sample interpolates between with the same arithmetic (see
    :func:`darksirens.catalog.completeness.gathered_completion_curves`). 
    ``"auto"`` gathers wherever ``"gather"`` would and keeps the grid where 
    it refuses.

``kernel_window``
    ``None`` (``"off"``) sums each GW sample's catalog kernel over every
    galaxy of its sky row.  A tolerance ``eps`` in ``(0, 1)`` sums it over a
    fixed-length window of the row's redshift-sorted galaxies around the
    sample redshift, sized at bind time so that the part left out is at most
    ``eps`` times the row's largest single-galaxy peak term at every redshift
    (see :func:`darksirens.catalog.redshift.kernel_window` for the bound and
    its proof).  ``bind_analysis`` attaches the window to an incomplete- or
    complete-catalog binding's catalog view, and to each compact view of a
    field-weighted analysis, sized at the fixed ``sigma_kde`` or, when it is
    sampled, at its prior's upper edge.  ``"auto"`` is the tolerance 
    :data:`KERNEL_WINDOW_AUTO_TOLERANCE` on every view it can serve and no 
    window on a view it cannot (:func:`darksirens.catalog.redshift.kernel_window_applies`: 
    unsorted rows, non-finite real-galaxy redshifts, a non-finite ``sigma_kde``
    bound); the marked host kernel drops a window attached under ``"auto"``.
    A caller that builds its own catalog view attaches a window with
    :func:`darksirens.catalog.redshift.with_kernel_window`.

``sigma_eff_floor``
    The lower bound on each galaxy's kernel width. A smaller floor resolves 
    catalogs with very small redshift errors more sharply.

Configure with :func:`configure_catalog_evaluation` or the environment
variables ``DARKSIRENS_CATALOG_KERNEL_LAYOUT``,
``DARKSIRENS_CATALOG_MISSING_DENSITY``, ``DARKSIRENS_CATALOG_KERNEL_WINDOW``
and ``DARKSIRENS_CATALOG_SIGMA_EFF_FLOOR`` (read at import).  The settings
are read when a likelihood is bound or traced, so set them before binding.
The module-level jitted helpers
(``log_catalog_prior``/``log_catalog_prior_vmap``) keep the floor of their
first trace in the process.

Fingerprint (:func:`darksirens.inference.run_fingerprint.core_numerics_semantic`):
the historical values are left out and every other value is recorded as set
(``kernel_window`` as the tolerance a catalog binding was actually bound
with, when a binding is given).  A fingerprint made before 2026-10-02
therefore still matches when the historical values are set explicitly, and
resuming an older checkpoint under the new defaults is refused as a settings
change: set ``kernel_layout="padded"``, ``missing_density="grid"`` and
``kernel_window="off"`` (with the population setting
``pairing_norm="per_sample"``) to resume it.  A checkpoint written before
2026-10-01 also needs the population setting ``pairing_scale="node_max"``
(env ``DARKSIRENS_GW_PAIRING_SCALE=node_max``), whose default became
``"analytic"`` that day.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, replace

#: Layouts of the per-galaxy kernel normaliser.
KERNEL_LAYOUTS = ("padded", "galaxy_list")

#: Evaluations of the missing-host density.
MISSING_DENSITY_MODES = ("grid", "gather", "auto")

#: The tolerance ``kernel_window="auto"`` sizes the window for.
KERNEL_WINDOW_AUTO_TOLERANCE = 1.0e-10

#: The defaults (since 2026-10-02).
DEFAULTS = {
    "kernel_layout": "galaxy_list",
    "missing_density": "auto",
    "kernel_window": "auto",
    "sigma_eff_floor": 1.0e-4,
}
#: The historical values (the defaults before 2026-10-02), which reproduce a
#: run made before the change bit for bit.  The fingerprint leaves them out.
HISTORICAL_DEFAULTS = {
    "kernel_layout": "padded",
    "missing_density": "grid",
    "kernel_window": None,
    "sigma_eff_floor": 1.0e-4,
}
_ENV = {
    "kernel_layout": "DARKSIRENS_CATALOG_KERNEL_LAYOUT",
    "missing_density": "DARKSIRENS_CATALOG_MISSING_DENSITY",
    "kernel_window": "DARKSIRENS_CATALOG_KERNEL_WINDOW",
    "sigma_eff_floor": "DARKSIRENS_CATALOG_SIGMA_EFF_FLOOR",
}
_CHOICES = {"kernel_layout": KERNEL_LAYOUTS, "missing_density": MISSING_DENSITY_MODES}


def _kernel_window_tolerance(value):
    """``None`` (``None``/``"off"``), ``"auto"``, or the tolerance as a float in (0, 1)."""

    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "off")):
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    message = (
        f"kernel_window must be 'auto', 'off' or a tolerance in (0, 1), got {value!r} "
        f"(env {_ENV['kernel_window']})"
    )
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        eps = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not (math.isfinite(eps) and 0.0 < eps < 1.0):
        raise ValueError(message)
    return eps


def _sigma_eff_floor(value):
    """Return the kernel-width floor as a finite float > 0."""

    message = (
        f"sigma_eff_floor must be a finite number > 0, got {value!r} "
        f"(env {_ENV['sigma_eff_floor']})"
    )
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        floor = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not (math.isfinite(floor) and floor > 0.0):
        raise ValueError(message)
    return floor


@dataclass(frozen=True)
class CatalogEvaluationSettings:
    """Evaluation of the incomplete-catalog terms (see the module docstring)."""

    kernel_layout: str = os.environ.get(_ENV["kernel_layout"], DEFAULTS["kernel_layout"])
    missing_density: str = os.environ.get(
        _ENV["missing_density"], DEFAULTS["missing_density"]
    )
    kernel_window: float | str | None = os.environ.get(
        _ENV["kernel_window"], DEFAULTS["kernel_window"]
    )
    sigma_eff_floor: float = os.environ.get(
        _ENV["sigma_eff_floor"], DEFAULTS["sigma_eff_floor"]
    )

    def __post_init__(self):
        for name, choices in _CHOICES.items():
            value = getattr(self, name)
            if value not in choices:
                raise ValueError(
                    f"{name} must be one of {choices}, got {value!r} (env {_ENV[name]})"
                )
        object.__setattr__(
            self, "kernel_window", _kernel_window_tolerance(self.kernel_window)
        )
        object.__setattr__(
            self, "sigma_eff_floor", _sigma_eff_floor(self.sigma_eff_floor)
        )

    def to_dict(self) -> dict:
        """Every setting not at its historical value (the fingerprint entry).

        Empty at the historical values, so a fingerprint made before
        2026-10-02 still matches when they are set; the defaults are recorded.
        """

        return {
            name: value
            for name, value in asdict(self).items()
            if value != HISTORICAL_DEFAULTS[name]
        }

    def gathers_missing_density(self, *, applicable: bool = True) -> bool:
        """Whether the missing-host density is gathered.

        True for ``"gather"``, and for ``"auto"`` when ``applicable``.  A
        caller passes ``applicable=False`` for a case ``"gather"`` cannot
        serve, after refusing it for an explicit ``"gather"``.
        """

        if self.missing_density == "gather":
            return True
        return self.missing_density == "auto" and applicable

    def kernel_window_tolerance(self) -> float | None:
        """The tolerance a window is sized for (``"auto"``: the auto tolerance), or ``None``."""

        if self.kernel_window == "auto":
            return KERNEL_WINDOW_AUTO_TOLERANCE
        return self.kernel_window

    def kernel_window_strict(self) -> bool:
        """Whether a view the window cannot serve is refused (an explicit tolerance)."""

        return self.kernel_window not in (None, "auto")


_SETTINGS = CatalogEvaluationSettings()


def catalog_evaluation_settings() -> CatalogEvaluationSettings:
    """Return the active catalog evaluation settings."""

    return _SETTINGS


def configure_catalog_evaluation(
    *,
    kernel_layout: str | None = None,
    missing_density: str | None = None,
    kernel_window: float | str | None = None,
    sigma_eff_floor: float | None = None,
) -> CatalogEvaluationSettings:
    """Update the catalog evaluation settings and return them.

    Omitting an argument (``None``) leaves that setting unchanged;
    ``kernel_window="off"`` turns the kernel window off and
    ``kernel_window="auto"`` restores the default.  The historical program
    (the default before 2026-10-02) is ``kernel_layout="padded",
    missing_density="grid", kernel_window="off"``.  Configure before
    binding or tracing a likelihood: a jitted likelihood keeps the layout it
    was traced with, and a binding keeps the window it was bound with.
    ``sigma_eff_floor`` changes values (see the module docstring).
    """

    global _SETTINGS

    updates = {
        key: value
        for key, value in {
            "kernel_layout": kernel_layout,
            "missing_density": missing_density,
            "kernel_window": kernel_window,
            "sigma_eff_floor": sigma_eff_floor,
        }.items()
        if value is not None
    }
    if updates:
        _SETTINGS = replace(_SETTINGS, **updates)
    return _SETTINGS


__all__ = [
    "CatalogEvaluationSettings",
    "DEFAULTS",
    "HISTORICAL_DEFAULTS",
    "KERNEL_LAYOUTS",
    "KERNEL_WINDOW_AUTO_TOLERANCE",
    "MISSING_DENSITY_MODES",
    "catalog_evaluation_settings",
    "configure_catalog_evaluation",
]
