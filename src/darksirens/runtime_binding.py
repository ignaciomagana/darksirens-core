"""Bind public analysis declarations to fixed-theta core likelihood runtime state.

This module is deliberately execution-adjacent but sampler-free. It consumes
already validated standardized stores and returns one callable over the public
parameter-plan coordinates.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from darksirens._binding_depth import BINDING_DEPTH
from darksirens.analysis import (
    Analysis,
    BrightRedshift,
    CompleteCatalogRedshift,
    FieldCatalogMixtureRedshift,
    IncompleteCatalogRedshift,
    SpectralRedshift,
    catalog_kernel_pins_active,
    catalog_label_suffix,
    kernel_pin_applies,
    selection_nz_record,
    selection_nz_z_max,
)
from darksirens.catalog.compact import compact_pe_selection_catalog
from darksirens.catalog.completeness import (
    build_observed_density_cache,
    build_pooled_count_ratio_cache,
)
from darksirens.catalog.geometry import ang2pix_ring
from darksirens.catalog.host_draws import build_host_draws
from darksirens.catalog.redshift import (
    _ZMAX,
    PinnedCatalogKernel,
    build_pinned_catalog_kernel,
    check_kernels_below_zero,
    check_pinned_catalog_kernel,
    kernel_window_applies,
    with_galaxy_index,
    with_kernel_window,
)
from darksirens.catalog.settings import catalog_evaluation_settings
from darksirens.catalog.types import (
    CatalogMixtureParameters,
    CatalogParameters,
    GalaxyCatalog,
    check_survey_depth,
    physical_n0,
)
from darksirens.cosmology.distances import threads_distance_table
from darksirens.cosmology.parameters import CosmologyParameters
from darksirens.gw.runtime import make_gw_event, require_unit_directions
from darksirens.gw.samples import (
    require_matching_contract,
    require_selection_sky,
    warn_pair_cosmology,
)
from darksirens.gw.store import COMPONENT_SPIN_DATASETS, SKY_DATASETS
from darksirens.gw.types import GWEvent, GWStore, SelectionStore
from darksirens.likelihood.hierarchical import (
    bright_siren_log_likelihood,
    complete_catalog_siren_log_likelihood,
    dark_siren_log_likelihood,
    spectral_siren_log_likelihood,
)
from darksirens.likelihood.host_sum import HostSum
from darksirens.population import ensure_pairing_grid_covers, get_model
from darksirens.selection.catalog_nz import (
    CatalogNz,
    catalog_nz_density,
    tabulated_nz_density,
)
from darksirens.selection.gw import (
    DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    DEFAULT_SELECTION_MC_CORRECTION,
    check_selection_mc_correction,
)
from darksirens.selection.log_mu_table import (
    MAX_RECOMMENDED_AXES,
    LogMuTable,
    check_axes_cover_sampled,
    check_inside_table,
    load_log_mu_table,
    log_mu_table_arrays,
    log_mu_table_settings,
    make_plan_log_mu_fn,
    prior_escapes,
    settings_differences,
)

_CHIEFF_FIT_COLUMNS = ("m1det", "q", "dL", "chieff")
_COMPONENT_FIT_COLUMNS = ("m1det", "q", "dL") + tuple(COMPONENT_SPIN_DATASETS)
_SPIN_COLUMNS = frozenset(("chieff", "chip") + tuple(COMPONENT_SPIN_DATASETS))
_COSMOLOGY_ORDER = ("H0", "Om0", "w0", "wa")


def required_fit_columns(analysis: Analysis) -> tuple[str, ...]:
    pop = analysis.population
    model = get_model(
        pop.model_name,
        shared_beta=pop.shared_beta,
        shared_spin=pop.shared_spin,
        shared_gamma=pop.shared_gamma,
    )
    components = []
    if hasattr(model, "spin_component"):
        components.append(model.spin_component)
    mixture = getattr(model, "mixture", None)
    if mixture is not None:
        components.extend(getattr(mixture, "spin_components", ()))
    component_basis = any(
        getattr(component, "consumes_spin_block", False)
        for component in components
    )
    return _COMPONENT_FIT_COLUMNS if component_basis else _CHIEFF_FIT_COLUMNS


def _require_store_basis(store, required: tuple[str, ...], *, kind: str) -> None:
    fitted = tuple(str(name) for name in store.fit_columns)
    required_spin = tuple(name for name in required if name in _SPIN_COLUMNS)
    fitted_spin = tuple(name for name in fitted if name in _SPIN_COLUMNS)
    if set(required_spin) != set(fitted_spin):
        raise RuntimeError(
            f"{kind} store {store.path!r} has fitted spin coordinates "
            f"{list(fitted_spin)}, but the selected population requires "
            f"{list(required_spin)}. Reload/re-export the standardized store "
            "in a spin basis matching the fitted population."
        )


def _spin_block(store, required: tuple[str, ...]):
    if "a1" not in required:
        return None
    missing = [name for name in COMPONENT_SPIN_DATASETS if name not in store.columns]
    if missing:
        raise RuntimeError(
            f"store {store.path!r} declares a component-spin fit but is missing "
            f"runtime column(s) {missing}"
        )
    return np.column_stack(
        [np.asarray(store.columns[name]) for name in COMPONENT_SPIN_DATASETS]
    )


def _sky_vectors(columns):
    ra = np.asarray(columns["ra"], dtype=np.float64)
    dec = np.asarray(columns["dec"], dtype=np.float64)
    cos_dec = np.cos(dec)
    return cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)


def _pixel_ids(unique_pixels, nside: int | None = None):
    """Global HEALPix ids as int32, or as int64 where an id may not fit.

    A RING id reaches ``12 nside^2 - 1``, above the int32 range from
    ``nside = 13378``: such ids (or, given ``nside``, any id of that sky) are
    kept in int64, so the bright sky gate compares the real id with the
    counterpart's. Every smaller sky keeps the int32 ids, and its program.
    """
    ids = np.asarray(unique_pixels, dtype=np.int64)
    limit = np.iinfo(np.int32).max
    wide = (nside is not None and 12 * int(nside) ** 2 - 1 > limit) or (
        ids.size > 0 and int(ids.max()) > limit
    )
    return jnp.asarray(ids, dtype=jnp.int64 if wide else jnp.int32)


def _jax_catalog(catalog: GalaxyCatalog, *, nside: int | None = None) -> GalaxyCatalog:
    return GalaxyCatalog(
        apix=jnp.asarray(catalog.apix),
        zgals=jnp.asarray(catalog.zgals),
        dzgals=jnp.asarray(catalog.dzgals),
        wgals=jnp.asarray(catalog.wgals),
        ngals=jnp.asarray(catalog.ngals, dtype=jnp.int32),
        unique_pixels=(
            None
            if catalog.unique_pixels is None
            else _pixel_ids(catalog.unique_pixels, nside)
        ),
        galaxy_index=(
            None
            if getattr(catalog, "galaxy_index", None) is None
            else catalog.galaxy_index._replace(
                flat=jnp.asarray(catalog.galaxy_index.flat)
            )
        ),
    )


def _bright_pixel_view(nside: int, global_pe):
    """Build the zero-galaxy compact row map read by the bright sky gate.

    Bright-siren redshift evaluation reads only ``unique_pixels[row]`` from the
    catalog object; galaxy redshift/count leaves are scientifically inert. A
    zero-galaxy view therefore carries exactly the required global-pixel map
    without constructing a fake survey population.
    """
    unique_pixels, sample_to_row = np.unique(
        np.asarray(global_pe, dtype=np.int64), return_inverse=True
    )
    n_rows = int(unique_pixels.size)
    empty = np.zeros((n_rows, 1), dtype=np.float64)
    catalog = GalaxyCatalog(
        apix=np.pi / (3.0 * float(nside) ** 2),
        zgals=empty,
        dzgals=empty.copy(),
        wgals=empty.copy(),
        ngals=np.zeros(n_rows, dtype=np.int32),
        unique_pixels=unique_pixels,
    )
    # The counterpart's own pixel may be above the int32 range even when no
    # PE sample's is, so the id width follows the sky's.
    return _jax_catalog(catalog, nside=nside), np.asarray(sample_to_row, dtype=np.int32)


def _injection_sky_use(analysis: Analysis) -> str | None:
    """What in ``analysis`` reads the injections' sky positions, or ``None``.

    A catalog analysis places every injection in a catalog pixel, and an
    anisotropic angular model weights it by its direction. A spectral or
    bright-siren analysis with an isotropic angular model reads neither (its
    injections all sit in pixel 0), and neither does a complete-catalog
    analysis with ``selection_redshift_prior="catalog_nz"``.
    """
    redshift = analysis.redshift
    sky_averaged = (
        isinstance(redshift, CompleteCatalogRedshift)
        and redshift.selection_redshift_prior == "catalog_nz"
    )
    if not sky_averaged and not isinstance(redshift, (SpectralRedshift, BrightRedshift)):
        return f"a catalog analysis ({type(redshift).__name__})"
    if analysis.angular_model != "isotropic":
        return f"the angular model {analysis.angular_model!r}"
    return None


def _make_runtime_event(store, pixels, required: tuple[str, ...], *, sky: bool = True) -> GWEvent:
    # sky=False only for a selection store without sky positions, which binds
    # only where nothing reads them: make_gw_event's zeros placeholder.
    if sky:
        # A clear refusal instead of a bare KeyError: 'ra' (a PE store always
        # carries ra and dec, so this never fires for one).
        require_selection_sky(
            store,
            "_make_runtime_event's sky directions (sky=True; pass sky=False only "
            "for a spectral or bright-siren analysis with an isotropic angular "
            "model, which never reads them)",
        )
    nx, ny, nz = _sky_vectors(store.columns) if sky else (None, None, None)
    return make_gw_event(
        m1det=store.columns["m1det"],
        m2det=store.columns["m2det"],
        dL=store.columns["dL"],
        chieff=store.columns["chieff"],
        prior_wt=store.prior_wt,
        pixels=pixels,
        nx=nx,
        ny=ny,
        nz=nz,
        spin=_spin_block(store, required),
    )


class DecodedParameters(NamedTuple):
    """The physical parameters one coordinate vector stands for.

    Returned by :func:`decode_parameters` (``ds.decode_parameters``). These are
    the values the bound likelihood evaluates at that coordinate: the bound
    likelihood decodes through the same function, operation for operation.

    ``cosmology``
        A :class:`~darksirens.cosmology.parameters.CosmologyParameters`
        ``(H0, Om0, w0, wa)``: sampled entries are elements of ``theta``, fixed
        ones the plan's Python floats (``ParameterPlan.fixed_cosmology``).
    ``population``
        The full population vector, one entry per
        ``ParameterPlan.population_labels`` in that order, fixed entries
        included (``Population(fixed=...)``). With per-catalog population
        blocks it is catalog 1's (see ``catalog.populations``).
    ``catalog``
        For a catalog analysis, the
        :class:`~darksirens.catalog.types.CatalogParameters` ``(n0, delta,
        sigma_kde, z_depth)``: ``n0`` is the physical density in Mpc^-3
        (``10**log10n0``, times ``(H0 / 100)**3`` under
        ``model(..., n0_units="h_scaled")``; ``1.0`` for
        ``completeness="complete"``, which has no ``log10n0``), a parameter
        fixed with ``model(..., fixed_survey={...})`` enters as a 0-d float64
        array, and ``z_depth`` is the catalog's survey depth (a
        Python float or ``None``, never traced). ``selection`` is ``None``,
        or for ``completeness="selection"`` the analysis's runtime selection
        model with every nuisance sampled through ``survey_priors`` replaced
        by its entry of ``theta``. ``None`` for spectral and bright sirens.
        For a field-weighted analysis (``catalog_sky_weighting="field"``) a
        :class:`~darksirens.catalog.types.CatalogMixtureParameters`: one
        ``CatalogParameters`` per catalog (its suffixed labels, its store's
        ``z_depth``), the ``(K,)`` log mixture weights of the sticks
        ``fcat_2 .. fcat_K`` and ``populations``: ``None``, or with
        ``model(..., per_catalog_population=...)`` one full population vector
        per catalog, catalog 1's being ``population`` and catalog ``k``'s
        reading its ``"<label>_c{k}"`` coordinates and, elementwise, catalog
        1's values for every other entry.
    ``angular``
        The angular-model coordinates (``ParameterPlan.angular_labels``), a
        slice of ``theta``; empty for the isotropic model.

    The record is an immutable named tuple, so it is a JAX pytree and unpacks
    as ``cosmology, population, catalog, angular = ...``.
    """

    cosmology: CosmologyParameters
    population: Any
    catalog: CatalogParameters | None
    angular: Any


def _float64_theta(theta):
    """``theta`` as a float64 array; a complex or boolean ``theta`` raises ``TypeError``.

    The fixed values of the plan enter as 0-d arrays of ``theta``'s dtype, so
    an integer ``theta`` (an H0 grid from ``np.arange``) would truncate them
    and a float32 one round them, which under a kernel pin makes every call
    ``-inf``. A float64 ``theta`` is returned as it is, so its program is
    unchanged.
    """
    theta = jnp.asarray(theta)
    if theta.dtype == jnp.bool_ or not (
        jnp.issubdtype(theta.dtype, jnp.floating) or jnp.issubdtype(theta.dtype, jnp.integer)
    ):
        raise TypeError(f"theta must hold real numbers, got dtype {theta.dtype}")
    if theta.dtype != jnp.float64:
        theta = theta.astype(jnp.float64)
    return theta


def _decode_theta(analysis: Analysis, theta, *, z_depth: float | None) -> DecodedParameters:
    """The one decoder: the bound likelihood and :func:`decode_parameters` both call it."""
    plan = analysis.parameters
    theta = _float64_theta(theta)
    if theta.ndim != 1 or int(theta.shape[0]) != len(plan.labels):
        raise ValueError(
            f"theta must have shape ({len(plan.labels)},), got {tuple(theta.shape)}"
        )

    free = {label: theta[i] for i, label in enumerate(plan.labels)}
    fixed_cosmo = dict(plan.fixed_cosmology)
    cosmology = CosmologyParameters(
        *[
            free[name] if name in free else fixed_cosmo[name]
            for name in _COSMOLOGY_ORDER
        ]
    )

    # Fixed values are Python floats of the plan: inside the bound jit they
    # are trace-time constants, never sampled coordinates. Each enters as a
    # 0-d array of theta's dtype (float64, above), the type a sampled
    # coordinate has, so the decoded values and every later operation match
    # the all-sampled decode.
    start = plan.n_cosmology
    if plan.fixed_population is not None:
        population = jnp.asarray(plan.fixed_population)
    elif plan.fixed_population_values:
        fixed_pop = dict(plan.fixed_population_values)
        sampled = iter(range(start, start + plan.n_population))
        population = jnp.stack([
            jnp.asarray(fixed_pop[label], dtype=theta.dtype)
            if label in fixed_pop
            else theta[next(sampled)]
            for label in plan.population_labels
        ])
    else:
        population = theta[start : start + plan.n_population]

    catalog_params = None
    if isinstance(analysis.redshift, FieldCatalogMixtureRedshift):
        catalog_params = _decode_mixture(analysis, theta, free, cosmology.H0)
        if plan.catalog_population:
            catalog_params = catalog_params._replace(
                populations=_decode_catalog_populations(analysis, population, free)
            )
    elif isinstance(analysis.redshift, (IncompleteCatalogRedshift, CompleteCatalogRedshift)):
        fixed_survey = dict(plan.fixed_survey)

        def survey(name):
            if name in fixed_survey:
                return jnp.asarray(fixed_survey[name], dtype=theta.dtype)
            return free[name]

        if isinstance(analysis.redshift, IncompleteCatalogRedshift):
            n0 = physical_n0(
                survey("log10n0"), cosmology.H0, analysis.redshift.n0_units
            )
        else:
            n0 = 1.0
        catalog_params = CatalogParameters(
            n0=n0,
            delta=survey("delta"),
            sigma_kde=survey("sigma_kde"),
            z_depth=z_depth,
        )
        selection = getattr(analysis.redshift, "selection", None)
        if selection is not None:
            # completeness="selection": the selection model with its sampled
            # nuisances (survey_priors) in place; the rest are its own values.
            catalog_params = catalog_params._replace(
                selection=_decode_selection_model(selection, free)
            )

    angular_start = (
        plan.n_cosmology + plan.n_population + plan.n_catalog + plan.n_catalog_population
    )
    angular = theta[angular_start : angular_start + plan.n_angular]
    return DecodedParameters(cosmology, population, catalog_params, angular)


def _decode_mixture(analysis, theta, free, H0) -> CatalogMixtureParameters:
    """Each catalog's parameters (its suffixed labels) and the mixture's log weights."""
    from darksirens.catalog.mixture import stick_breaking_log_weights

    redshift = analysis.redshift
    fixed_survey = dict(analysis.parameters.fixed_survey)

    def value(label):
        if label in fixed_survey:
            return jnp.asarray(fixed_survey[label], dtype=theta.dtype)
        return free[label]

    components = []
    for k, (component, completeness) in enumerate(
        zip(redshift.components, redshift.catalog_completeness)
    ):
        suffix = catalog_label_suffix(k)
        components.append(
            CatalogParameters(
                # A complete catalog has no log10n0 (the conditional complete
                # catalog's decode: n0 = 1, never read).
                n0=(
                    1.0
                    if completeness == "complete"
                    else physical_n0(value("log10n0" + suffix), H0, redshift.n0_units)
                ),
                delta=value("delta" + suffix),
                sigma_kde=value("sigma_kde" + suffix),
                z_depth=component.catalog.z_depth,
                selection=(
                    None
                    if component.selection is None
                    else _decode_selection_model(component.selection, free, suffix)
                ),
            )
        )
    n = redshift.n_catalogs
    if n == 1:
        log_weights = jnp.zeros((1,), dtype=theta.dtype)
    else:
        log_weights = stick_breaking_log_weights(
            jnp.stack([value(f"fcat_{m}") for m in range(2, n + 1)])
        )
    return CatalogMixtureParameters(tuple(components), log_weights)


def _decode_catalog_populations(analysis, population, free) -> tuple:
    """One population vector per catalog of ``per_catalog_population``.

    Catalog 1's is ``population`` itself. Catalog ``k``'s takes each label it
    owns from its coordinate ``"<label>_c{k}"`` and every other entry from
    ``population``, elementwise.
    """
    from darksirens.analysis import per_catalog_population_label

    plan = analysis.parameters
    owned = dict(plan.catalog_population)
    out = [population]
    for k in range(2, analysis.redshift.n_catalogs + 1):
        labels = owned.get(k, ())
        if not labels:
            out.append(population)
            continue
        out.append(jnp.stack([
            free[per_catalog_population_label(label, k)] if label in labels else population[i]
            for i, label in enumerate(plan.population_labels)
        ]))
    return tuple(out)


def _decode_selection_model(selection, sampled, suffix=""):
    """``selection`` with every sampled nuisance (``label + suffix``) in place."""
    from darksirens.analysis import SELECTION_NUISANCES, selection_family

    names = [name for name, _, _ in SELECTION_NUISANCES[selection_family(selection)]]
    values = {
        name: sampled[name + suffix] for name in names if name + suffix in sampled
    }
    return selection._replace(**values) if values else selection


def decode_parameters(analysis, theta, *, z_depth=BINDING_DEPTH) -> DecodedParameters:
    """Decode one coordinate vector into the physical parameters the likelihood uses.

    ``analysis`` is the :class:`~darksirens.analysis.Analysis` returned by
    ``ds.model`` or a :class:`BoundAnalysis` from :func:`bind_analysis`.
    ``theta`` holds one value per ``analysis.parameters.labels`` entry, in that
    order (the sampled coordinates; fixed parameters are not in it). The
    result is a :class:`DecodedParameters` record ``(cosmology, population,
    catalog, angular)``, the values the bound likelihood evaluates at
    ``theta``: this is the decoder the bound likelihood itself calls, so the
    arithmetic (fixed values, the ``n0_units`` conversion) is the same,
    operation for operation, and a likelihood that decodes through it inside
    its jitted program compiles to the same program as the bound one.

    ``z_depth`` is the survey depth carried in ``catalog.z_depth``. By default
    it is the one :func:`bind_analysis` uses: the catalog store's ``z_depth``
    for a catalog analysis, the binding's ``z_depth`` for a
    :class:`BoundAnalysis`, and ``None`` for spectral and bright sirens. A
    companion that evaluates against another depth may pass it explicitly
    with an ``Analysis``; it is refused with a ``BoundAnalysis``, which
    already fixes it. It never enters the arithmetic of the other fields.

    Pure JAX on ``theta``: it can be called eagerly or inside ``jax.jit``,
    ``jax.vmap`` and ``jax.grad``. Every field except an h-scaled ``n0`` is a
    copy of an entry of ``theta`` or a fixed value of the plan (or, for
    physical units, ``10**log10n0``), identical in every context. The h-scaled
    ``n0 = 10**log10n0 * (H0 / 100)**3`` is rounded as XLA compiles it: one
    program may evaluate the cube as ``H0**3 * 1e-6`` and another not, so an
    eager, a jitted and a vmapped call can differ in the last bit or two
    (below 1e-15 relative). Inside one program it is the bound likelihood's
    value. A ``theta`` that is not one-dimensional with one entry per label
    raises ``ValueError``. A ``theta`` of integers or of another float dtype
    (float32) is converted to float64 before it is decoded, here and in the
    bound likelihood, so it decodes (and evaluates) as the float64 coordinate
    of the same values; a complex or boolean ``theta`` raises ``TypeError``.
    """
    if isinstance(analysis, BoundAnalysis):
        if z_depth is not BINDING_DEPTH:
            raise TypeError(
                "decode_parameters takes z_depth from the BoundAnalysis; pass "
                "bound.analysis to decode against another depth"
            )
        depth = analysis.z_depth
        analysis = analysis.analysis
    elif isinstance(analysis, Analysis):
        if z_depth is not BINDING_DEPTH and isinstance(
            analysis.redshift, FieldCatalogMixtureRedshift
        ):
            raise ValueError(
                "a field-weighted analysis takes each catalog's z_depth from its "
                "catalog store; decode_parameters does not take z_depth for it"
            )
        if z_depth is not BINDING_DEPTH:
            depth = z_depth
        elif isinstance(
            analysis.redshift, (IncompleteCatalogRedshift, CompleteCatalogRedshift)
        ):
            depth = analysis.catalog.z_depth
        else:
            depth = None
    else:
        raise TypeError(
            "decode_parameters expects the Analysis returned by ds.model or a "
            f"BoundAnalysis, got {type(analysis).__name__}"
        )
    labels = analysis.parameters.labels
    shape = tuple(np.shape(theta))
    if len(shape) != 1 or shape[0] != len(labels):
        raise ValueError(
            f"theta must be one-dimensional with one value per sampled parameter "
            f"(shape ({len(labels)},), in the order of analysis.parameters.labels "
            f"{list(labels)}), got shape {shape}"
        )
    return _decode_theta(analysis, theta, z_depth=depth)


@dataclass(frozen=True)
class BoundAnalysis:
    analysis: Analysis
    gw_pe: GWEvent
    gw_selection: GWEvent
    n_events: int
    nsamp: int
    n_draw: float
    required_fit_columns: tuple[str, ...]
    catalog: GalaxyCatalog | None = None
    observed_density_cache: Any = None
    z_depth: float | None = None
    selection_neff_soft_guard: bool = False
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE
    sel_batch_size: int | None = None
    pe_event_block: int | None = None
    kernel_pin: Any = None
    # Opt-in: per-sample weights in this dtype ("float32"), every reduction in
    # float64. None is the default float64 program (see bind_analysis).
    compute_dtype: str | None = None
    # Data operands of an opt-in catalog model (a mapping of arrays, e.g. the
    # compact rows' coverage fraction of completeness="selection"); None for
    # every other binding, whose call and program are then unchanged.
    model_operands: Any = None
    # The form of the selection Monte-Carlo term (selection_log_correction).
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION
    # Opt-in host-sum PE estimator (likelihood.host_sum.HostSum).
    host_sum: Any = None
    # The host sum's frozen draws, a data operand: (z, log_w, row), each (n_events, n_draw).
    host_draws: Any = None
    # Opt-in tabulated selection integral (selection.log_mu_table.LogMuTable).
    log_mu_table: Any = None
    # The catalog n(z) of selection_redshift_prior="catalog_nz"; None otherwise.
    selection_nz: Any = None
    # model_operands, with the arrays of the log mu table when one is bound.
    _traced_operands: Any = field(init=False, repr=False, compare=False)
    _log_likelihood: Any = field(init=False, repr=False, compare=False)
    # The settings a trace of the likelihood reads, as they were when the
    # binding was made (see _require_trace_settings).
    _trace_settings: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self,
            "selection_neff_soft_guard",
            _soft_guard_flag(self.selection_neff_soft_guard),
        )
        check_selection_mc_correction(self.selection_mc_correction)
        if isinstance(self.analysis.redshift, FieldCatalogMixtureRedshift):
            _require_admissible_mixture_pins(self.analysis, self.model_operands)
        _require_bound_operands(self)
        _require_selection_nz(self)
        if self.kernel_pin is not None:
            _require_admissible_kernel_pin(
                self.analysis, self.catalog, self.kernel_pin, self.z_depth
            )
        if self.compute_dtype is not None:
            object.__setattr__(
                self,
                "compute_dtype",
                _require_compute_dtype_support(
                    self.analysis,
                    self.compute_dtype,
                    spin_block=self.gw_pe.spin is not None,
                ),
            )
        if self.analysis.angular_model != "isotropic":
            # After the dtype check, so a float32 binding gets its own refusal.
            # bind_analysis refuses a selection store without sky positions for
            # an anisotropic model; a binding rebuilt with dataclasses.replace
            # (another analysis, or another binding's selection event) does not
            # pass through it, and would evaluate the model at the zeros
            # placeholder of a store without ra and dec.
            for name in ("gw_pe", "gw_selection"):
                require_unit_directions(
                    getattr(self, name),
                    what=f"this BoundAnalysis's {name}",
                    angular_model=self.analysis.angular_model,
                )
        _require_host_sum(self)
        if self.log_mu_table is not None:
            object.__setattr__(self, "log_mu_table", _require_log_mu_table(self))
        operands = self.model_operands
        if self.log_mu_table is not None:
            operands = {**(operands or {}), "log_mu_table": log_mu_table_arrays(self.log_mu_table)}
        object.__setattr__(self, "_traced_operands", operands)
        _require_column_dtype(self)
        # One jitted evaluation per binding, built here and reused by every
        # call. Evaluated eagerly, each call rebuilt the likelihood's Python
        # closures, and eager ``lax.scan`` traces per body-function object, so
        # an explicit ``sel_batch_size`` or ``pe_event_block`` re-traced and
        # re-compiled the scans on every call and JAX's primitive-dispatch
        # cache kept every new executable. Under one jit they trace once.
        object.__setattr__(self, "_trace_settings", _trace_settings())
        object.__setattr__(self, "_log_likelihood", _jit_log_likelihood(self))

    @property
    def kernel_pin_digest(self) -> str | None:
        """The kernel pin's ``catalog_digest``, or ``None`` without a pin.

        The digest of the catalog and fixed premise the pin was built from
        (:func:`darksirens.catalog.redshift.catalog_kernel_pin_digest`),
        checked against this binding's catalog and plan when the binding is
        made. The plan does not carry the pin, so
        ``parameter_plan_semantic`` does not record it; a caller that
        fingerprints its data can.
        """
        return None if self.kernel_pin is None else self.kernel_pin.catalog_digest

    def __getstate__(self):
        # The jitted closure does not pickle; it is rebuilt on unpickling.
        state = dict(self.__dict__)
        state.pop("_log_likelihood", None)
        state.pop("_diagnostics", None)
        state.pop("_traced_operands", None)
        # Taken again on unpickling, in the process that traces the programs.
        state.pop("_trace_settings", None)
        return state

    def __setstate__(self, state):
        for name, value in state.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    @property
    def labels(self) -> tuple[str, ...]:
        return self.analysis.parameters.labels

    def __call__(self, theta):
        self._require_inside_log_mu_table(theta)
        operands = (
            jnp.asarray(theta),
            self.gw_pe,
            self.gw_selection,
            self.catalog,
            self.observed_density_cache,
        )
        # The kernel pin is a data operand too; without one the call, and so
        # the traced program, is exactly the unpinned one.
        if self.kernel_pin is not None:
            operands += (self.kernel_pin,)
        return self._log_likelihood(*operands, **self._optional_operands())

    def _optional_operands(self) -> dict:
        """Return the keyword data operands of the jitted likelihood that this binding has."""
        optional = {"model_operands": self._traced_operands, "host_draws": self.host_draws}
        return {name: value for name, value in optional.items() if value is not None}

    def _require_inside_log_mu_table(self, theta):
        """Check that a concrete ``theta`` lies inside the bound log mu table.

        Parameters
        ----------
        theta : array_like
            Sampled coordinates. A traced ``theta``, or one whose shape or
            dtype the likelihood refuses itself, is not checked.

        Raises
        ------
        ValueError
            If a coordinate is NaN or outside the table's span.
        """
        if self.log_mu_table is None or isinstance(theta, jax.core.Tracer):
            return
        theta = np.asarray(theta)
        if theta.shape != (len(self.labels),) or theta.dtype.kind not in "fiu":
            return
        check_inside_table(self.log_mu_table, dict(zip(self.labels, theta)))

    def diagnostics(self, theta):
        """The likelihood's pieces at ``theta``, for the guard report.

        Returns the likelihood's diagnostics record (``log_likelihood``,
        ``event_log_evidence``, ``event_mc_variance``, ``log_mu``, ``n_eff``,
        ``selection_log_correction``): the same likelihood function evaluated
        with ``return_diagnostics=True``, in its own jitted program, built on
        the first call. :meth:`__call__` and its program are untouched. Both
        programs are traced under the settings the binding was made with: a
        first trace after ``configure_normalization_grids`` or the
        ``missing_density`` or ``sigma_eff_floor`` of
        ``configure_catalog_evaluation`` changed them raises ``RuntimeError``
        (rebind, or restore them).
        For a one-catalog field analysis (``catalog_sky_weighting="field"``)
        under the hard guard, ``log_mu`` and every ``event_log_evidence`` are
        unnormalised, each offset by ``+log Z_1``, which cancels from the
        likelihood; under the soft guard (``selection_neff_soft_guard=True``)
        the density is ``n_1 / Z_1`` and they are normalised (the frozen
        reference normalises them under either guard).
        """
        return self._diagnostics_at(theta, self.gw_selection)

    def _diagnostics_at(self, theta, gw_selection):
        """:meth:`diagnostics` with another selection operand of the same shapes.

        The same compiled program (the guard report's injection-coverage
        check passes the injections with some marked invalid).
        """
        self._require_inside_log_mu_table(theta)
        fn = self.__dict__.get("_diagnostics")
        if fn is None:
            fn = _jit_log_likelihood_diagnostics(self)
            object.__setattr__(self, "_diagnostics", fn)
        operands = (
            jnp.asarray(theta),
            self.gw_pe,
            gw_selection,
            self.catalog,
            self.observed_density_cache,
        )
        if self.kernel_pin is not None:
            operands += (self.kernel_pin,)
        return fn(*operands, **self._optional_operands())

    def as_pytree_callable(self):
        """This binding's log-likelihood as a pytree callable: data as leaves, not constants.

        Returns a :class:`jax.tree_util.Partial` whose array leaves are the
        operands :meth:`__call__` passes (PE and selection samples, compact
        catalog, observed-density cache, kernel pin) plus the distance table
        and the ambient jit channels (e.g. the smoothing operator), resolved
        once here. Calling it with ``theta`` returns exactly ``self(theta)``.

        A caller that traces the likelihood inside its own program (a sampler
        kernel under ``jax.jit`` or ``vmap``) and receives this object as an
        argument sees the data as arguments of that program. A plain closure
        over ``self`` would instead make every data array a constant of the
        caller's program (compile time and host memory grow with the data).
        The table and channels are snapshots: rebind after changing them.
        Outside the span of a bound ``log_mu_table`` it gives ``-inf``, even at
        a concrete ``theta``, where ``self(theta)`` raises ``ValueError``.
        """
        import jax
        from darksirens.cosmology.distances import _AMBIENT_JIT_CHANNELS, resolve_distance_table

        jitted = self._log_likelihood.jitted
        table = resolve_distance_table(None)
        ambient = tuple(resolve() for resolve, _ in _AMBIENT_JIT_CHANNELS)

        def _evaluate_operands(gw_pe, gw_selection, catalog, observed_density_cache, kernel_pin,
                               distance_table, ambient_extras, model_operands, host_draws, theta):
            args = (jnp.asarray(theta), gw_pe, gw_selection, catalog, observed_density_cache)
            if kernel_pin is not None:
                args += (kernel_pin,)
            extra = {} if model_operands is None else {"model_operands": model_operands}
            # The host sum's draws when the binding has them
            if host_draws is not None:
                extra["host_draws"] = host_draws
            return jitted(
                *args, distance_table=distance_table, _ambient_extras=ambient_extras, **extra
            )

        return jax.tree_util.Partial(
            _evaluate_operands,
            self.gw_pe,
            self.gw_selection,
            self.catalog,
            self.observed_density_cache,
            self.kernel_pin,
            table,
            ambient,
            self._traced_operands,
            self.host_draws,
        )

    def _evaluate(
        self,
        theta,
        gw_pe,
        gw_selection,
        catalog,
        observed_density_cache,
        kernel_pin=None,
        model_operands=None,
        return_diagnostics=False,
        host_draws=None,
    ):
        """Evaluate at ``theta`` with the data operands passed explicitly.

        ``return_diagnostics=True`` (the guard report only) returns the
        likelihood's diagnostics record instead of its value; the default
        call passes the likelihood exactly the keywords it always did.
        """
        # Runs when a program is traced, never per compiled call.
        _require_trace_settings(self)
        cosmology, population, catalog_params, angular = _decode_theta(
            self.analysis, theta, z_depth=self.z_depth
        )
        pop = self.analysis.population
        # Bright sirens take no angular composition and no PE event blocking,
        # so their likelihood signature is a strict subset of the others'.
        bright_common = dict(
            pop_model=pop.model_name,
            shared_beta=pop.shared_beta,
            shared_spin=pop.shared_spin,
            shared_gamma=pop.shared_gamma,
            sel_batch_size=self.sel_batch_size,
            selection_neff_soft_guard=self.selection_neff_soft_guard,
            max_likelihood_variance=self.max_likelihood_variance,
        )
        if self.selection_mc_correction != DEFAULT_SELECTION_MC_CORRECTION:
            # Every likelihood below takes it; the default call is left exactly
            # as it was.
            bright_common["selection_mc_correction"] = self.selection_mc_correction
        ordinary_common = dict(
            **bright_common,
            pe_event_block=self.pe_event_block,
            angular_model=self.analysis.angular_model,
            angular_params=angular,
        )
        if self.compute_dtype is not None:
            # Only spectral, incomplete-catalog and field-weighted bindings
            # without a complete catalog carry one (checked in
            # __post_init__); the default call is left exactly as it was.
            ordinary_common["compute_dtype"] = self.compute_dtype
        ordinary_common.update(dict(self.analysis.parameters.z_horizons))
        if self.log_mu_table is not None:
            plan = self.analysis.parameters
            ordinary_common["tabulated_selection"] = make_plan_log_mu_fn(
                self.log_mu_table, plan.labels, plan.fixed_values(), model_operands["log_mu_table"]
            )(jnp.asarray(theta, dtype=jnp.float64))
        if return_diagnostics:
            bright_common["return_diagnostics"] = True
            ordinary_common["return_diagnostics"] = True

        if isinstance(self.analysis.redshift, SpectralRedshift):
            return spectral_siren_log_likelihood(
                cosmology,
                population,
                gw_pe,
                gw_selection,
                self.n_events,
                self.nsamp,
                self.n_draw,
                **ordinary_common,
            )

        if isinstance(self.analysis.redshift, BrightRedshift):
            return bright_siren_log_likelihood(
                cosmology,
                population,
                gw_pe,
                catalog,
                self.analysis.redshift.counterparts,
                gw_selection,
                self.n_events,
                self.nsamp,
                self.n_draw,
                **bright_common,
            )

        if isinstance(self.analysis.redshift, FieldCatalogMixtureRedshift):
            from darksirens.likelihood.mixture import field_mixture_log_likelihood

            return field_mixture_log_likelihood(
                cosmology,
                population,
                catalog_params,
                gw_pe,
                gw_selection,
                model_operands,
                self.n_events,
                self.nsamp,
                self.n_draw,
                completeness=self.analysis.redshift.completeness,
                normalizer=self.analysis.redshift.normalizer,
                host_mass=self.analysis.redshift.host_mass,
                mixture_density=getattr(self.analysis.redshift, "mixture_density", "pixel"),
                **ordinary_common,
            )

        if isinstance(self.analysis.redshift, IncompleteCatalogRedshift):
            if model_operands is not None and "row_fraction" in model_operands:
                # completeness="selection" with a coverage fraction per row of
                # the (shared PE/selection) compact view.
                ordinary_common["row_fraction_pe"] = model_operands["row_fraction"]
                ordinary_common["row_fraction_sel"] = model_operands["row_fraction"]
            return dark_siren_log_likelihood(
                cosmology,
                catalog_params,
                population,
                gw_pe,
                catalog,
                observed_density_cache,
                gw_selection,
                catalog,
                observed_density_cache,
                self.n_events,
                self.nsamp,
                self.n_draw,
                pinned_kernel_pe=kernel_pin,
                pinned_kernel_sel=kernel_pin,
                **ordinary_common,
            )

        if isinstance(self.analysis.redshift, CompleteCatalogRedshift):
            if self.selection_nz is not None:
                ordinary_common["selection_nz"] = self.selection_nz
            return complete_catalog_siren_log_likelihood(
                cosmology,
                catalog_params,
                population,
                gw_pe,
                catalog,
                gw_selection,
                catalog,
                self.n_events,
                self.nsamp,
                self.n_draw,
                empty_policy=self.analysis.redshift.empty_policy,
                **ordinary_common,
                **(
                    {}
                    if self.host_sum is None
                    else dict(
                        host_draws=host_draws,
                        host_kde_bandwidth=self.host_sum.bandwidth,
                    )
                ),
            )

        raise TypeError(f"unsupported analysis redshift type {type(self.analysis.redshift)!r}")


def _require_column_dtype(bound: BoundAnalysis) -> None:
    """Keep a binding's per-sample columns in the dtype its program reads.

    ``bind_analysis(..., compute_dtype="float32")`` rounds the columns once,
    refusing a value below the float32 normal range
    (:func:`~darksirens.likelihood.mixed_precision.cast_event`). A binding
    rebuilt with ``dataclasses.replace(bound, compute_dtype="float32")`` is
    rounded and checked here the same way (a no-op for a float32 binding):
    otherwise the weight would round the float64 columns itself and drop a
    flushed sample silently. The default program on float32 columns
    (``replace(bound32, compute_dtype=None)``) is refused: its values are the
    rounded data's, under the float64 run fingerprint.
    """
    if bound.compute_dtype is not None:
        from darksirens.likelihood.mixed_precision import cast_event

        for name in ("gw_pe", "gw_selection"):
            object.__setattr__(bound, name, cast_event(getattr(bound, name), bound.compute_dtype))
        return
    bits = jnp.finfo(jnp.result_type(float)).bits
    for name in ("gw_pe", "gw_selection"):
        event = getattr(bound, name)
        dtypes = {
            column: jnp.result_type(value)
            for column, value in zip(event._fields, event)
            if value is not None
        }
        narrow = [
            column
            for column, dtype in dtypes.items()
            if jnp.issubdtype(dtype, jnp.floating) and jnp.finfo(dtype).bits < bits
        ]
        if narrow:
            raise ValueError(
                f"compute_dtype=None runs the default float64 program, but {name} "
                f"columns {narrow} are {dtypes[narrow[0]]} (rounded by a "
                "compute_dtype='float32' binding); bind again with "
                "bind_analysis(..., compute_dtype=None) for the default program"
            )


def _jit_log_likelihood(bound: BoundAnalysis):
    """Return ``bound._evaluate`` as one ``jax.jit`` over its data operands.

    The coordinate, the PE and selection samples, the compact catalog, the
    observed-density cache, the kernel pin (when there is one), the distance
    table and the ambient jit channels are jit arguments, never HLO
    constants; ``bound`` supplies only the static configuration (analysis,
    sizes, guard and block settings).
    """

    @threads_distance_table()
    def log_likelihood(
        theta,
        gw_pe,
        gw_selection,
        catalog,
        observed_density_cache,
        kernel_pin=None,
        distance_table=None,
        model_operands=None,
        host_draws=None,
    ):
        return bound._evaluate(
            theta, gw_pe, gw_selection, catalog, observed_density_cache, kernel_pin,
            model_operands, host_draws=host_draws,
        )

    return log_likelihood


def _jit_log_likelihood_diagnostics(bound: BoundAnalysis):
    """``bound._evaluate(..., return_diagnostics=True)`` under its own ``jax.jit``.

    A separate program from :func:`_jit_log_likelihood`, with the same
    operands, so the bound likelihood's own program is never changed by it.
    """

    @threads_distance_table()
    def log_likelihood_diagnostics(
        theta,
        gw_pe,
        gw_selection,
        catalog,
        observed_density_cache,
        kernel_pin=None,
        distance_table=None,
        model_operands=None,
        host_draws=None,
    ):
        return bound._evaluate(
            theta, gw_pe, gw_selection, catalog, observed_density_cache, kernel_pin,
            model_operands, return_diagnostics=True, host_draws=host_draws,
        )

    return log_likelihood_diagnostics


def _soft_guard_flag(value) -> bool:
    """``selection_neff_soft_guard`` as a bool; anything but a bool raises ``TypeError``.

    The resolved guard, as ``likelihood_options_semantic`` records it: a mode
    string (``"hard"``, ``"off"``) is truthy, so coercing it switched the soft
    penalty on. ``ds.infer`` and ``ds.log_likelihood`` take the mode as
    ``selection_neff_guard``.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "selection_neff_soft_guard must be a bool (the resolved guard: True "
            f"for the soft penalty), got {type(value).__name__} {value!r}; "
            "ds.infer and ds.log_likelihood take the mode as "
            "selection_neff_guard='auto'|'hard'|'soft'"
        )
    return bool(value)


def _cache_kind(cache) -> str:
    return "no cache" if cache is None else type(cache).__name__


def _require_cache(where, cache, count_ratio, z_depth) -> None:
    """Refuse a count-ratio cache that is not the one ``count_ratio`` and ``z_depth`` call for.

    ``count_ratio`` is ``None`` where no cache is read.
    """
    from darksirens.catalog.completeness import ObservedDensityCache, PooledCountRatioCache

    expected = {
        None: type(None),
        "pooled": PooledCountRatioCache,
        "pooled_kernel": PooledCountRatioCache,
        "row": ObservedDensityCache,
    }[count_ratio]
    if not isinstance(cache, expected):
        want = "no cache" if count_ratio is None else expected.__name__
        raise ValueError(
            f"{where} needs {want} (count_ratio={count_ratio!r}), but this "
            f"BoundAnalysis carries {_cache_kind(cache)}: the likelihood picks the "
            "count-ratio estimator by the cache it is given, so it would evaluate "
            "an estimator the plan does not record. Bind the analysis with "
            "bind_analysis"
        )
    depth = getattr(cache, "depth", None) if count_ratio in _POOLED_COUNT_RATIOS else None
    if depth is not None and depth.z_depth != z_depth:
        raise ValueError(
            f"{where}: the pooled count-ratio cache was built for z_depth="
            f"{depth.z_depth!r}, but the binding evaluates z_depth={z_depth!r}. "
            "Bind the analysis with bind_analysis"
        )


def _require_bound_operands(bound) -> None:
    """Refuse a binding whose analysis-derived operands its analysis does not describe.

    The likelihood picks the count-ratio estimator by the type of the cache it
    is given and reads a row fraction whenever the operands carry one, so a
    binding rebuilt with ``dataclasses.replace`` under another analysis (or
    with another cache, operands or depth) would evaluate a likelihood that
    the plan, and a run fingerprint built from it, does not record. Every
    binding :func:`bind_analysis` makes passes: it builds these operands from
    the analysis. The per-sample columns' dtype is checked by
    :func:`_require_column_dtype`.
    """
    from collections.abc import Mapping

    redshift = bound.analysis.redshift
    cache = bound.observed_density_cache
    if isinstance(redshift, FieldCatalogMixtureRedshift):
        _require_cache("a field-weighted analysis", cache, None, None)
        for k, (component, store_component, completeness) in enumerate(
            zip(
                bound.model_operands.components,
                redshift.components,
                redshift.catalog_completeness,
            )
        ):
            count_ratio = redshift.count_ratio if completeness == "incomplete" else None
            where = f"catalog {k + 1} (completeness={completeness!r})"
            depth = store_component.catalog.z_depth
            _require_cache(f"{where}, compact view", component.compact_cache, count_ratio, depth)
            _require_cache(
                f"{where}, full view",
                component.full_cache,
                None if component.full is None else count_ratio,
                depth,
            )
            wants = store_component.row_fraction is not None and completeness == "selection"
            if wants != (component.compact_row_fraction is not None):
                raise ValueError(
                    f"{where}: the analysis {'has' if wants else 'has no'} "
                    "completeness='selection' row fraction, but this BoundAnalysis "
                    f"{'does not carry' if wants else 'carries'} one; bind the "
                    "analysis with bind_analysis"
                )
    else:
        count_ratio = None
        if isinstance(redshift, IncompleteCatalogRedshift) and redshift.selection is None:
            count_ratio = redshift.count_ratio
        _require_cache(
            f"a {type(redshift).__name__} analysis", cache, count_ratio, bound.z_depth
        )
        wants = (
            isinstance(redshift, IncompleteCatalogRedshift)
            and redshift.selection is not None
            and redshift.row_fraction is not None
        )
        operands = bound.model_operands
        has = isinstance(operands, Mapping) and set(operands) == {"row_fraction"}
        if (operands is not None and not has) or wants != has:
            raise ValueError(
                "the analysis "
                + (
                    "has a completeness='selection' row fraction"
                    if wants
                    else "reads no model operands"
                )
                + ", but this BoundAnalysis carries "
                + ("none" if operands is None else f"{type(operands).__name__} operands")
                + "; bind the analysis with bind_analysis"
            )


def _require_selection_nz(bound) -> None:
    """Refuse a binding whose catalog n(z) is not the one its analysis builds.

    Parameters
    ----------
    bound : BoundAnalysis
        Binding to check.

    Raises
    ------
    ValueError
        If the analysis's redshift model and plan disagree on the prior, the
        binding's ``selection_nz`` differs from :func:`_bind_selection_nz` of
        its analysis, or a per-pixel binding holds injections without a
        catalog row.
    """
    analysis = bound.analysis
    recorded = {
        key: value
        for key, value in analysis.parameters.catalog_model_settings.items()
        if key.startswith("selection_")
    }
    if recorded != selection_nz_record(analysis.redshift):
        raise ValueError(
            "the redshift model of the analysis and its ParameterPlan disagree on "
            "selection_redshift_prior; build the analysis with ds.model"
        )
    want = _bind_selection_nz(analysis)
    nz = bound.selection_nz
    if want is None and nz is None:
        # A binding made for the catalog n(z) gives its injections row -1.
        if isinstance(analysis.redshift, CompleteCatalogRedshift) and np.any(
            np.asarray(bound.gw_selection.pixels) < 0
        ):
            raise ValueError(
                "the injections of this BoundAnalysis have no catalog rows, as in a binding "
                "made for selection_redshift_prior='catalog_nz', but the analysis uses the "
                "per-pixel prior; bind the analysis with bind_analysis"
            )
        return
    if (
        want is not None
        and isinstance(nz, CatalogNz)
        and nz.z_max == want.z_max
        and np.array_equal(nz.z_centers, want.z_centers)
        and np.array_equal(nz.density, want.density)
    ):
        return
    raise ValueError(
        f"the analysis {'has' if want is not None else 'has no'} "
        "selection_redshift_prior='catalog_nz', but this BoundAnalysis "
        f"{'does not carry its' if want is not None else 'carries a'} catalog n(z); "
        "bind the analysis with bind_analysis"
    )


def _trace_settings():
    """The settings a trace of the likelihood reads: ``(grids, catalog evaluation)``.

    The normalisation grids as configured (``configure_normalization_grids``;
    before the opt-in pairing m1 grid is sized, which every trace does for
    its own model from these, so a wider model traced in between changes
    nothing) and the catalog evaluation settings
    (``configure_catalog_evaluation``; of these ``missing_density`` and
    ``sigma_eff_floor`` are read at trace time, the floor also at bind, and
    the kernel layout and window are fixed in the catalog views at bind).
    """
    from darksirens.population.utils import configured_normalization_grid_settings

    return configured_normalization_grid_settings(), catalog_evaluation_settings()


def _require_trace_settings(bound) -> None:
    """Refuse to trace a binding's likelihood under other settings than it was bound with.

    The binding's programs are traced at their first call, the diagnostics
    one (guard report) possibly much later; a trace after the settings
    changed would evaluate another likelihood than the one already compiled
    (and than ``core_numerics_semantic(bound)`` records).
    """
    from dataclasses import asdict

    grids, evaluation = bound._trace_settings
    live_grids, live_evaluation = _trace_settings()
    live = asdict(live_grids)
    changed = [
        f"{name} {value!r} -> {live[name]!r}"
        for name, value in asdict(grids).items()
        if live[name] != value
    ]
    if live_evaluation.missing_density != evaluation.missing_density:
        changed.append(
            f"missing_density {evaluation.missing_density!r} -> "
            f"{live_evaluation.missing_density!r}"
        )
    if live_evaluation.sigma_eff_floor != evaluation.sigma_eff_floor:
        changed.append(
            f"sigma_eff_floor {evaluation.sigma_eff_floor!r} -> "
            f"{live_evaluation.sigma_eff_floor!r}"
        )
    if changed:
        raise RuntimeError(
            "the settings read when the likelihood is traced changed after this "
            f"analysis was bound ({'; '.join(changed)}), so a program traced now "
            "would evaluate another likelihood than the one the binding stands for. "
            "Restore them (configure_normalization_grids, configure_catalog_evaluation) "
            "or bind the analysis again"
        )


def _require_admissible_kernel_pin(
    analysis: Analysis, catalog, kernel_pin, z_depth
) -> None:
    """Refuse a binding that carries a kernel pin its plan does not admit.

    The bound likelihood serves the pin whenever the binding carries one. A
    binding rebuilt with ``dataclasses.replace`` under another plan would
    otherwise evaluate the pinned program while the plan, and a run
    fingerprint built from it, records ``kernel_pin="off"`` or a sampled
    kernel parameter; with ``delta`` or ``sigma_kde`` sampled the probe then
    returns ``-inf`` away from the pinned value. A pin built for another
    catalog shape is refused too, and so is one built from another catalog of
    the same shape or under other fixed values: the pin's catalog digest must
    be the digest of this binding's catalog under this plan's fixed ``Om0``,
    ``w0``, ``wa``, ``delta``, ``sigma_kde`` and ``z_depth``
    (:func:`~darksirens.catalog.redshift.check_pinned_catalog_kernel`); the
    per-call probe re-derives only eight rows and need not notice. Dropping
    the pin (``kernel_pin=None``) is always allowed: that is the unpinned
    program.
    """
    if not isinstance(kernel_pin, PinnedCatalogKernel):
        raise TypeError(
            "kernel_pin must be the PinnedCatalogKernel built by bind_analysis, or None"
        )
    plan = analysis.parameters
    if not (
        plan.kernel_pin_active
        and kernel_pin_applies(analysis.redshift, plan.labels, plan.kernel_pin)
    ):
        raise ValueError(
            "this BoundAnalysis carries a catalog kernel pin, but its plan does not "
            f"admit one (kernel_pin={plan.kernel_pin!r}, kernel_pin_active="
            f"{plan.kernel_pin_active}); bind the analysis with bind_analysis, or "
            "drop the pin with kernel_pin=None"
        )
    pin_shape = tuple(np.shape(kernel_pin.log_kw_eff))
    catalog_shape = None if catalog is None else tuple(np.shape(catalog.zgals))
    if pin_shape != catalog_shape:
        raise ValueError(
            f"the catalog kernel pin was built for a catalog of shape {pin_shape}, "
            f"but the binding's catalog has shape {catalog_shape}; rebuild the "
            "binding with bind_analysis"
        )
    cosmology, catalog_params = _kernel_pin_premise(analysis, z_depth)
    try:
        check_pinned_catalog_kernel(kernel_pin, cosmology, catalog_params, catalog)
    except ValueError as err:
        raise ValueError(
            f"{err}; for a BoundAnalysis, rebuild the binding with bind_analysis"
        ) from None


def _kernel_pin_premise(analysis: Analysis, z_depth):
    """The fixed cosmology and catalog parameters a pin is built and checked under.

    The run's own decoder at an arbitrary coordinate: the plan fixes ``Om0``,
    ``w0``, ``wa``, ``delta``, ``sigma_kde`` whenever it admits a pin, so
    these are exactly the values every call sees (``H0`` and ``n0`` do not
    enter the kernel).
    """
    cosmology, _, catalog_params, _ = _decode_theta(
        analysis,
        jnp.full((len(analysis.parameters.labels),), 0.5, dtype=jnp.float64),
        z_depth=z_depth,
    )
    return cosmology, catalog_params


def _require_compute_dtype_support(analysis: Analysis, compute_dtype, *, spin_block: bool):
    """The resolved ``compute_dtype`` of a binding, after its scope checks.

    ``None`` and ``"float64"`` resolve to ``None`` (the default program).
    ``"float32"`` is refused, with a ``ValueError``, for bright and
    complete-catalog analyses, anisotropic angular models, component-spin
    populations and Gaussian-process populations
    (:mod:`darksirens.likelihood.mixed_precision` says why).
    """
    from darksirens.likelihood.mixed_precision import (
        require_angular_support,
        require_population_support,
        resolve_compute_dtype,
    )

    compute_dtype = resolve_compute_dtype(compute_dtype)
    if compute_dtype is None:
        return None
    if not isinstance(
        analysis.redshift,
        (SpectralRedshift, IncompleteCatalogRedshift, FieldCatalogMixtureRedshift),
    ):
        raise ValueError(
            f"compute_dtype={compute_dtype!r} is implemented for spectral, "
            "incomplete-catalog and field-weighted analyses only, got a "
            f"{type(analysis.redshift).__name__} analysis"
        )
    population = analysis.population
    require_population_support(
        population.model_name,
        shared_beta=population.shared_beta,
        shared_spin=population.shared_spin,
        shared_gamma=population.shared_gamma,
    )
    require_angular_support(analysis.angular_model)
    if isinstance(analysis.redshift, FieldCatalogMixtureRedshift) and (
        "complete" in analysis.redshift.catalog_completeness
    ):
        raise ValueError(
            f"compute_dtype={compute_dtype!r} is not implemented for a "
            "field-weighted analysis with a complete catalog (as for a "
            "complete-catalog analysis)"
        )
    if spin_block:
        raise ValueError(
            f"compute_dtype={compute_dtype!r} is not implemented for a "
            "component-spin population"
        )
    return compute_dtype


def _build_kernel_pin(analysis: Analysis, catalog, z_depth):
    """The bind-time catalog kernel pin of a plan that admits one, else None.

    The reference cosmology and catalog parameters come from the run's own
    decoder at an arbitrary coordinate, so the pin sees exactly the fixed
    ``Om0``, ``w0``, ``wa``, ``delta``, ``sigma_kde`` and ``z_depth`` every
    call will (legacy ``_reference_params``, ``likelihood/factory.py:1054-1070``);
    ``ParameterPlan.kernel_pin_active`` guarantees none of them is sampled.
    """
    plan = analysis.parameters
    if not plan.kernel_pin_active:
        return None
    if not kernel_pin_applies(analysis.redshift, plan.labels, plan.kernel_pin):
        raise RuntimeError(
            "ParameterPlan.kernel_pin_active is set, but the analysis is not an "
            "incomplete-catalog analysis with Om0, w0, wa, delta and sigma_kde fixed "
            "under kernel_pin='auto'; build the plan with ds.model"
        )
    cosmology, catalog_params = _kernel_pin_premise(analysis, z_depth)
    return build_pinned_catalog_kernel(cosmology, catalog_params, catalog)


def _kernel_window_sigma_kde(analysis, k=None) -> float:
    """The largest ``|sigma_kde|`` the bound likelihood evaluates (catalog ``k``).

    The analysis's fixed ``sigma_kde``, or, when it is sampled, the upper
    edge of its prior (every prior is bounded): the opt-in kernel window is
    sized there and so holds at every proposal inside the prior
    (:func:`darksirens.catalog.redshift.kernel_window`). Outside it, the
    window's traced check makes the likelihood ``-inf``.
    """
    plan = analysis.parameters
    decoded = _decode_theta(
        analysis, jnp.asarray(plan.upper, dtype=jnp.float64), z_depth=None
    ).catalog
    params = decoded if k is None else decoded.components[k]
    sigma = params.sigma_kde
    labels = plan.labels
    name = "sigma_kde" if k is None else "sigma_kde" + catalog_label_suffix(k)
    if name in labels:
        i = labels.index(name)
        sigma = max(abs(float(plan.lower[i])), abs(float(plan.upper[i])))
    return abs(float(sigma))


def _sigma_kde_range(analysis, k=None) -> tuple[float, float]:
    """The smallest and largest ``|sigma_kde|`` the bound likelihood evaluates.

    Equal when ``sigma_kde`` is fixed; the prior's edges when it is sampled
    (zero for a prior that spans it).
    """
    hi = _kernel_window_sigma_kde(analysis, k)
    plan = analysis.parameters
    name = "sigma_kde" if k is None else "sigma_kde" + catalog_label_suffix(k)
    if name not in plan.labels:
        return hi, hi
    i = plan.labels.index(name)
    lower, upper = float(plan.lower[i]), float(plan.upper[i])
    lo = 0.0 if lower <= 0.0 <= upper else min(abs(lower), abs(upper))
    return lo, hi


def _with_kernel_window(analysis, catalog, k=None):
    """``catalog`` with the kernel window when it is configured.

    An explicit tolerance attaches it or refuses (unsorted rows); the
    ``"auto"`` default attaches it where
    :func:`~darksirens.catalog.redshift.kernel_window_applies` holds and
    leaves the view unwindowed (the full-row sum) otherwise.
    """
    settings = catalog_evaluation_settings()
    tolerance = settings.kernel_window_tolerance()
    if tolerance is None:
        return catalog
    sigma_kde = _kernel_window_sigma_kde(analysis, k)
    strict = settings.kernel_window_strict()
    if not strict and not kernel_window_applies(catalog, sigma_kde):
        return catalog
    return with_kernel_window(catalog, tolerance, sigma_kde, strict=strict)


def _mixture_pin_premise(analysis, k):
    """Catalog ``k``'s fixed cosmology and catalog parameters (the pin premise).

    A complete catalog's kernel has no survey depth, so neither has its premise.
    """
    decoded = _decode_theta(
        analysis,
        jnp.full((len(analysis.parameters.labels),), 0.5, dtype=jnp.float64),
        z_depth=None,
    )
    params = decoded.catalog.components[k]
    if analysis.redshift.catalog_completeness[k] == "complete":
        params = params._replace(z_depth=None)
    return decoded.cosmology, params


def _row_weight_sums(catalog) -> np.ndarray:
    """Each row's sum of real-galaxy weights, ``(N_rows,)`` float64 (host side, NumPy).

    The row host mass of ``host_mass="weight"``. Only the first ``ngals``
    slots of a row count, whatever its padding slots hold. One pass over the
    stored weights in blocks of rows, so nothing of the catalog's size is
    allocated.
    """
    wgals = catalog.wgals
    ngals = np.asarray(catalog.ngals)
    n_rows, n_max = (int(n) for n in np.shape(wgals))
    slots = np.arange(n_max)[None, :]
    sums = np.zeros(n_rows, dtype=np.float64)
    step = max(1, (1 << 24) // max(n_max, 1))
    for start in range(0, n_rows, step):
        stop = min(start + step, n_rows)
        block = np.asarray(wgals[start:stop], dtype=np.float64)
        sums[start:stop] = np.sum(
            np.where(slots < ngals[start:stop, None], block, 0.0), axis=1
        )
    return sums


#: The ``count_ratio`` settings bound to a :class:`PooledCountRatioCache`.
_POOLED_COUNT_RATIOS = ("pooled", "pooled_kernel")


def _pooled_count_ratio_cache(redshift, component):
    """The pooled count-ratio cache of one catalog store (``count_ratio="pooled"``
    or ``"pooled_kernel"``, which counts each galaxy through its redshift kernel).

    A record built directly with a pooled ``count_ratio`` and no window takes
    the default window, as ``ds.model`` does.
    """
    from darksirens.catalog.completeness import POOLED_WINDOW_DEFAULT

    store = component.catalog
    window = redshift.count_ratio_window
    return build_pooled_count_ratio_cache(
        store.catalog,
        window=POOLED_WINDOW_DEFAULT if window is None else window,
        z_depth=store.z_depth,
        row_fraction=component.row_fraction,
        redshift_errors=redshift.count_ratio == "pooled_kernel",
    )


def _bind_mixture(analysis, events, injections, normalise_single=False):
    """Per-catalog compact and full-sky views, caches, pins and row fractions.

    Returns the PE and selection sample rows (``(N,)`` for one catalog,
    ``(N, K)`` otherwise) and the :class:`~darksirens.likelihood.mixture.CatalogMixtureOperands`.
    The full-sky views feed the normalisers ``Z_k``: with two or more
    catalogs, and with one when ``normalise_single`` (the soft Neff guard,
    whose wall reads the selection integral normalised by ``Z_1``).
    """
    from darksirens.catalog.completeness import ObservedDensityCache
    from darksirens.catalog.field import build_pinned_field_kernel
    from darksirens.likelihood.mixture import (
        CatalogMixtureComponent,
        CatalogMixtureOperands,
    )

    redshift = analysis.redshift
    n = redshift.n_catalogs
    pinned = catalog_kernel_pins_active(
        redshift, analysis.parameters.labels, analysis.parameters.kernel_pin
    )
    galaxy_list = catalog_evaluation_settings().kernel_layout == "galaxy_list"
    weighted = redshift.host_mass == "weight"
    full_views = n >= 2 or bool(normalise_single)
    pe_rows, sel_rows, components = [], [], []
    for k, (component, completeness, normalizer) in enumerate(
        zip(redshift.components, redshift.catalog_completeness, redshift.catalog_normalizers)
    ):
        count_ratio = completeness == "incomplete"
        complete = completeness == "complete"
        store = component.catalog
        try:
            check_survey_depth(store.z_depth, z_max=_ZMAX)
        except ValueError as exc:
            raise ValueError(f"catalog {k + 1} ({store.path}): {exc}") from None
        global_pe = ang2pix_ring(store.nside, events.columns["ra"], events.columns["dec"])
        global_sel = ang2pix_ring(
            store.nside, injections.columns["ra"], injections.columns["dec"]
        )
        views = compact_pe_selection_catalog(
            store.catalog, global_pe, global_sel, z_max=_ZMAX
        )
        check_kernels_below_zero(store.catalog, *_sigma_kde_range(analysis, k))
        compact = _jax_catalog(views.catalog)
        compact_weight = full_weight = None
        if weighted:
            # host_mass="weight": the rows' weight sums, from the stored weights
            # before the full view below drops them. With two or more catalogs
            # the compact rows read the full sky's sums (one pass).
            if full_views:
                sums = _row_weight_sums(store.catalog)
                full_weight = jnp.asarray(sums)
                compact_weight = jnp.asarray(
                    sums[_store_rows(store.catalog, views.catalog)]
                )
            else:
                compact_weight = jnp.asarray(_row_weight_sums(views.catalog))
        full = None
        light = False
        if full_views:
            # The normaliser Z_k reads every row of the catalog's sky; row r of
            # the full view is store row r. The selection completeness in the
            # moments form without a survey depth reads only the row count and
            # the real-galaxy counts, so its full view carries no galaxy slots;
            # nor does a complete catalog's, whose Z_k is its galaxy count.
            light = complete or (
                not count_ratio
                and normalizer == "moments"
                and store.z_depth is None
            )
            source = store.catalog._replace(unique_pixels=None)
            if light:
                rows = int(np.shape(source.zgals)[0])
                empty = np.zeros((rows, 0), dtype=np.float64)
                source = source._replace(zgals=empty, dzgals=empty, wgals=empty)
            full = _jax_catalog(source)
        if galaxy_list and not complete:
            # A complete catalog has no row normaliser to spend the list's
            # check on and reads the padded catalog, as the conditional one.
            compact = with_galaxy_index(compact)
            if full is not None and not light:
                full = with_galaxy_index(full)
        # Opt-in (kernel_window, darksirens.catalog.settings): only the compact
        # view is evaluated per sample; the full view feeds the normaliser,
        # which sums no kernel.
        compact = _with_kernel_window(analysis, compact, k)
        compact_cache = full_cache = None
        if count_ratio and redshift.count_ratio in _POOLED_COUNT_RATIOS:
            # Pooled (the default): one pooled curve from every row of the store, and each
            # view's row coverage.
            pooled = _pooled_count_ratio_cache(redshift, component)
            compact_cache = pooled._replace(
                row_fraction=jnp.asarray(
                    _compact_rows_of(pooled.row_fraction, store.catalog, views.catalog)
                )
            )
            if full is not None:
                full_cache = pooled
        elif count_ratio:
            if full is not None:
                full_cache = build_observed_density_cache(full)
                rows = _store_rows(store.catalog, views.catalog)
                compact_cache = ObservedDensityCache(
                    jnp.asarray(np.asarray(full_cache.dN_obs_kde)[rows])
                )
            else:
                compact_cache = build_observed_density_cache(compact)
        compact_pin = full_pin = None
        if pinned[k]:
            cosmology, params = _mixture_pin_premise(analysis, k)
            compact_pin = build_pinned_field_kernel(cosmology, params, compact)
            if full is not None and store.z_depth is not None and not complete:
                full_pin = build_pinned_field_kernel(cosmology, params, full)
        compact_fraction = full_fraction = None
        if component.row_fraction is not None and completeness == "selection":
            compact_fraction = jnp.asarray(
                _compact_rows_of(component.row_fraction, store.catalog, views.catalog)
            )
            if full is not None:
                full_fraction = jnp.asarray(component.row_fraction)
        components.append(
            CatalogMixtureComponent(
                compact=compact,
                full=full,
                compact_cache=compact_cache,
                full_cache=full_cache,
                compact_pin=compact_pin,
                full_pin=full_pin,
                compact_row_fraction=compact_fraction,
                full_row_fraction=full_fraction,
                compact_row_weight=compact_weight,
                full_row_weight=full_weight,
            )
        )
        pe_rows.append(np.asarray(views.pe_sample_to_row, dtype=np.int32))
        sel_rows.append(np.asarray(views.selection_sample_to_row, dtype=np.int32))
    if n == 1:
        return pe_rows[0], sel_rows[0], CatalogMixtureOperands(tuple(components))
    return (
        np.stack(pe_rows, axis=1),
        np.stack(sel_rows, axis=1),
        CatalogMixtureOperands(tuple(components)),
    )


def _require_admissible_mixture_pins(analysis, operands) -> None:
    """Refuse a field-weighted binding whose pins its plan does not admit or
    that were not built from its catalog views (host side, digest compared)."""
    from darksirens.catalog.field import check_field_kernel_pin
    from darksirens.likelihood.mixture import CatalogMixtureOperands

    redshift = analysis.redshift
    if not isinstance(operands, CatalogMixtureOperands) or len(operands.components) != redshift.n_catalogs:
        raise TypeError(
            "a field-weighted BoundAnalysis needs the CatalogMixtureOperands "
            "bind_analysis builds, one component per catalog"
        )
    pinned = catalog_kernel_pins_active(
        redshift, analysis.parameters.labels, analysis.parameters.kernel_pin
    )
    for k, component in enumerate(operands.components):
        for view, pin in (("compact", component.compact_pin), ("full", component.full_pin)):
            if pin is None:
                continue
            if not pinned[k]:
                raise ValueError(
                    f"catalog {k + 1} carries a {view} kernel pin, but its plan does not "
                    "admit one; bind the analysis with bind_analysis"
                )
            catalog = component.compact if view == "compact" else component.full
            cosmology, params = _mixture_pin_premise(analysis, k)
            try:
                check_field_kernel_pin(pin, cosmology, params, catalog)
            except ValueError as err:
                raise ValueError(
                    f"catalog {k + 1} ({view} view): {err}; rebuild the binding with "
                    "bind_analysis"
                ) from None


def _store_rows(store_catalog, compact_catalog):
    from darksirens.catalog.compact import _source_rows_for_pixels

    return _source_rows_for_pixels(
        store_catalog, np.asarray(compact_catalog.unique_pixels, dtype=np.int64)
    )


def _compact_rows_of(values, store_catalog, compact_catalog):
    """``values`` (one per row of the store's catalog) on the compact view's rows."""
    from darksirens.catalog.compact import _source_rows_for_pixels

    rows = _source_rows_for_pixels(
        store_catalog, np.asarray(compact_catalog.unique_pixels, dtype=np.int64)
    )
    return np.asarray(values)[rows]


def _resolve_log_mu_table(analysis, table) -> LogMuTable:
    """Load a log mu table and check it against the analysis it is bound to.

    Parameters
    ----------
    analysis : Analysis
        Analysis the table is bound to.
    table : LogMuTable, str, or os.PathLike
        Table or the path of a file written by ``save_log_mu_table``.

    Returns
    -------
    LogMuTable
        Table whose axes and fixed values are named by labels of the analysis.

    Raises
    ------
    TypeError
        If ``table`` is neither a table nor a path.
    ValueError
        If the analysis is not a spectral, incomplete-catalog, or
        complete-catalog one, a sampled parameter is not an axis, an axis or a
        fixed value is not a parameter of the analysis, a parameter the
        analysis holds fixed is not an axis and is missing from the table's
        fixed values or differs from them, the table records no settings or
        others than the analysis's, the table records no injection attributes, or the table does not span the prior.
    """
    if isinstance(table, (str, os.PathLike)):
        table = load_log_mu_table(table)
    elif not isinstance(table, LogMuTable):
        raise TypeError(
            "log_mu_table must be a LogMuTable or the path of a table file, got "
            f"{type(table).__name__}"
        )
    if not isinstance(
        analysis.redshift, (SpectralRedshift, IncompleteCatalogRedshift, CompleteCatalogRedshift)
    ):
        raise ValueError(
            "a log mu table applies to spectral, incomplete-catalog, and "
            f"complete-catalog analyses, not {type(analysis.redshift).__name__}"
        )
    if not table.settings:
        raise ValueError(
            "the log mu table does not record the settings it was built for; build it "
            "with build_log_mu_table or set settings=log_mu_table_settings(analysis)"
        )
    if not table.injection_attrs:
        raise ValueError(
            "the log mu table does not record the attributes of its injections, which "
            "are checked against the events; build it with build_log_mu_table or set "
            "injection_attrs"
        )
    differ = settings_differences(table.settings, log_mu_table_settings(analysis))
    if differ:
        raise ValueError(
            "the log mu table was built for an analysis with other settings:\n  "
            + "\n  ".join(differ)
        )
    by_name = _population_labels_by_name(analysis)
    fixed_labels = {by_name.get(key, key) for key in table.fixed}
    if len(fixed_labels) != len(table.fixed):
        raise ValueError(
            f"the log mu table's fixed values {list(table.fixed)} name a parameter twice"
        )
    table = replace(
        table,
        labels=tuple(by_name.get(axis, axis) for axis in table.labels),
        fixed={by_name.get(key, key): value for key, value in table.fixed.items()},
    )
    plan = analysis.parameters
    fixed = plan.fixed_values()
    check_axes_cover_sampled(table.labels, plan.labels)
    known = set(plan.labels) | set(fixed)
    for what, names in (("axes", table.labels), ("fixed values", table.fixed)):
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"log mu table {what} {unknown} are not parameters of the analysis"
            )
    differ = []
    for label, value in fixed.items():
        if label in table.labels:
            continue
        built = table.fixed.get(label)
        if built is None or not math.isclose(built, value, rel_tol=1e-9, abs_tol=1e-12):
            differ.append(f"{label}: analysis {value!r}, table {built!r}")
    if differ:
        raise ValueError(
            "the log mu table was not built at the parameters the analysis holds "
            "fixed:\n  " + "\n  ".join(differ)
        )
    # A fixed parameter is a prior of zero width at its value.
    escapes = prior_escapes(
        table,
        {**fixed, **dict(zip(plan.labels, plan.lower))},
        {**fixed, **dict(zip(plan.labels, plan.upper))},
    )
    if escapes:
        raise ValueError("the log mu table does not span the prior:\n  " + "\n  ".join(escapes))
    return table


def _require_log_mu_table(bound) -> LogMuTable:
    """Check the log mu table of a binding and return it resolved.

    Parameters
    ----------
    bound : BoundAnalysis
        Binding that carries a table.

    Returns
    -------
    LogMuTable
        Table resolved against the binding's analysis (see
        :func:`_resolve_log_mu_table`).

    Raises
    ------
    ValueError
        If the table does not fit the analysis or the binding carries a live
        injection.
    """
    table = _resolve_log_mu_table(bound.analysis, bound.log_mu_table)
    selection = bound.gw_selection
    if np.any(np.asarray(selection.valid) & (np.asarray(selection.prior_wt) > 0.0)):
        raise ValueError(
            "a binding with a log_mu_table must carry no injections; bind the "
            "analysis with bind_analysis(..., log_mu_table=...) and no injections"
        )
    return table


def _population_labels_by_name(analysis) -> dict[str, str]:
    """Return the label of each population parameter by its ASCII name.

    Parameters
    ----------
    analysis : Analysis
        Analysis whose population is read.

    Returns
    -------
    dict of str to str
        Label of each population parameter that has an ASCII name, as in
        ``Population(fixed=...)``.
    """
    pop = analysis.population
    specs = get_model(
        pop.model_name,
        shared_beta=pop.shared_beta,
        shared_spin=pop.shared_spin,
        shared_gamma=pop.shared_gamma,
    ).param_specs
    labels = analysis.parameters.population_labels
    return {
        str(spec.name): label for spec, label in zip(specs, labels) if getattr(spec, "name", None)
    }


def _placeholder_selection(events, table):
    """Build a selection store with no live injection for a log mu table run.

    The likelihood takes an injection store even when a log mu table supplies
    the selection integral. The placeholder's one injection, the first PE
    sample of ``events``, has a zero prior weight. A selection sum over it is
    empty: any path that reads it gives ``mu = 0`` and a log-likelihood of
    ``-inf``.

    Parameters
    ----------
    events : GWStore
        Event store of the run.
    table : LogMuTable
        Table that supplies the selection integral.

    Returns
    -------
    SelectionStore
        Store of one injection with zero prior weight and the attributes of
        the injection file the table was built from.
    """
    return SelectionStore(
        format_version=events.format_version,
        path="<injections of the log mu table>",
        fit_columns=events.fit_columns,
        columns={key: np.asarray(value)[:1] for key, value in events.columns.items()},
        attrs=table.injection_attrs,
        n_injections=1,
        ndraw=1,
        prior_wt=np.zeros(1),
    )


def _bind_selection_nz(analysis) -> CatalogNz | None:
    """Build the catalog n(z) of a ``"catalog_nz"`` analysis.

    Parameters
    ----------
    analysis : Analysis
        Analysis being bound.

    Returns
    -------
    CatalogNz or None
        The n(z) up to :func:`~darksirens.analysis.selection_nz_z_max`, from
        ``selection_nz_table`` when one is set, else from the catalog. ``None``
        for every other analysis.

    Raises
    ------
    ValueError
        If ``sigma_kde`` is not fixed, ``delta`` is not fixed at 0, or no
        horizon is set and the catalog holds galaxies above its ``z_depth``.
    """
    redshift = analysis.redshift
    if (
        not isinstance(redshift, CompleteCatalogRedshift)
        or redshift.selection_redshift_prior != "catalog_nz"
    ):
        return None
    fixed_survey = dict(analysis.parameters.fixed_survey)
    if "sigma_kde" not in fixed_survey or fixed_survey.get("delta") != 0.0:
        raise ValueError(
            "the catalog n(z) takes galaxy redshifts as exact: fix sigma_kde and "
            "set delta to 0 with fixed_survey"
        )
    z_max = selection_nz_z_max(redshift, analysis.parameters.z_horizons)
    catalog = redshift.catalog.catalog
    if not analysis.parameters.z_horizons:
        # The PE samples pair with every galaxy, so the n(z) must not stop below one.
        z = np.asarray(catalog.zgals)
        real = np.arange(z.shape[1])[None, :] < np.asarray(catalog.ngals)[:, None]
        if np.any(real & (np.asarray(catalog.wgals) > 0) & (z > z_max)):
            raise ValueError(
                f"the catalog holds galaxies above its z_depth = {z_max}, which the PE "
                "samples pair with but the catalog n(z) would leave out; set pop_z_horizon, "
                "or selection_z_horizon if no event is detectable beyond it"
            )
    if redshift.selection_nz_table is not None:
        return tabulated_nz_density(*redshift.selection_nz_table, z_max=z_max)
    return catalog_nz_density(
        catalog.zgals, catalog.wgals, catalog.ngals, z_max=z_max, dz=redshift.selection_nz_dz
    )


def _warn_kernel_wider_than_nz_bins(analysis, nz) -> None:
    """Warn when the PE side's redshift kernel is wider than the bins of the catalog n(z).

    Parameters
    ----------
    analysis : Analysis
        A ``"catalog_nz"`` analysis.
    nz : CatalogNz
        Its catalog n(z).

    Warns
    -----
    RuntimeWarning
        If ``sigma_kde`` combined with the largest galaxy redshift error
        exceeds the narrowest bin.
    """
    catalog = analysis.redshift.catalog.catalog
    dzgals = np.asarray(catalog.dzgals)
    real = np.arange(dzgals.shape[1])[None, :] < np.asarray(catalog.ngals)[:, None]
    sigma_kde = dict(analysis.parameters.fixed_survey)["sigma_kde"]
    kernel_width = float(np.hypot(sigma_kde, np.max(np.abs(dzgals[real]), initial=0.0)))
    bin_width = float(np.min(np.diff(nz.z_centers), initial=nz.z_max))
    if kernel_width > bin_width:
        warnings.warn(
            f"the PE side smooths galaxy redshifts by up to {kernel_width:.3g} (sigma_kde "
            f"and the redshift errors), wider than the catalog n(z) bins ({bin_width:.3g}); "
            "the selection term reads the redshifts as exact, so the two terms differ",
            RuntimeWarning,
            stacklevel=3,
        )


def _sampled_cosmology_bounds(analysis) -> dict[str, tuple[float, float]]:
    """Return the prior range of H0, Om0, w0, and wa.

    Parameters
    ----------
    analysis : Analysis
        Analysis whose parameter plan holds the ranges.

    Returns
    -------
    dict
        Range ``(lo, hi)`` of each parameter, with ``lo == hi`` for a fixed one.
    """
    plan = analysis.parameters
    bounds = {name: (float(v), float(v)) for name, v in plan.fixed_cosmology}
    for label, lo, hi in zip(plan.labels, plan.lower, plan.upper):
        if label in _COSMOLOGY_ORDER:
            bounds[label] = (float(lo), float(hi))
    missing = [name for name in _COSMOLOGY_ORDER if name not in bounds]
    if missing:
        raise RuntimeError(f"cosmology bounds missing for {missing}")
    return bounds


def _require_host_sum_analysis(analysis, host_sum, catalog, compute_dtype) -> None:
    """Refuse a host sum that the analysis or its catalog does not support.

    Parameters
    ----------
    analysis : Analysis
        Analysis being bound.
    host_sum : HostSum
        Settings of the host sum.
    catalog : GalaxyCatalog or None
        Catalog rows read by the analysis.
    compute_dtype : str or None
        Resolved reduced precision, which must be ``None``.

    Raises
    ------
    TypeError
        If ``host_sum`` has the wrong type.
    ValueError
        If the analysis or its catalog is not supported.
    """
    if not isinstance(host_sum, HostSum):
        raise TypeError("host_sum must be a darksirens.likelihood.host_sum.HostSum")
    if not isinstance(analysis.redshift, CompleteCatalogRedshift):
        raise ValueError(
            "the host-sum PE estimator applies to complete-catalog analyses only: "
            "it replaces the catalog prior by a sum over catalogued hosts, which "
            "has no missing-host term"
        )
    if analysis.redshift.empty_policy != "zero":
        raise ValueError(
            "the host-sum PE estimator supports empty_policy='zero' only: a catalog "
            "row without galaxies has no hosts to sum over"
        )
    # The host sum takes each galaxy's redshift as exact, so the selection term must too.
    if analysis.redshift.selection_redshift_prior != "catalog_nz":
        raise ValueError(
            "the host-sum PE estimator needs selection_redshift_prior='catalog_nz': the "
            "per-pixel selection prior of exact redshifts is a comb that the injections "
            "cannot sample"
        )
    fixed_survey = dict(analysis.parameters.fixed_survey)
    if fixed_survey.get("delta") != 0.0 or fixed_survey.get("sigma_kde") != 0.0:
        raise ValueError(
            "the host-sum PE estimator takes galaxy redshifts as exact: set delta and "
            "sigma_kde to 0 with fixed_survey"
        )
    real = np.arange(np.shape(catalog.dzgals)[1])[None, :] < np.asarray(catalog.ngals)[:, None]
    if np.any(np.asarray(catalog.dzgals)[real] != 0.0):
        raise ValueError(
            "the host-sum PE estimator takes galaxy redshifts as exact: the catalog's "
            "redshift errors (dzgals) must all be 0"
        )
    if analysis.angular_model != "isotropic" or compute_dtype is not None:
        raise ValueError(
            "the host-sum PE estimator supports the isotropic float64 program only"
        )


def _require_host_sum(bound) -> None:
    """Refuse a binding whose host sum does not fit its analysis or its draws.

    Parameters
    ----------
    bound : BoundAnalysis
        Binding being made, by ``bind_analysis`` or by ``dataclasses.replace``.

    Raises
    ------
    TypeError
        If ``host_sum`` has the wrong type.
    ValueError
        If the analysis is not supported or the draws do not match the binding.
    """
    if bound.host_sum is None:
        if bound.host_draws is not None:
            raise ValueError("this BoundAnalysis has host_draws but no host_sum")
        return
    _require_host_sum_analysis(bound.analysis, bound.host_sum, bound.catalog, bound.compute_dtype)
    if bound.host_draws is None:
        raise ValueError(
            "this BoundAnalysis has host_sum but no host_draws; bind it with "
            "bind_analysis(..., host_sum=...)"
        )
    shape = (bound.n_events, bound.host_sum.n_draw)
    z, log_w, row = bound.host_draws
    if not (tuple(z.shape) == tuple(log_w.shape) == tuple(row.shape) == shape):
        raise ValueError(
            f"host draws must be {shape} arrays, got {tuple(z.shape)}, "
            f"{tuple(log_w.shape)}, and {tuple(row.shape)}"
        )
    n_rows = int(np.shape(bound.catalog.ngals)[0])
    if int(jnp.min(row)) < 0 or int(jnp.max(row)) >= n_rows:
        raise ValueError(f"host draw rows must be in [0, {n_rows})")


def _bind_host_sum(analysis, host_sum, events, views, compute_dtype):
    """Check a host-sum request and draw its hosts.

    Parameters
    ----------
    analysis : Analysis
        Analysis being bound.
    host_sum : HostSum
        Settings of the host sum.
    events : PE store
        PE samples of all events.
    views : catalog views
        Catalog rows read by the analysis and the row of each PE sample.
    compute_dtype : str or None
        Resolved reduced precision, which must be ``None``.

    Returns
    -------
    z, log_w, row : array, shape (n_events, n_draw)
        Redshift, log weight, and catalog row of each draw.
    """
    _require_host_sum_analysis(
        analysis, host_sum, None if views is None else views.catalog, compute_dtype
    )
    n_events = int(events.n_events)
    draws = build_host_draws(
        views.catalog.zgals,
        views.catalog.wgals,
        views.catalog.ngals,
        views.pe_sample_to_row,
        events.columns["dL"],
        _sampled_cosmology_bounds(analysis),
        n_events,
        int(events.nsamp),
        n_draw=host_sum.n_draw,
        z_max=dict(analysis.parameters.z_horizons).get("pop_z_horizon"),
        seed=host_sum.seed,
        prior_wt=events.prior_wt,
        bandwidth=host_sum.bandwidth,
    )
    # Name the events that have no host, since their evidence is zero everywhere.
    empty = np.flatnonzero(np.asarray(draws.n_available) == 0)
    if empty.size:
        names = events.event_names or range(n_events)
        warnings.warn(
            f"host_sum: {empty.size} event(s) have no catalog galaxy in their redshift "
            f"window, so the likelihood is -inf: {[names[i] for i in empty]}",
            RuntimeWarning,
            stacklevel=3,
        )
    return (
        jnp.asarray(draws.z, dtype=jnp.float64),
        jnp.asarray(draws.log_w, dtype=jnp.float64),
        jnp.asarray(draws.row, dtype=jnp.int32),
    )


def bind_analysis(
    analysis: Analysis,
    *,
    events: GWStore,
    injections: SelectionStore | None = None,
    selection_neff_soft_guard: bool = False,
    max_likelihood_variance: float = DEFAULT_MAX_LIKELIHOOD_VARIANCE,
    sel_batch_size: int | None = None,
    pe_event_block: int | None = None,
    compute_dtype: str | None = None,
    selection_mc_correction: str = DEFAULT_SELECTION_MC_CORRECTION,
    host_sum: HostSum | None = None,
    log_mu_table: LogMuTable | str | os.PathLike | None = None,
) -> BoundAnalysis:
    """Bind an analysis to its GW stores and return the jitted log-likelihood.

    ``compute_dtype`` is opt-in. ``None`` (default) and ``"float64"`` bind the
    float64 program. ``"float32"`` evaluates the per-sample PE and selection
    weights in float32 (the per-sample columns are rounded to float32 here, at
    bind time) and returns each per-sample log weight as float64, so every
    reduction (log-sum-exp, Monte-Carlo variances, ``N_eff``, soft guard,
    final sum) stays float64; per-proposal grids are computed in float64. The
    float32 likelihood is value-only (for gradient-free samplers): taking its
    gradient raises ``TypeError``. It is available for spectral,
    incomplete-catalog and field-weighted (``catalog_sky_weighting="field"``,
    no catalog with ``completeness="complete"``) analyses with an isotropic
    angular model and a chi_eff, non-Gaussian-process population; anything
    else raises ``ValueError``. See :mod:`darksirens.likelihood.mixed_precision`.

    ``selection_neff_soft_guard`` is the resolved guard, a bool (``True``: the
    soft penalty); anything else raises ``TypeError``. ``ds.infer`` and
    ``ds.log_likelihood`` take the mode, ``selection_neff_guard``.

    ``selection_mc_correction`` is the form of the selection Monte-Carlo term:
    ``"none"`` (default), ``"farr"`` or ``"heinzel_vitale"``
    (:func:`darksirens.selection.gw.selection_log_correction`); anything else
    raises ``ValueError``.

    ``host_sum`` is opt-in: a :class:`~darksirens.likelihood.host_sum.HostSum`
    evaluates each event's evidence as an average over catalog hosts, drawn
    once here, instead of over its PE samples. It applies to complete-catalog
    analyses with the isotropic float64 program; anything else raises
    ``ValueError``.

    ``log_mu_table`` is opt-in: a
    :class:`~darksirens.selection.log_mu_table.LogMuTable` or the path of a
    table file, read in place of the sum over ``injections``, which must then
    be omitted. It applies to spectral, incomplete-catalog, and
    complete-catalog analyses whose sampled parameters are all axes of the
    table, whose prior it spans, and whose fixed values and settings it
    records; anything else raises ``ValueError``. The injection attributes it
    records are checked against ``events`` as an injection file's are. A
    ``theta`` outside the table raises ``ValueError`` when the binding is
    called eagerly and gives ``-inf`` when it is traced. The table's errors set
    the ``N_eff`` that the guards and ``selection_mc_correction`` read.
    """
    if not isinstance(analysis, Analysis):
        raise TypeError("analysis must be the Analysis returned by ds.model")
    if not isinstance(events, GWStore):
        raise TypeError("events must be the GWStore returned by ds.load_events")
    if log_mu_table is not None:
        if injections is not None:
            raise ValueError(
                "injections must be omitted when a log_mu_table supplies the "
                "selection integral"
            )
        log_mu_table = _resolve_log_mu_table(analysis, log_mu_table)
        n_axes = len(log_mu_table.labels)
        if n_axes > MAX_RECOMMENDED_AXES:
            warnings.warn(
                f"the log mu table has {n_axes} axes (more than {MAX_RECOMMENDED_AXES}): "
                f"each likelihood call reads {2**n_axes} corners of two grids and "
                "the interpolation error is hard to control in so many dimensions; "
                "consider summing over the injections instead",
                UserWarning,
                stacklevel=2,
            )
        injections = _placeholder_selection(events, log_mu_table)
    if not isinstance(injections, SelectionStore):
        raise TypeError(
            "injections must be the SelectionStore returned by ds.load_injections"
        )
    selection_neff_soft_guard = _soft_guard_flag(selection_neff_soft_guard)
    selection_mc_correction = check_selection_mc_correction(selection_mc_correction)

    required = required_fit_columns(analysis)
    if compute_dtype is not None:
        from darksirens.likelihood.mixed_precision import resolve_compute_dtype

        compute_dtype = resolve_compute_dtype(compute_dtype)
        if compute_dtype is not None:
            # Refuse an unsupported analysis before any store work.
            _require_compute_dtype_support(
                analysis,
                compute_dtype,
                spin_block=any(name in COMPONENT_SPIN_DATASETS for name in required),
            )
    # The opt-in pairing m1 grid clamps above its ceiling; size and check it
    # against this model's support once, here, before any likelihood traces.
    ensure_pairing_grid_covers(
        analysis.population.model_name,
        shared_beta=analysis.population.shared_beta,
        shared_spin=analysis.population.shared_spin,
        shared_gamma=analysis.population.shared_gamma,
    )
    _require_store_basis(events, required, kind="PE")
    _require_store_basis(injections, required, kind="selection")
    # A selection store may carry no sky positions; only an analysis that never
    # reads them binds it.
    sky_use = _injection_sky_use(analysis)
    if sky_use is not None:
        require_selection_sky(injections, sky_use)
    selection_nz = _bind_selection_nz(analysis)
    if selection_nz is not None:
        _warn_kernel_wider_than_nz_bins(analysis, selection_nz)
    # Per-store gates only compare each file against the model. The pairing
    # contract is what makes numerator and denominator the same estimand.
    require_matching_contract(events, injections)
    warn_pair_cosmology(events, injections)

    model_operands = None
    views = None
    lowp = {}
    if events.n_events < 1 or events.nsamp < 1:
        raise ValueError("events store must contain at least one event and sample")
    if injections.ndraw <= 0:
        raise ValueError("selection store ndraw must be positive")
    n_live = int(np.count_nonzero(np.asarray(injections.prior_wt) > 0.0))
    if injections.ndraw < n_live:
        raise ValueError(
            f"selection store ndraw={injections.ndraw} is smaller than its {n_live} "
            "detected injections; ndraw counts every generated injection, so the "
            "detected set and the draw count come from different campaigns"
        )

    if isinstance(analysis.redshift, SpectralRedshift):
        pe_pixels = np.zeros_like(np.asarray(events.columns["dL"]), dtype=np.int32)
        sel_pixels = np.zeros_like(
            np.asarray(injections.columns["dL"]), dtype=np.int32
        )
        catalog = None
        cache = None
        z_depth = None
    elif isinstance(analysis.redshift, BrightRedshift):
        if len(analysis.redshift.counterparts) != int(events.n_events):
            raise ValueError(
                "bright sirens require exactly one counterpart per GW event: "
                f"got {len(analysis.redshift.counterparts)} counterpart(s) for "
                f"{events.n_events} event(s)"
            )
        global_pe = ang2pix_ring(
            analysis.redshift.nside,
            events.columns["ra"],
            events.columns["dec"],
        )
        catalog, pe_pixels = _bright_pixel_view(analysis.redshift.nside, global_pe)
        sel_pixels = np.zeros_like(
            np.asarray(injections.columns["dL"]), dtype=np.int32
        )
        cache = None
        z_depth = None
    elif isinstance(analysis.redshift, FieldCatalogMixtureRedshift):
        pe_pixels, sel_pixels, model_operands = _bind_mixture(
            analysis, events, injections, normalise_single=selection_neff_soft_guard
        )
        catalog = None
        cache = None
        z_depth = None
    else:
        catalog_store = analysis.catalog
        # A survey depth outside (0, grid end] is refused for every completeness.
        check_survey_depth(catalog_store.z_depth, z_max=_ZMAX)
        global_pe = ang2pix_ring(
            catalog_store.nside, events.columns["ra"], events.columns["dec"]
        )
        # The catalog n(z) selection prior places no injection in a pixel, so
        # the catalog view holds the PE pixels only.
        global_sel = (
            np.empty(0, dtype=np.asarray(global_pe).dtype)
            if sky_use is None
            else ang2pix_ring(
                catalog_store.nside,
                injections.columns["ra"],
                injections.columns["dec"],
            )
        )
        # z_max: a real galaxy beyond the redshift grid, in any row of the
        # store, is refused here (validate_catalog says why).
        views = compact_pe_selection_catalog(
            catalog_store.catalog, global_pe, global_sel, z_max=_ZMAX
        )
        # The lower edge depends on the kernel width: a real galaxy too far
        # below z = 0, in effective widths, is refused or warned about.
        check_kernels_below_zero(catalog_store.catalog, *_sigma_kde_range(analysis))
        catalog = _jax_catalog(views.catalog)
        # Opt-in (kernel_layout="galaxy_list", darksirens.catalog.settings):
        # the compact view carries the list of its real galaxies, and the
        # per-galaxy kernel normaliser runs over that list only.
        if (
            isinstance(analysis.redshift, IncompleteCatalogRedshift)
            and catalog_evaluation_settings().kernel_layout == "galaxy_list"
        ):
            catalog = with_galaxy_index(catalog)
        # Opt-in (kernel_window, darksirens.catalog.settings): each sample's
        # kernel sum runs over a redshift window of its row, sized here.
        catalog = _with_kernel_window(analysis, catalog)
        pe_pixels = views.pe_sample_to_row
        sel_pixels = (
            np.full(np.shape(injections.columns["dL"]), -1, dtype=np.int32)
            if sky_use is None
            else views.selection_sample_to_row
        )
        selection_completeness = (
            isinstance(analysis.redshift, IncompleteCatalogRedshift)
            and analysis.redshift.selection is not None
        )
        # completeness="selection" reads no observed-density cache.
        cache = (
            build_observed_density_cache(catalog)
            if isinstance(analysis.redshift, IncompleteCatalogRedshift)
            and not selection_completeness
            and analysis.redshift.count_ratio == "row"
            else None
        )
        if getattr(analysis.redshift, "count_ratio", "row") in _POOLED_COUNT_RATIOS:
            # Pooled (the default): one pooled curve from every row of the store, and the
            # compact rows' coverage.
            pooled = _pooled_count_ratio_cache(analysis.redshift, analysis.redshift)
            cache = pooled._replace(
                row_fraction=jnp.asarray(
                    _compact_rows_of(
                        pooled.row_fraction, catalog_store.catalog, views.catalog
                    )
                )
            )
        if selection_completeness and analysis.redshift.row_fraction is not None:
            model_operands = {
                "row_fraction": jnp.asarray(
                    _compact_rows_of(
                        analysis.redshift.row_fraction, catalog_store.catalog, views.catalog
                    )
                )
            }
        z_depth = catalog_store.z_depth

    host_draws = None
    if host_sum is not None:
        host_draws = _bind_host_sum(analysis, host_sum, events, views, compute_dtype)
    kernel_pin = (
        None if catalog is None else _build_kernel_pin(analysis, catalog, z_depth)
    )
    if model_operands is not None:
        lowp["model_operands"] = model_operands
    gw_pe = _make_runtime_event(events, pe_pixels, required)
    gw_selection = _make_runtime_event(
        injections,
        sel_pixels,
        required,
        sky=all(name in injections.columns for name in SKY_DATASETS),
    )
    if compute_dtype is not None:
        from darksirens.likelihood.mixed_precision import cast_event

        gw_pe = cast_event(gw_pe, compute_dtype)
        gw_selection = cast_event(gw_selection, compute_dtype)
        lowp["compute_dtype"] = compute_dtype
    return BoundAnalysis(
        analysis=analysis,
        gw_pe=gw_pe,
        gw_selection=gw_selection,
        n_events=int(events.n_events),
        nsamp=int(events.nsamp),
        n_draw=float(injections.ndraw),
        required_fit_columns=required,
        catalog=catalog,
        observed_density_cache=cache,
        z_depth=z_depth,
        selection_neff_soft_guard=selection_neff_soft_guard,
        max_likelihood_variance=float(max_likelihood_variance),
        selection_mc_correction=selection_mc_correction,
        sel_batch_size=sel_batch_size,
        pe_event_block=pe_event_block,
        kernel_pin=kernel_pin,
        host_sum=host_sum,
        host_draws=host_draws,
        log_mu_table=log_mu_table,
        selection_nz=selection_nz,
        **lowp,
    )


__all__ = [
    "BoundAnalysis",
    "DecodedParameters",
    "bind_analysis",
    "decode_parameters",
    "required_fit_columns",
]
