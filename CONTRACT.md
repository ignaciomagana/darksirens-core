# darksirens core contract

## Role

This repository builds the Python distribution and import package `darksirens`.
It owns the reusable hierarchical population and siren-inference kernel.

Frozen reconstruction reference:

```text
ignaciomagana/darksirens@c042527238bd71421b792936bc48c3b815b90d6d
```

Existing mature behavior is moved only after fixed-coordinate parity against
that reference. Architecture and science are not changed simultaneously during
migration.

## Dependency direction

Future companion packages may import core:

```text
darksirens-surveys  -> darksirens
darksirens-lss      -> darksirens
darksirens-lensing  -> darksirens
```

Core must never import a companion package. LSS and lensing companions must not
depend on the survey companion merely to use core inference primitives.

## Core ownership

Core owns:

- JAX cosmology, distance interpolation and volume factors;
- standardized GW posterior/injection contracts and loaders;
- population models, including optional GP models and component-spin bases;
- reusable angular source-population models;
- standardized ordinary galaxy-catalog runtime;
- ordinary redshift kernels, completeness and host weights;
- bright-siren counterpart objects;
- GW selection integrals and reliability diagnostics;
- spectral, dark, complete-catalog and bright hierarchical likelihoods;
- parameter/prior assembly and joint-prior transforms;
- TinyNS, Dynesty and NumPyro execution adapters;
- checkpoint/result/provenance primitives;
- explicit specialized-analysis seams described below.

Core does not own:

- native DESI/KIBO/Legacy/GLADE schemas, masks, depth-map construction, raw
  survey ingestion/weights or survey selection fitting;
- Q/LSS ensembles, latent density fields, galaxy-count likelihoods or
  multitracer state (core owns the generic field-weighted mixture of
  standardized catalogs, `catalog_sky_weighting="field"`, and its
  missing-host extension point; tracer likelihoods, Q tables and member
  provenance stay in the LSS companion);
- lensing-specific physical state, partitions, marks or likelihoods;
- campaign-specific command glue;
- a generic plugin registry or `universe_model` switchboard.

## Frozen package-root API

The ordinary package-root surface (`darksirens.__all__`) is:

```python
__version__
configure_jax_runtime
Cosmology
Population
Counterpart
ParameterPlan
InferenceTarget
load_events
load_injections
load_catalog
model
decode_parameters
log_likelihood
infer
save_result
```

Typical ordinary usage is:

```python
import darksirens as ds

events = ds.load_events("pe.h5")
injections = ds.load_injections("selection.h5")
catalog = ds.load_catalog("catalog.h5")

analysis = ds.model(
    cosmology=ds.Cosmology(H0=(20.0, 140.0), Om0=0.3075),
    population=ds.Population("brokenpowerlaw+2peaks", fixed="gwtc5"),
    catalog=catalog,
)

result = ds.infer(
    analysis,
    events=events,
    injections=injections,
)
```

Ordinary users should not need low-level GW event structs, catalog internals,
parameter decoders or sampler adapters. `decode_parameters` is the one decoder
on the root surface: it is for companions and diagnostics that need the
physical parameters behind a coordinate vector (see "Parameter decoding"
below). `log_likelihood(analysis, *, events, injections=None, ...)` returns the
bound likelihood `infer` samples (a callable `theta -> log L`, a
`BoundAnalysis`), bound through the same code path with the same eight
likelihood options; `selection_neff_guard="auto"` is the hard guard there.
`save_result(path, result, *, labels=None)` writes an `infer` result through
`atomic_result_hdf5` and `write_dead_point_datasets`
(`darksirens.io.results.save_result` documents the layout).

### Public option contract

- `Cosmology` accepts `Om0`, `w0` and `wa` only inside the tabulated
  distance-grid support, closed intervals with float64 endpoints: `w0`
  [-2.25, 0.25], `wa` [-2.5, 2.5] and `Om0` [0.15749999999999997,
  0.45749999999999996] (`0.3075 -/+ 0.15` as computed; the literal 0.1575 is
  inside and 0.4575 is outside, where the table is NaN). `H0` rescales the
  table analytically and has no grid bound, but must be positive: a fixed
  `H0` and the lower bound of an `H0` prior must be > 0. Values and bounds
  must be real numbers (NumPy scalars and 0-d arrays included; booleans and
  strings raise `TypeError`). Out-of-grid values or bounds raise at
  construction.
- `Population(name, fixed={parameter: value, ...})` fixes only the named
  population parameters, at the given values, and samples the rest. A key is
  the model's label (`analysis.parameters.population_labels`) or its ASCII name
  where the model declares one (`"PL.alpha"`). `model(..., fixed_survey={name:
  value})` does the same for the survey parameters of a catalog analysis
  (`log10n0`, `delta`, `sigma_kde`; no `log10n0` for `completeness="complete"`)
  and is refused for spectral and bright sirens. Unknown names raise
  `ValueError`. A value outside the parameter's prior bounds (inclusive)
  raises `ValueError` naming the parameter, the value and the bounds, unless
  `model(..., allow_out_of_prior=True)`: that accepts it, in either block, and
  warns (`UserWarning`) once per such value. Fixed parameters leave
  `ParameterPlan.labels`; `ParameterPlan.fixed_population_values`,
  `ParameterPlan.fixed_survey` and `ParameterPlan.allow_out_of_prior` record
  them, the bound likelihood reads them as constants, and
  `parameter_plan_semantic(plan)` in `darksirens.inference.run_fingerprint`
  puts them in a run fingerprint. Fixing one member of a joint prior pair
  warns: the other member keeps the likelihood-side rejection. Fixed values
  that violate a model's joint prior constraint (for example
  `lambda_0 + lambda_1 <= 1`), or leave the pair's sampled member no prior
  support, raise `ValueError` with or without `allow_out_of_prior`.
- `Population(name, priors={parameter: (lower, upper), ...})` replaces the
  uniform prior bounds of the named sampled population parameters, keyed like
  `fixed=`. A parameter whose prior is not uniform, one that is also fixed,
  or a fixed population preset raises `ValueError`, and so do bounds that
  leave a joint prior constraint of the model no support (for example lower
  bounds on `lambda_0` and `lambda_1` that sum to 1 or more). Bounds that
  only cut into a constraint's region are sampled with likelihood-side
  rejection, with the same warning as other non-default bounds.
- `load_catalog` reads an optional `pixel_ids` dataset, each row's global
  HEALPix id, for a catalog file that holds a subset of pixels. The ids must
  be distinct integers in `[0, 12 * nside**2)`, or the load raises
  `ValueError`. Without the dataset row `r` is pixel `r`.
- `model(..., selection_z_horizon=z, pop_z_horizon=z)` (default `None` for
  both): `selection_z_horizon` is a detection horizon, `P_det(z) = 0` beyond
  it, applied to the selection integral only. `pop_z_horizon` removes the
  population beyond it from the PE numerator and the selection integral
  alike. A sample's redshift is taken at the proposal cosmology. Both apply
  to spectral, incomplete-catalog, and complete-catalog analyses and to a
  host-density target built on a spectral one. Bright sirens and
  `catalog_sky_weighting="field"` raise `ValueError`. A value that is not a
  real number raises `TypeError`. Set horizons are recorded in
  `ParameterPlan.z_horizons` and change the run fingerprint.
- `model(..., kernel_pin="auto"|"off")` (default `"auto"`): an
  incomplete-catalog analysis that samples none of `Om0`, `w0`, `wa`, `delta`,
  `sigma_kde` (`H0` may be sampled) evaluates the per-galaxy catalog kernel
  quadrature once, at bind time, at `H0_ref = 67.74`, and each call adds the
  exact scalar `3 ln(H0 / H0_ref)` to it, as the frozen reference's H0 kernel
  pin does. The likelihood agrees with the per-call quadrature to rounding,
  not bit for bit (on the benchmark fixtures, within 1e-15 relative on the
  total and on each event's log evidence, and 1.2e-13 on the Monte Carlo
  variance diagnostics). `"off"` keeps the per-call
  quadrature, and its bound program is unchanged. `ParameterPlan.kernel_pin`
  and `ParameterPlan.kernel_pin_active` record the setting and whether it
  applies, and `parameter_plan_semantic(plan)` puts both in a run fingerprint.
  The setting has no effect on spectral and bright-siren analyses, nor on a
  conditional complete catalog (`catalog_sky_weighting="conditional"`); under
  `catalog_sky_weighting="field"` it applies to every catalog, complete ones
  included. Each call re-derives eight catalog rows from the live parameters
  and returns `-inf` if they disagree with the pin by more than
  `max(1e-9, 64 eps |value|)` (`KERNEL_PIN_TOL`, `KERNEL_PIN_TOL_EPS`; 1e-9
  wherever `|value| < ~7e4`). A
  `BoundAnalysis` refuses a pin its plan does not admit, or one built for
  another catalog shape (for example after `dataclasses.replace`). The pin
  belongs to the catalog it was built from, and the eight-row check need not
  notice a same-shape catalog that differs elsewhere, so the pin carries a
  digest (`PinnedCatalogKernel.catalog_digest`, `BoundAnalysis.kernel_pin_digest`)
  of the catalog arrays the kernel reads (`zgals`, `dzgals`, `wgals`,
  `ngals`, every byte), the fixed `Om0`, `w0`, `wa`, `delta`, `sigma_kde` and
  `z_depth`, its `H0_ref` and probe rows, and the kernel's static settings.
  A `BoundAnalysis` recomputes it from its own catalog and plan when it is
  made (and unpickled) and refuses a pin whose digest differs, naming both;
  a new catalog needs a new `bind_analysis`. The digest is computed on the
  host and is pytree metadata, never a traced value, and it does not enter
  the tree structure's equality, so a compiled program serves a pin built
  from other data without retracing; the per-call program is unchanged.
- `model(..., completeness="complete", empty_policy="zero"|"volume")`: the
  default `"zero"` is the frozen behavior; `"volume"` is the explicit opt-in
  robustness approximation. `empty_policy` is illegal with any other
  composition.
- `model(..., completeness="complete", selection_redshift_prior="catalog_nz",
  selection_nz_dz=0.005, selection_nz_table=None)` (opt-in; default
  `"catalog"`, the per-pixel catalog prior) weights the injections by the
  catalog's sky-averaged n(z) (`darksirens.selection.catalog_nz`): a
  histogram of `round(z_max / selection_nz_dz)` equal bins, interpolated
  linearly between bin centers, on `[0, z_max]`, `z_max` the smaller set
  redshift horizon, else the catalog's `z_depth`, and zero above. Each galaxy
  is weighted by its weight over the total weight of its pixel, so every pixel
  counts equally, as in the per-pixel prior. The n(z) reads the redshifts as
  exact: binding raises `ValueError` unless `sigma_kde` is fixed and `delta`
  is fixed at 0, and warns (`RuntimeWarning`) when `sigma_kde` combined with
  the largest galaxy redshift error exceeds the bin width. With no
  horizon set, a catalog with galaxies above its `z_depth` raises
  `ValueError`. `selection_nz_table=(z_edges, counts)` supplies the histogram,
  with the same weighting, for a catalog that holds only a subset of the
  survey's pixels (without it the n(z) is that of the loaded pixels); `z_max`
  must be one of its edges. The PE side is unchanged.
  The injections' sky positions are not read, so a selection store without
  `ra` and `dec` binds (an anisotropic angular model still needs them). Any of
  the three options outside a conditional complete catalog raises
  `ValueError`. `ParameterPlan.catalog_model` records the prior with its bin
  width or the table's digest, and so do the run fingerprint and
  `log_mu_table_settings`; the default plan is unchanged.
- `model(..., completeness="selection", selection=..., row_fraction=None)`
  (opt-in) completes an incomplete catalog with an explicit
  magnitude-selection model instead of the per-row count ratio. `selection`
  is a `GaussianMagnitudeSelection`, a `SchechterMagnitudeSelection`
  (`darksirens.selection.catalog`) or its runtime payload mapping
  (`darksirens-catalog-selection-1.0`). Every row's completeness is the radial
  curve `C_sel(z)` (`selection_completion_curves`), times the row's coverage
  fraction when `row_fraction` (one value in [0, 1] per row of the catalog
  store) is given (`selection_completion_curves_with_row_fraction`); the
  kernel, the finite-depth convention and the missing-host budget are the
  incomplete catalog's, and no observed-density cache is built. The survey
  block is `log10n0`, `delta`, `sigma_kde` (with `n0_units`, `fixed_survey`
  and the kernel pin as for `completeness="incomplete"`). The selection
  nuisances (`M0hat`, `sigma_M` for the Gaussian family; `Mstar_hat`, `alpha`
  for the Schechter family) are fixed at the model's values unless
  `survey_priors` names them, which samples them; `m_lim`, `M_faint_offset`
  and the K-correction are never sampled. `ParameterPlan.catalog_model`
  records the selection payload and the row fraction's sha256, and
  `parameter_plan_semantic(plan)` adds it to a run fingerprint (only when it
  is set, so default fingerprints are unchanged). `decode_parameters`
  returns the selection model, with its sampled nuisances in place, as
  `catalog.selection` (`CatalogParameters.selection`, `None` otherwise). On
  the frozen reference's `c_mode="selection"` fixture the likelihood agrees
  with it to 3e-14 (`tools/probe_selection_completeness.py`).
- `selection` may also be a `TabulatedSelection(z, completeness)`
  (`darksirens.selection.catalog`; payload family `"tabulated"` with the two
  keys `z` and `completeness`, lists of floats of equal length): the
  completeness as a table in redshift. `z` are the nodes, strictly increasing
  and not necessarily uniform; `completeness` the values in [0, 1]; the curve
  is linear between nodes and clipped to [0, 1] (`c_sel_tabulated`). It
  enters where `C_sel(z)` does (`selection_curve`), so the row fraction, the
  finite-depth convention, the missing-host budget, the field weighting and
  the mixture (one table per catalog) are those of the other families. No
  cosmological parameter enters it, where the magnitude-selection curves
  depend on `Om0`, `w0` and `wa` through the distance modulus (and not on
  `H0`). It has no nuisance: the survey block is `log10n0`, `delta`,
  `sigma_kde`, and naming a selection nuisance in `survey_priors` is
  refused. Refused with `ValueError`, from the payload and at `model`:
  non-finite nodes or values, values outside [0, 1], nodes not strictly
  increasing, fewer than 2 nodes, unequal lengths; with `TypeError`, entries
  that are not integers or floats (strings such as `"0.1"`, booleans), which
  NumPy would convert. Refused at `model`
  (`validate_selection_coverage`): a first node above the lowest redshift of
  the model grid (0), and a last node below the catalog's `z_depth`, or below
  the top of the model grid for a catalog without one, since the curve is
  then read on the whole grid as the magnitude-selection curves are. The
  table is never extrapolated. The low-level `selection_curve` returns 0
  outside the nodes and does not hold the end values; it performs no
  coverage check itself. `ParameterPlan.catalog_model` records
  the table as `family`, `n_nodes`, `z_min`, `z_max` and `table_sha256` (the
  sha256 of the float64 `z` bytes followed by the `completeness` bytes;
  `selection_record`) in place of the arrays, so two tables give two run
  fingerprints. The records of the other families are unchanged. The frozen
  reference has no such family.
- `model(..., count_ratio=None|"pooled"|"pooled_kernel"|"row",
  count_ratio_window=None)`: the
  estimator of the count-ratio completeness (`completeness="incomplete"`,
  either sky weighting, one value for every catalog of a mixture that runs
  it). The default `None` resolves to `"pooled"` with the window 0.02
  wherever a catalog runs the count ratio, and to an inert `"row"`
  everywhere else; a `count_ratio_window` alone asks for `"pooled"`. This
  default changed on 2026-10-10 (it was `"row"`): a declared divergence from
  the reference, whose parity probes pass `count_ratio="row"` (MIGRATION.md,
  "Pooled count ratio by default"). `"row"` (the legacy estimator, the
  reference's) is unchanged: the
  per-row `clip[S dN_obs / S dN_exp, 0, 1]` with the fixed width
  `SIGMA_SMOOTH = 0.05`; it is biased low where the completeness falls (to
  first order `C + w^2 (C' dlnE/dz + C''/2)`, `E = dN_exp/dz`), and also
  wherever rows are sparse (fine `nside`, low redshift), even at constant or
  unit completeness: the clip at 1 of each row's noisy ratio pulls it low
  (binding warns below 1000 effective galaxies per row at the catalog's
  median redshift). `"pooled"`
  (the default, no reference counterpart) is
  `C_p(z) = f_p clip[R(z), 0, 1]` with
  `R(z) = sum_i G_w(z - z_i) / dN_exp(z_i) / [kappa(z) sum_p f_p]` over the
  real galaxies of every row of the catalog store with `0 < z_i <= z_top`
  (`z_top` the store's `z_depth`, or the end of the grid), `kappa` the kernel
  mass inside `(0, z_top]`, `w = count_ratio_window` (default 0.02) and
  `f_p` the `row_fraction` (accepted with the pooled ratios, otherwise only
  with `"selection"`; 1 for every row without one). Its expectation is the
  kernel mean of `C` for redshifts without errors. Where redshift errors are
  comparable to `z` near `z = 0`, the ratio exceeds 1 there and the clip
  removes the missing hosts (binding warns where it exceeds the
  `"pooled_kernel"` ratio by more than the factor 1.5).
  `"pooled_kernel"` (opt-in) counts each galaxy through its redshift kernel
  (width `max(dz_i, 1e-4)`; `sigma_kde` is not included) instead of its
  point redshift (`build_pooled_count_ratio_cache(..., redshift_errors=True)`);
  its expectation is the kernel mean of the catalog's own host density over
  `dN_exp`, so for a catalog that carries no host information the observed
  and the missing hosts add up to `dN_exp`. A row whose `row_fraction` is 0
  must hold no galaxy: refused for the pooled ratios, warned for
  `completeness="selection"` (whose values are the reference's). The cache
  records its depth (`PooledCountRatioCache.z_top` and `depth`), and the
  completion curves refuse it, or are NaN, at another
  `CatalogParameters.z_depth`. It is built at bind
  (`catalog.completeness.build_pooled_count_ratio_cache`) as one `(N_z, N_z)`
  operator, linear in `z^2 / dN_exp` at the proposal (galaxies binned in
  `1e-4` in redshift, `1/dN_exp` interpolated linearly between grid nodes),
  plus one coverage value per row; it replaces the `(N_rows, N_z)`
  observed-density cache, which is not built. Assembly, depth convention
  and the missing-host budget are those of the row-fraction selection
  completeness (grid and gathered forms), and the field normaliser is the
  direct form. Binding refuses fewer than 100 effective galaxies (Kish) under
  the kernel at the catalog's median redshift, and warns below 1000, for
  galaxies at `z <= 0`, and for more than 10% galaxy-free rows without a
  `row_fraction`. `count_ratio_window` with `"row"`, and a pooled ratio
  without a count-ratio catalog, are refused; the window is a real number
  of at least the histogram bin width 1e-4. `ParameterPlan.catalog_model`
  records `count_ratio`, `count_ratio_window` and the row fraction's sha256
  only for a pooled ratio: a default count-ratio plan records them, and an
  explicit `"row"` gives the plan and fingerprint of the default before 2026-10-10.
  The low-level functions (`completion_curves`, `build_completion_state`,
  `build_observed_density_cache`, the likelihoods given no cache or an
  `ObservedDensityCache`) keep the per-row estimator; they select the pooled
  one only when given a `PooledCountRatioCache`.
- `model(..., catalog_sky_weighting="conditional"|"field",
  field_normalizer=None)`: the default `"conditional"` is the frozen
  per-row normalization (one catalog). `"field"` (opt-in) keeps each row's
  host mass and divides by the catalog's survey-global total
  `Z_k = sum_p [N_obs,p m_p + N_miss,p]` over every row of its sky
  (`darksirens.catalog.mixture`). `catalog` may then be a list of `K >= 1`
  catalog stores, each holding every row of its own HEALPix sky (different
  `nside` are allowed): a GW sample's host density is
  `sum_k w_k n_k(z | p_k) / Z_k` with `n_k` the field numerator at its row
  `p_k` of catalog k, for PE samples and injections alike. With one catalog
  `Z_1` cancels from the likelihood and is evaluated only under the soft
  Neff guard, whose wall reads the selection integral normalised by `Z_1`
  (the binding then holds the catalog's full sky); the value is the field
  host-density seam's, to rounding. `mixture_density="pixel"|"steradian"`
  (two or more catalogs; default `"pixel"`, the reference's convention)
  says what each branch `n_k / Z_k` is per: `"pixel"` the host probability
  of the sample's row, so with different `nside` the weights act as
  `w_k A_k / sum_j w_j A_j` (`A_k` the pixel area) and `ds.model` warns
  unless `mixture_density` is given; `"steradian"` (opt-in) multiplies
  branch k by `A_min / A_k`, so the weights are host fractions whatever the
  `nside`. With equal `nside` the two are the same bit for bit;
  `ParameterPlan.catalog_model` records `"steradian"` only. `completeness`
  is one value for every catalog or a list with one entry per catalog:
  `"incomplete"` (the count ratio), `"selection"` or `"complete"` (`n_k = N_obs,p p_cat(z | p)`, no missing
  hosts and no survey depth, `Z_k = sum_p N_obs,p`: the reference's field
  convention of `universe_model="dark_sirens_complete"`); a list of equal
  entries is the one value (same plan and fingerprint). `selection` and
  `row_fraction` are lists with one entry per catalog, `None` for a catalog
  that does not run `"selection"`. Catalog 1's survey labels are
  `log10n0`, `delta`, `sigma_kde` (plus selection nuisances named in
  `survey_priors`; a complete catalog has no `log10n0`), catalog `k >= 2`'s
  carry the suffix `_c{k}`, and the
  weights are the stick-breaking coordinates `fcat_2 .. fcat_K` after the
  survey blocks, `fcat_m ~ Beta(1, K - m + 1)` on [0, 1] (uniform on the
  simplex; `w = (1 - fcat_2, fcat_2)` at `K = 2`), the frozen reference's
  labels, priors and order; `fixed_survey` and `survey_priors` take these
  labels (`fixed_survey` may fix a weight). `field_normalizer` is one value
  or one per catalog; `"auto"` (the default) is chosen per catalog: the
  `"moments"` form of `Z_k` for the selection completeness (one curve,
  exact) and the `"direct"` form (every full-sky row's curves, row blocked)
  for the count ratio, the only exact form there, and for a complete catalog
  (its galaxy count); `"moments"` with the count ratio or a complete catalog
  is refused. `compute_dtype="float32"` is refused with a complete catalog
  (as for the conditional complete catalog), and a missing-host extension
  is not called for one. `host_mass="count"|"weight"` is what a row's host
  mass is: `"count"` (the default, the reference's convention) is the row's
  galaxy count, with the galaxy weights sharing it inside the row;
  `"weight"` (opt-in, no reference counterpart) is the sum of the row's
  galaxy weights `W_p`, so `n_k = W_p p_cat(z | p)` and `Z_k = sum_p W_p`. It
  is one value for every catalog, requires every catalog to be
  `"complete"`, and is refused with `"incomplete"`, `"selection"` and the
  conditional weighting. The row sums are taken once at bind from the stored
  weights (real slots only) and are data operands of the binding
  (`CatalogMixtureComponent.compact_row_weight`, `full_row_weight`).
  `ParameterPlan.catalog_model` records `host_mass` only when it is
  `"weight"`. The kernel pin applies per
  catalog, to its compact view and (with a survey depth) its full sky, when
  `Om0`, `w0`, `wa` and its own `delta`, `sigma_kde` are fixed; each pin's
  catalog digest is checked against its view when the binding is made. A
  conditional analysis given `K >= 2` catalogs is refused. `compute_dtype="float32"`,
  the `missing_density`, `kernel_layout` and `kernel_window` settings (the
  window on each compact view), `n0_units`, the
  soft and hard guards and the layout options apply as for the ordinary
  incomplete catalog. `decode_parameters` returns
  `CatalogMixtureParameters(components, log_weights)` as `catalog` (one
  `CatalogParameters` per catalog with its store's `z_depth`) and refuses an
  explicit `z_depth`. `ParameterPlan.catalog_model` records the weighting,
  completeness, number of catalogs, normaliser, per-catalog pin activity,
  selection payloads and row-fraction digests. On the frozen reference's
  `darksiren_log_likelihood(..., catalog_sky_weighting="field",
  n_catalogs=K)` the likelihood agrees to 3e-14
  (`tools/probe_catalog_mixture.py`; on split mock T, 72 points, 3e-14),
  including mixtures of count-ratio and selection catalogs (the reference's
  per-catalog `SurveyParams.c_mode`) and every-catalog-complete mixtures; it
  cannot express a mixture of complete and incomplete catalogs.
- `model(..., per_catalog_population={k: [parameter, ...]})` (opt-in, a
  field-weighted mixture of `K >= 2` catalogs only): catalog `k` (`2 <= k <=
  K`) carries its own copy of the named population parameters (labels or
  ASCII names), labelled `"<label>_c{k}"`, with the base parameter's prior
  bounds and kind; every entry not named is catalog 1's (the analysis's
  population), so a sampled base width is shared. The copies sit after the
  survey blocks and before the weights, catalog by catalog in model order. A
  joint constraint of the model whose members are all copied is applied to
  the copies. Each catalog's population multiplies its own branch, for PE
  samples and injections alike: `log w = logsumexp_k [log w_k + log p_pop(theta
  | L_k) + log n_k - log Z_k] - log J - log pi`, so `mu = sum_k w_k
  alpha_k(L_k)`. `decode_parameters` returns the K vectors as
  `catalog.populations` (`CatalogMixtureParameters.populations`, `None`
  otherwise; catalog 1's is `population`). `ParameterPlan.catalog_population`
  and `n_catalog_population` record the blocks, and `parameter_plan_semantic`
  adds them only when set. `compute_dtype="float32"` is supported. Against the
  reference's tracer-dependent blocks (legacy af896ca, replayed onto c042527)
  the likelihood agrees to 3e-14 (`tools/probe_catalog_population_blocks.py`).
- `model(..., survey_priors={label: prior})` (opt-in) sets the prior of named
  survey parameters of a catalog analysis: `(lower, upper)` or
  `("uniform", lower, upper)`, a normal `("normal", loc, scale)` truncated to
  the parameter's default bounds, or `("normal", loc, scale, lower, upper)`.
  The defaults are uniform: `log10n0` [-4, -1], `delta` [-3, 3], `sigma_kde`
  [0, 0.05], and for the selection nuisances `M0hat` [-23, -18], `sigma_M`
  [0.05, 3], `Mstar_hat` [-23, -18], `alpha` [-1.9, 0]. Lower bounds may not
  reach `sigma_kde < 0`, `sigma_M <= 0` or `alpha <= -2`. A parameter cannot
  be both fixed and given a prior; unknown labels raise. The bounds and prior
  kinds are part of the plan, so a run fingerprint changes with them.
- `infer(..., sampler=None)`: `None` is `"dynesty"` (since 2026-10-05; it was
  `"tinyns"`). Dynesty is the `dynesty` extra; without it the default raises
  `ImportError` naming `sampler=` and the extra for any plan with free
  parameters, after the argument checks and before anything is bound. It
  never falls back to another backend. A plan with no free parameters needs
  no sampler and is never refused.
- `infer(..., dynesty_diagnostics_interval=seconds,
  dynesty_diagnostics_overwrite=True|False)`: the refresh period of the
  Dynesty run and trace plots (default 600; must be > 0), and whether each
  refresh replaces one `runplot.pdf`/`traceplot.pdf` pair instead of writing
  a numbered pair (default `False`).
- `infer(..., guard_report=True|False|n)` (ordinary analyses, and an
  `InferenceTarget` that exposes what the report reads; see the
  `InferenceTarget` seam) evaluates the bound likelihood's diagnostics
  (`return_diagnostics=True`, in a separately jitted program) at `n` prior
  draws (32 for `True`) from an RNG of its own seeded from the sampler
  `seed`, before sampling. `result["guard_report"]` records `n_draws`,
  `guard_mode`, `max_likelihood_variance`, `guarded`, `guarded_fraction`,
  `fired` (per guard, `"selection_neff"` or `"pe_mc_variance"`: `count`,
  `fraction` and the `ranges` `{label: [min, max]}` of the draws where it
  fired), `probed_ranges`, `selection_mc_correction` unless the likelihood
  states `"farr"` (the form it states, or `"unstated"` for a target that
  states none; a report without the key is a `"farr"` binding's or target's,
  one from before the form existed, or one core wrote from 2026-10-31, when
  its default became `"none"`, to 2026-11-07 for a target that stated no
  form, which may come from a run of `"none"`), and, when some draw is
  non-finite with no
  guard firing, `non_finite_other`. One `UserWarning` is emitted when more than 5%
  of the draws are guarded. The bound likelihood, its program and the
  sampler's RNG streams are unchanged; `guard_report` never enters the
  sampler options or the run fingerprint.
  A binding with a `log_mu_table` has no coverage check and no
  `selection_coverage`: a table inherits the coverage of the injections it was
  built from. Its report records `log_mu_table`: the table's `sigma_log_mu`
  and `sigma_nats` (`N_obs` times `sigma_log_mu`). Calling
  `selection_coverage` on such a binding raises `ValueError`.
- `infer(..., selection_neff_guard="auto"|"hard"|"soft",
  max_likelihood_variance=None, sel_batch_size=None, pe_event_block=None,
  compute_dtype=None, selection_mc_correction=None,
  host_sum=None, log_mu_table=None)` are likelihood options,
  never sampler options. `auto` resolves to `soft` for NumPyro and `hard`
  otherwise. They are refused for an `InferenceTarget`.
  `selection_mc_correction` is the form of the selection Monte-Carlo term:
  `"none"` (what `None` gives, the point estimate), `"farr"`
  (`+N(N+3)/(2 N_eff)`, the default before 2026-10-31 and the frozen
  reference's only form) or `"heinzel_vitale"` (`-N(N+1)/(2 N_eff)`, selection
  `N_eff` only, not frozen under the soft guard). The guards are the same in
  all three. An
  unknown value raises `ValueError` at bind time. Every other keyword must be a sampler option some core
  backend reads (`_SAMPLER_DEFAULTS`, the backend options and TinyNS's
  `tinyns_<setting>`); anything else, `bind_analysis`'s
  `selection_neff_soft_guard` and the command-line names `resume` and
  `checkpoint_interval` included, raises `TypeError` before anything is
  bound, naming `infer`'s spelling or the closest match.
- `infer(..., host_sum=None|HostSum)` (and `log_likelihood`, `bind_analysis`)
  evaluates each event's evidence as an average over catalog hosts instead of
  over its PE samples (`darksirens.likelihood.host_sum`). Each event's
  `HostSum.n_draw` hosts are drawn once, when the analysis is bound, from the
  sky rows of the event's PE samples and the redshifts its PE distances,
  widened by 4 kernel widths, reach anywhere in the cosmology prior (below
  `pop_z_horizon` if one is set). A host is drawn in proportion to the
  `1/p_pe`-weighted fraction of the event's PE samples in its row times its
  share of the row's catalog weight. A host is compared with the PE samples of
  its own row only, so each row keeps its own distribution of PE distances,
  masses, and spins. A host's weight is the PE distance density of its row at
  the host's distance, a Gaussian KDE of width `HostSum.bandwidth` times the
  `1/p_pe`-weighted standard deviation of all the event's PE distances, with
  the population model evaluated at the host's redshift; the kernel smooths
  the PE distance posterior by that width. The variance of each log evidence
  adds the Monte-Carlo errors of the PE samples and of the host draws. Binding
  warns (`RuntimeWarning`) when an event has no host in its redshift window.
  The galaxy redshifts are read as exact in both terms, so binding raises
  `ValueError` unless the analysis is a complete catalog with
  `empty_policy="zero"`, `selection_redshift_prior="catalog_nz"`, `delta` and
  `sigma_kde` fixed at 0, and no galaxy redshift errors, with an isotropic
  angular model and `compute_dtype=None`. An `InferenceTarget` raises
  `TypeError`. A binding rebuilt with `dataclasses.replace` is checked the
  same way. It can be combined with a `log_mu_table` built under the same
  analysis.
- `infer(..., log_mu_table=None|LogMuTable|path)` (and `log_likelihood`,
  `bind_analysis`) reads `log mu` and its `N_eff` from a table
  (`darksirens.selection.log_mu_table`) instead of the injections, which must
  be omitted. Without a table `injections` is still required. The table applies
  to spectral, incomplete-catalog, and complete-catalog analyses and is refused
  for bright and field-weighted ones and for an `InferenceTarget`. Every
  sampled parameter must be an axis, the table must span the prior, and its
  `fixed` must record every other parameter the analysis holds fixed, at the
  same value to a relative 1e-9. Its `settings` (`log_mu_table_settings`: the
  population model, the type of analysis, the catalog's content and settings,
  the redshift horizons, the angular model, and the numerical settings of the
  run fingerprint) must equal the analysis's. Its `injection_attrs` are checked
  against the events as an injection file's attributes are. Outside the
  table an eager call raises `ValueError`. Traced evaluation, including the
  samplers' route through `as_pytree_callable`, gives `-inf`. A table with
  more than 4 axes warns when it is bound. The table's errors give
  `N_eff = 1 / (interp(log_mu_err^2) + interp_err^2)`, which the guards and
  `selection_mc_correction` read as they read an injection `N_eff`. The
  interpolation error `interp_err` therefore counts as Monte-Carlo error
  there. A table must record its `injection_attrs`. A saved result's
  `likelihood_options` states the table's digest.
  A table file (HDF5, `save_log_mu_table`) holds the datasets `labels`,
  `nodes/0`, `nodes/1`, ... (one per label), `log_mu`, and `log_mu_err`, and
  the attributes `format_version` (`darksirens-log-mu-table-1.0`),
  `interp_err`, and `fixed` (a JSON object), the dataset `settings` (a JSON
  object), and the group `injection_attrs`, whose attributes are those of the
  injection file. A malformed file raises `ValueError`.
  `darksirens.selection.log_mu_table_builder.build_log_mu_table(analysis, *,
  injections, nodes)` builds a table from injections, without events, and fills
  in every record. Its `interp_err` is the largest interpolation error found at
  the centers of up to `n_check` grid cells, not a bound.
- `bind_analysis` refuses a catalog whose real galaxies (the first `ngals`
  slots of a row; padding is never read) cannot be represented by the
  redshift kernel. A real redshift above the top of the redshift grid
  (`DARKSIRENS_ZMAX`, default 5) raises `ValueError`; one at the top or
  below it is accepted whatever its width, including above a survey depth. A
  real redshift more than 5 effective widths
  (`max(sqrt(dz**2 + sigma_kde**2), sigma_eff_floor)`, with the active
  `configure_catalog_evaluation` floor, `1e-4` by default) below zero raises `ValueError`
  when that holds at the largest `sigma_kde` of the analysis, and emits a
  `UserWarning` when it holds only for part of a sampled `sigma_kde` prior.
  Negative redshifts within that reach are accepted. The checks run where
  the grid and the width are known, at bind; `validate_catalog(z_max=...)`
  and `darksirens.catalog.redshift.check_kernels_below_zero` are the host
  functions, and a caller that compacts a catalog itself
  (`compact_catalog`, `compact_pe_selection_catalog`) gets the first only
  by passing `z_max`.
- `bind_analysis(..., compute_dtype=None|"float64"|"float32")`: `None` and
  `"float64"` are the default float64 program, unchanged bit for bit (the
  option is not even passed to the likelihood). `"float32"` rounds the
  per-sample columns to float32 at bind time and evaluates the per-sample PE
  and selection log weights in float32. Each weight is returned as float64, so
  the log-sum-exp reductions, Monte-Carlo variances, `N_eff`, soft guard and
  final sum stay float64. Per-proposal grids (distance table, comoving volume,
  catalog kernel normalisers and completeness curves) are computed in float64.
  The float32 likelihood is value-only: differentiating it raises `TypeError`
  (float32 population densities underflow in the tails, where reverse-mode
  derivatives are NaN), and `infer(..., sampler="numpyro")` refuses it.
  It is refused with a `ValueError` for bright and complete-catalog analyses,
  anisotropic angular models, component-spin populations and every
  Gaussian-process population (`population/gp.py`): the GP covariance algebra
  stays float64 (`cond(K)` reaches 5e5-2e7), so float32 gains nothing there,
  and binned GP models showed the largest float32 shifts.
- Run fingerprints record the likelihood options that can change the
  likelihood value: `core_numerics_semantic(bound)` (in
  `darksirens.inference.run_fingerprint`) adds a `"likelihood_options"`
  entry with a non-default `compute_dtype`, `max_likelihood_variance`,
  `selection_neff_soft_guard=True`, and a `selection_mc_correction` other
  than `"farr"`. So a default binding records
  `{"selection_mc_correction": "none"}` since 2026-10-31, and a checkpoint
  from before is not resumed by it; a binding under `"farr"` and the other
  defaults has no entry, so
  every existing digest is unchanged under it. A binding of a one-catalog field
  analysis under the soft guard also records
  `"one_catalog_field_density": "normalised"` (its density is `n_1 / Z_1`
  there since 2026-10-20). For a binding without a catalog view and with no
  entry, `core_numerics_semantic(bound)` then equals `core_numerics_semantic()`; a
  catalog binding always records the kernel window it was bound with (the
  tolerance, or no entry when `"auto"` attached none) in place of the
  setting `"auto"`, so for it the two blocks differ even under the
  defaults: fingerprint and check a resume with the same one. A binding
  also reports the normalisation-grid and catalog evaluation settings it was
  bound with, not the live ones. `sel_batch_size` and `pe_event_block`
  are never recorded: they split the same log-sum-exp sums into blocks
  (padding rows carry `-inf` weight and `Ndraw` is unchanged) and move the
  value by floating-point reassociation only (within the pinned 1e-12
  relative contract; 4e-16 on the DESI P12.4 target).
  A binding with a `host_sum` adds its settings and the digest of its draws
  (`host_draws_digest`), an entry only when it is set.
  A binding with a `log_mu_table` adds the table's digest
  (`log_mu_table_digest`), an entry only when a table is bound: existing
  digests are unchanged.
- Evaluation settings (`darksirens.catalog.settings` and the pairing
  settings of `darksirens.population.utils`) enter
  `core_numerics_semantic()` when they are not at their historical value.
  Since 2026-10-02 the defaults are `pairing_norm="auto"`,
  `kernel_layout="galaxy_list"`, `missing_density="auto"` and
  `kernel_window="auto"` (each the faster evaluation where it applies, and
  the historical one otherwise, without raising); they are recorded, with a
  binding's kernel window recorded as the tolerance it was bound with (none
  when `"auto"` attached no window). The historical values
  (`"per_sample"`, `"padded"`, `"grid"`, `"off"`) are left out, so a
  fingerprint made before the change matches when they are set explicitly,
  and they reproduce the pre-change program bit for bit. A run made before
  2026-10-01 also needs `pairing_scale="node_max"`
  (`DARKSIRENS_GW_PAIRING_SCALE`; the default `"analytic"` since then equals
  it to rounding, `|dlogL| <= 2.2e-11` on the real 259-event likelihood).
  A fingerprinted resume of a pre-change checkpoint under the new defaults
  (an `InferenceTarget` run, or a fingerprint the caller gates with
  `gate_and_stamp_checkpoint_fingerprint`) is refused as a settings change,
  and the message names those settings. An ordinary `infer` resume is not
  fingerprinted: it warns, when no `run_fingerprint.json` lies beside the
  checkpoint, that nothing checked its settings, and goes ahead.
- `infer(..., sampler_preflight="on"|"off")` is a sampler option (default
  `"on"`). On a fresh TinyNS or Dynesty run it draws 32 prior samples and,
  when none has a finite likelihood, draws on in doubling batches up to
  `sampler_preflight_max_draws` (default 4096; 32 is the frozen legacy check).
  It raises only when none of them is finite, giving the number drawn, and
  warns when few are finite, with the draws needed to seed `nlive`; `"off"`
  skips it. When the check fails or warns, its advice names `infer`
  keywords, not command-line flags.
- Ordinary `infer` results carry `log_prior_volume_fraction` and, for a finite
  `logZ`, `logZ_corrected = logZ - log_prior_volume_fraction`. The raw `logZ`
  is exactly the sampler's number. The fraction is the angular model's
  (one whose `log_g` rejects part of the box) plus
  `ParameterPlan.fixed_constraint_log_fraction`, the log fraction a
  partially fixed joint prior pair keeps when its sampled member is uniform
  (0 when a member of the pair has a per-catalog copy, which the warning
  says). An `InferenceTarget` may declare `log_prior_volume_fraction` (a
  finite number <= 0), and its result then carries both keys; the targets
  core builds from an analysis declare their analysis's.
- Every ordinary `infer` result carries `likelihood_options` (since
  2026-11-07), whatever `guard_report` is: `selection_mc_correction`,
  `compute_dtype`, `max_likelihood_variance` and `selection_neff_soft_guard`,
  each stated with the value the binding ran under, defaults included
  (`stated_likelihood_options` in `darksirens.inference.run_fingerprint`).
  It is a record only: unlike the fingerprint's
  `semantic.core_numerics.likelihood_options` block, which leaves defaults
  out so old digests hold, it states every value, and it is never hashed. A
  target result carries it when the target states something: the target's
  `InferenceTarget.likelihood_options` mapping (core's host-density and
  catalog-mixture targets set it) with its `selection_mc_correction` set to
  the stated form, or `{"selection_mc_correction": <form>}` for a target
  with only the attribute; a target that states neither gets no key. The form
  is read by one rule for the result and the guard report
  (`stated_selection_mc_correction` and `target_likelihood_options` in
  `darksirens.inference.guard_report`): an attribute served by `__getattr__`
  counts, `None` states nothing, and a form that cannot be read, or an
  attribute and a mapping that name different forms, is recorded as
  `"unreadable (<error type>)"` while the advisory report is skipped with a
  warning.
- Every `infer` result carries the sampler-termination fields `dlogz_final`,
  `stop_reason`, `ncall` and `niter`
  (`darksirens.inference.nested_output.TERMINATION_FIELDS`); a backend that
  does not report one sets it to `None`. For Dynesty, `dlogz_final` is the
  remaining-evidence estimate at the check that ended the run, bitwise the
  number dynesty compared with `dlogz`; `stop_reason` is `"convergence"` (the
  `dlogz` criterion held, including when a cap was reached at the same
  check), `"maxcall"` (more than `max_samples` calls in this sampling call),
  `"plateau"` or `"unknown"`; `ncall` and `niter` are dynesty's call counter
  and iteration count. TinyNS reports its own final dlogz, call and iteration
  counts: TinyNS 1.x (the base pin) with `"convergence"`, `"maxiter"`,
  `"maxcall"` or `"plateau"` (a run TinyNS reports `"invalid"`, with a
  likelihood of `+inf` or none finite, raises `RuntimeError` instead), and
  TinyNS 0.x with `"convergence"`, `"maxiter"`, `"callback"`,
  `"replacement_failure"` or `"unknown"`. NumPyro and a target with no free
  parameter set all four to `None`. The names and the value `"convergence"`
  are a downstream contract: convergence checks read them as they are.
- `infer` refuses a PE store and an injection store whose `contract_hash`
  attributes differ (stores without one are exempt) and warns when their
  declared cosmologies differ.
- `ParameterPlan.prior_kinds` are `(kind, loc, scale)` triples with `kind` in
  `{uniform, normal, lognormal, beta}`; joint-constraint kinds are
  `{ordered_le, conditional_upper, simplex, ball3}` with arity 2/2/2/3. The
  prior transform raises on any other kind. Inside core, `None` for `loc` or
  `scale` keeps the `ParamSpec` meaning: the standard `(0, 1)` defaults, which
  core's own registries never rely on. At the `InferenceTarget` seam a
  non-uniform kind must state `loc` and `scale` explicitly (finite, `scale`
  positive); `beta` consumes only its shape (`scale`), so its `loc` may be
  omitted.

## Specialized extension seams

### `InferenceTarget`

A specialized package may provide an explicit likelihood plus `ParameterPlan`
and reuse core prior transforms and sampler execution:

```python
target = ds.InferenceTarget(log_likelihood=callable, parameters=plan)
result = ds.infer(target)
```

This seam knows nothing about specialized physics.

A target run that writes or resumes a dynesty or TinyNS checkpoint is
fingerprinted by `ds.infer`
(`run_fingerprint.inference_target_semantic`): the target's parameter plan
(`parameter_plan_semantic`), `core_numerics_semantic()`, the sampler and its
target-setting options (`sampler_semantic`: everything except checkpoint and
resume machinery, progress printing, the Dynesty diagnostic plots and their
interval and overwrite options, and the preflight), and the target's
optional `identity` and `provenance`. `run_fingerprint.json` is written beside
every checkpoint the run writes (a fresh TinyNS 1.x run whose checkpoint path
already holds a file raises `FileExistsError` before anything is written; a
fresh dynesty run whose checkpoint path already holds a file first renames
that file and the `run_fingerprint.json` beside it to
`<name>.superseded-<UTC>` and prints one line saying so, and renaming both
back restores that run and its resume); a
resume whose checkpoint directory holds a different or no fingerprint raises
`ResumeFingerprintError`, naming each
differing entry, unless the sampler option `resume_force=True` is given (the
reference's forced-resume rules apply). The result then carries
`run_fingerprint_digest`. A run without a checkpoint builds and writes nothing,
and its result is unchanged.

`InferenceTarget(..., identity=None, provenance=None)` are keyword-only:
`identity` is a JSON-like value naming the target, and `provenance` is a
mapping, or a zero-argument callable returning one, that a companion fills
with the state its likelihood was built from (artifact content hashes, e.g.
`run_fingerprint.file_identity(path)`, fixed values, its likelihood options
through `likelihood_options_semantic`). Core hashes both as given and
interprets neither; the callable runs only when a fingerprint is built. A
checkpointing target that sets neither warns, because its fingerprint cannot
tell its likelihood from another target's with the same plan. Ordinary
analyses are not fingerprinted by `ds.infer`.

A target may expose what the guard report reads from a binding:
`darksirens.inference.guard_report.TARGET_GUARD_REPORT_ATTRIBUTES`, a
`diagnostics(theta)` method returning the likelihood's diagnostics record
(`log_likelihood`, `event_mc_variance`, `n_eff`, ...) and the attributes
`n_events`, `max_likelihood_variance` and `selection_neff_soft_guard`. They are
looked up without being evaluated; a target missing any of them runs exactly
as before (same sampler call, same result, no report). A target may also state
`selection_mc_correction` (or `likelihood_options`, an optional field of
`InferenceTarget` that `ds.infer` copies into `result["likelihood_options"]`),
which is not part of that list; the report of a target that states neither
records `"unstated"`, and a form that cannot be read, or two stated forms that
differ, skips the advisory report with a warning (the rule is the result's
too; see the result fields above). With all four,
`ds.infer(target, guard_report=...)` calls
`guard_report(target, prior_transform, plan.labels, n_draws=, seed=,
for_target=True)` with the plan's prior transform (the one the sampler then
receives), 32 draws for `True` and the sampler `seed`, and records it in
`result["guard_report"]`. `for_target=True` changes only the advice in the
warning above 5% guarded draws: a target's `max_likelihood_variance` is set
when the target is built (`ds.infer` refuses it for a target), so a larger
cap goes to the target's builder; the report and the ordinary analysis's
text are unchanged. When the target's records carry a leading member
axis (`n_eff` is not a scalar: a likelihood averaged over members), core stops
at the first record and calls the target's own
`guard_report(prior_transform, labels, *, n_draws, seed)` method and records
the mapping it returns; without that method, the report is skipped with a
`RuntimeWarning` naming the member count. The report is advisory: an error in
it, or in the target's method, warns (`RuntimeWarning`) and the run continues
without `result["guard_report"]`. It never changes the target's likelihood,
the sampler's RNG streams or the run fingerprint. A plan with no free
parameters gets no report. The name `TARGET_GUARD_REPORT_ATTRIBUTES` is the
capability marker: a companion that reports at build can skip that report
when it exists.

A target may record the sampler it was built for as `built_for_sampler`. When
`ds.infer` runs it with NumPyro (after the default is resolved), it was built
for another sampler and it states a hard guard (`selection_neff_soft_guard`
false), `ds.infer` emits a `UserWarning` before sampling: it does not
configure a target's likelihood, so the target keeps the hard `-inf` wall its
builder chose, which a gradient sampler cannot cross. A target built for one
nested sampler and run with the other (TinyNS and dynesty) is not warned
about: the hard guard is right for both. A target that does not state its
guard, and a plan with no free parameters, are not checked.

### Parameter decoding

`decode_parameters(analysis, theta, *, z_depth=BINDING_DEPTH)` returns the
physical parameters the bound likelihood evaluates at `theta`, as an immutable
named record `darksirens.runtime_binding.DecodedParameters`:

- `cosmology`: `CosmologyParameters(H0, Om0, w0, wa)`; sampled entries come
  from `theta`, fixed ones are the plan's values (`fixed_cosmology`);
- `population`: the full population vector in `population_labels` order,
  fixed entries (`Population(fixed=...)`) included;
- `catalog`: `CatalogParameters(n0, delta, sigma_kde, z_depth)` for a catalog
  analysis, `None` for spectral and bright sirens. `n0` is physical
  (Mpc^-3): `10**log10n0`, times `(H0 / 100)**3` under `n0_units="h_scaled"`,
  and `1.0` for `completeness="complete"`. Survey parameters fixed with
  `fixed_survey` enter as 0-d arrays of `theta`'s dtype. `z_depth` is
  structural (a Python float or `None`, never traced). `selection` is
  `None`, or for `completeness="selection"` the runtime selection model with
  any sampled nuisance (`survey_priors`) in place of its value;
- `angular`: the angular-model coordinates (`angular_labels`), empty for the
  isotropic model.

`analysis` is a `ds.model` analysis or a `BoundAnalysis`; `theta` has one
value per `analysis.parameters.labels` entry, and any other shape raises
`ValueError` naming the labels. `z_depth` defaults to the depth
`bind_analysis` uses (the catalog store's `z_depth`, or the binding's); an
explicit `z_depth` is accepted with an `Analysis` and refused with a
`BoundAnalysis`. The bound likelihood decodes through the same function
(`_decode_theta`), so the operations are the same, and a likelihood that
decodes through `decode_parameters` inside its jitted program compiles to the
bound program (same optimized HLO, same value). It works eagerly and under
`jax.jit`, `jax.vmap` and `jax.grad`. Every field is a copy of `theta`, a plan
value or `10**log10n0`, identical in every context, except the h-scaled `n0`,
which XLA may round differently in differently compiled programs (eager, jit,
vmap; within 1e-15 relative).

This is public API, and companion packages (lss, surveys, the DESI consumer)
decode through it instead of copying the private decoder. Its signature, its
record's fields and their meaning change only through this contract, like any
other package-root name.

### Host-density/redshift seam

`darksirens.likelihood.host_density` exposes an explicit `RedshiftModel`
protocol, parameter-plan composition and `make_host_density_target`. A companion
owns its opaque redshift/field/count state; core continues to own GW population
weighting, Jacobians, PE reduction, selection reduction, priors and samplers.

### Completion-curve composition seam

`darksirens.catalog.models.build_incomplete_catalog_prior_state_from_curves`
builds the accepted ordinary conditional prior from an already-constructed
`darksirens.catalog.completeness.CompletionCurves` object. Core owns the kernel,
the finite-depth observed-count factor, the additive missing density and the row
normalization; the caller owns the completeness prescription that produced the
curves.

### Footprint and field seam

`darksirens.selection.footprint` composes one externally supplied coverage
fraction per standardized catalog row into the magnitude-selection completeness
curves, and `darksirens.catalog.field` evaluates the complementary field-weighted
(unnormalized additive) host-density numerator. Raw map parsing, HEALPix
degradation and the construction of the row fractions belong to survey packages.

The field seam takes the catalog kernel pin too. A field target whose sampled
labels include none of `Om0`, `w0`, `wa`, `delta`, `sigma_kde`
(`field_kernel_pin_applies(labels, setting)`) builds the pin once with
`darksirens.catalog.field.build_pinned_field_kernel`, the ordinary path's
builder (`H0_ref = 67.74`, eight probe rows, tolerance 1e-9), passes it to its
jitted evaluation as an argument, and hands it to
`build_field_incomplete_catalog_prior_state_from_curves(..., pinned_kernel=pin)`
on every call. The completion curves are still evaluated per call; each call
re-derives the probe rows from the live parameters and a disagreement makes the
host-density likelihood `-inf`. The seam refuses a pin built for another
catalog shape, and a concrete pin under a traced catalog (a pin closed over by
a jit would be a constant of the compiled program). Like the ordinary path's
pin, it belongs to the catalog it was built from, and the eight-row check need
not notice a same-shape catalog that differs elsewhere, so it carries the same
catalog digest. `check_field_kernel_pin(pin, cosmo, params, catalog)`
recomputes it on the host and refuses a pin built from another catalog view or
premise, naming both digests; a target calls it where it attaches the pin to
the catalog view it evaluates, outside its jit (inside, the catalog is traced
and the seam cannot read it), and an eager call of the seam runs it itself. A
new catalog view needs a new pin.
`field_kernel_pin_plan(plan, setting)` records `kernel_pin` and
`kernel_pin_active` on the target's plan, so `parameter_plan_semantic` puts
them in the target's run fingerprint. Without a pin the seam's program is
unchanged.

### Catalog mixture seam

`ds.model(catalog=[...], catalog_sky_weighting="field")` is the ordinary path's
field-weighted host density of `K >= 1` standardized catalogs
(`darksirens.catalog.mixture`, `darksirens.likelihood.mixture`). A companion
that modulates a catalog's missing-host density (for example a Q table)
passes a `MissingHostExtension` to
`darksirens.likelihood.mixture.make_catalog_mixture_target(analysis, events=,
injections=, extension=)`, which returns an `InferenceTarget` whose
coordinates are the analysis's labels followed by the extension's
(`parameter_spec()`). The extension is an explicit argument, never
registered. Core calls `missing_density(context, dN_miss)` on each catalog's
compact rows and, for `K >= 2`, on its full sky, recomputes every row's
`N_miss` from the result by the redshift-grid trapezoid, and builds the
numerator's row masses and `Z_k` from it; `missing_total(context)` may
instead return the modulated full-sky missing mass (for example from moments
the extension precomputed), and `None` makes core sum the modulated full-sky
curves. `n_members = M >= 1` makes the likelihood `logsumexp_m logL_m -
log M` over one member index shared by every catalog, with the
member-independent work (kernels, base curves, observed totals) done once.
The `MissingHostContext` gives the catalog index, the view and its global
rows, the member, the extension's parameters and `data` (a jit operand, never
a constant), the proposal's cosmology and catalog parameters, `dN_exp`, the
depth mask, the selection curve `Cbar(z)`, `completeness_curve` (the clipped
radial curve of the selection completeness or of the pooled count ratio,
`None` for the per-row count ratio), the view's row fraction (for the pooled
count ratio, its cache's coverage) and the full-sky observed total.
`missing_total` must return a 0-d scalar; a non-finite or negative total,
and a NaN in any branch's density, make the likelihood `-inf`. A negative
modulated density is clipped at 0 before `Z_k`. An explicit `missing_density="gather"` is refused
with an extension; the `"auto"` default keeps the grid there. The target's fingerprint provenance records the analysis plan's
semantic, the non-default likelihood options and the extension's
`provenance()`.

There is no model-name discovery, entry-point registration or callback registry.

## Import contract

`import darksirens` must remain light. Package-root import must not initialize or
import JAX, h5py, TinyNS, Dynesty, NumPyro, tinygp, gwcat or companion packages.
Scientific work configures/imports those modules lazily when the corresponding
public function is called.

Importing a scientific submodule changes process-wide JAX state: it sets
`jax_enable_x64` for the whole process; `darksirens.cosmology.distances` also
sets the `"highest"` default matmul precision, and `darksirens.gw.samples`
sets defaults for `XLA_PYTHON_CLIENT_PREALLOCATE` and
`XLA_PYTHON_CLIENT_ALLOCATOR` (only where they are not already set).

## Numerical invariants

- validated reconstruction numerics use CPython 3.11, JAX/JAXLIB 0.4.34,
  NumPy 1.26.4, SciPy 1.12.0 and h5py 3.12.1;
- x64 is enabled before float64 scientific grids are constructed;
- `DARKSIRENS_ZMAX` retains the frozen grid meaning;
- `DARKSIRENS_NZ` sets the node count of that grid (unset or 0 keeps the
  default rule; below 2 raises at import) and enters the run fingerprint;
- standardized posterior and injection proposals use the canonical
  `(m1det, q, dL)` sample-coordinate convention;
- the source-to-detector Jacobian is owned by one core weighting path;
- padded GW samples are rejected by explicit structural masks;
- selection effective-sample-size and likelihood-variance guards are part of
  the scientific contract;
- ordinary isotropic behavior stays on the already validated compute path;
- sampler zero-free-parameter exact evidence occurs before backend validation or
  optional-backend import;
- cosmology priors lie inside the tabulated distance-grid support, so no sample
  is silently `-inf` from an unrepresentable `(Om0, w0, wa)`;
- a complete-catalog row without galaxies contributes zero host mass unless the
  volume fallback is requested explicitly;
- GP z-conditional and m1-conditional normalisers are tabulated in the GP
  coordinate (`log1p(z)`) and on nodes that follow the sampled mass support, and
  the mass-ratio normaliser at fixed primary mass integrates on nodes spanning
  the allowed mass-ratio range and tabulates the normaliser divided by the
  low-mass taper, so the conditional density integrates to one inside the prior
  box, including just above `m_min`, to the accuracy of the frozen lattice
  rule: that rule is coarse at the prior corner (amplitude at its ceiling,
  length scales at their floors), where `gp3d_m1_chi_z`'s z-conditional
  density integrates to 0.98 to 1.61 and the q-free models' baseline pairing
  to 0.02 to 0.46 just above `m_min`; the opt-in
  `DARKSIRENS_GP_NORM_QUADRATURE=resolved` integrates them to one within
  1e-3 there;
- `ang2pix_ring` reproduces `healpy.ang2pix(..., nest=False)` exactly,
  including ring-boundary and polar-cap rounding;
- marked-host PE and selection views share one catalog view and one mark table,
  or one survey-wide reference table, and mark tables are z-centered.

## Packaging contract

The base distribution includes the validated numerical stack plus TinyNS
1.0.0, pinned by commit (`a3c77c4`, tag `v1.0.0`; it was 3f9e1b2, TinyNS
0.1.0, the legacy campaign's). SciPy is a base dependency because
ordinary completeness evaluation uses `scipy.special` at runtime.

GP models, Dynesty, NumPyro and gwcat prior support are explicit extras; the
Dynesty extra also carries Matplotlib because its optional run diagnostics plot.
Dynesty is the default `infer` sampler, so a typical install is
`darksirens[dynesty]`; the base install refuses the default sampler with an
error that names the extra.
Raw survey/LSS/lensing packages are never package dependencies of core.
