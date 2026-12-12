"""Inputs that used to give a plausible but wrong likelihood with no error.

Each case was reproduced on the unchanged code first:

- a float32 catalog in the count-ratio completeness: the observed-count
  density was NaN in every row with a padding redshift beyond the grid, and
  the likelihood stayed finite;
- a non-finite redshift in the padding of ``zgals``: ``-inf`` or a shifted
  likelihood, depending on the completeness;
- a catalog file with more rows than its ``nside`` has pixels (a wrong
  ``nside`` reads the wrong rows); negative redshifts of real galaxies warn;
- a PE store whose samples are interleaved across events;
- a fixed ``log10n0`` with the unit left to the default;
- a real galaxy stored beyond the redshift grid, or many kernel widths below
  zero: its sky row lost every host (``-inf`` for a complete catalog, a
  finite shifted value otherwise).

The first is now computed correctly; the others raise or warn. Valid float64
inputs evaluate exactly as before.
"""

from __future__ import annotations

import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import ndtr

import darksirens as ds
from darksirens import Population
from darksirens.catalog import completeness as completeness_module
from darksirens.catalog.completeness import build_observed_density_cache
from darksirens.catalog.io import CatalogStore, load_catalog
from darksirens.catalog.redshift import (
    KERNEL_WIDTHS_BELOW_ZERO_MAX,
    check_kernels_below_zero,
)
from darksirens.catalog.types import validate_catalog
from darksirens.cosmology._grid import zgrid
from darksirens.gw.samples import load_gw_store
from darksirens.gw.store import event_block_problems
from darksirens.runtime_binding import _jax_catalog, bind_analysis
from darksirens.selection.catalog import GaussianMagnitudeSelection

from _catalog_model_fixtures import (
    COSMOLOGY,
    FIXED_POPULATION,
    MODEL,
    catalog_store,
    gw_stores,
    theta_of,
)
from _historical_settings import catalog_settings

jax.config.update("jax_enable_x64", True)

POPULATION = Population(MODEL, fixed=FIXED_POPULATION)
STORE = catalog_store(11)
EVENTS, INJECTIONS = gw_stores()
SURVEY = {"log10n0": -2.0, "delta": 0.0, "sigma_kde": 0.01}


def _with(store, **arrays):
    return CatalogStore(
        path=store.path,
        nside=store.nside,
        z_depth=store.z_depth,
        catalog=store.catalog._replace(**arrays),
    )


def _padding(catalog):
    return np.arange(catalog.zgals.shape[1])[None, :] >= np.asarray(catalog.ngals)[:, None]


def _bound(store, **kwargs):
    # The toy catalog is too sparse for the pooled count ratio that ds.model
    # uses by default since 2026-10-10; these checks run the legacy per-row one.
    kwargs.setdefault("count_ratio", "row")
    analysis = ds.model(cosmology=COSMOLOGY, population=POPULATION, catalog=store, **kwargs)
    bound = bind_analysis(
        analysis, events=EVENTS, injections=INJECTIONS, max_likelihood_variance=1.0e3
    )
    return analysis, bound


def _values(store, **kwargs):
    analysis, bound = _bound(store, **kwargs)
    return np.array(
        [float(bound(theta_of(analysis, {**SURVEY, "H0": H0}))) for H0 in (55.0, 80.0)]
    )


# ---------------------------------------------------------------------------
# float32 catalogs in the count-ratio completeness


def _observed_density_row_before(row, catalog):
    """The observed-count row as it was, in the catalog's own dtype."""
    zs = catalog.zgals[row]
    real = jnp.arange(zs.shape[0]) < catalog.ngals[row]
    mass = ndtr((completeness_module._ZMAX - zs) / completeness_module.SIGMA_SMOOTH) - ndtr(
        -zs / completeness_module.SIGMA_SMOOTH
    )
    mass = jnp.maximum(mass, 1.0e-300)
    pdf = jnp.exp(
        -0.5 * ((zgrid[:, None] - zs[None, :]) / completeness_module.SIGMA_SMOOTH) ** 2
    )
    pdf = pdf / (completeness_module._SQRT2PI * completeness_module.SIGMA_SMOOTH)
    kernel = (pdf / mass[None, :]) * real[None, :].astype(pdf.dtype)
    return kernel.sum(axis=1)


def test_float32_catalog_has_a_finite_observed_density():
    catalog = STORE.catalog
    z32 = np.asarray(catalog.zgals, dtype=np.float32)
    assert _padding(catalog).any() and np.all(z32[_padding(catalog)] == 100.0)

    # What went wrong: the padding slot's kernel mass is zero, and its 1e-300
    # floor is zero in float32, so the masked slot contributed 0/0.
    before = np.asarray(
        jax.vmap(_observed_density_row_before, in_axes=(0, None))(
            jnp.arange(z32.shape[0]), _jax_catalog(catalog._replace(zgals=z32))
        )
    )
    assert np.isnan(before).any()

    got = np.asarray(build_observed_density_cache(_jax_catalog(catalog._replace(zgals=z32))).dN_obs_kde)
    same_values = np.asarray(
        build_observed_density_cache(
            _jax_catalog(catalog._replace(zgals=z32.astype(np.float64)))
        ).dN_obs_kde
    )
    assert np.isfinite(got).all()
    assert got.tobytes() == same_values.tobytes()


def test_float64_observed_density_is_bit_identical():
    catalog = _jax_catalog(STORE.catalog)
    before = np.asarray(
        jax.jit(jax.vmap(_observed_density_row_before, in_axes=(0, None)))(
            jnp.arange(catalog.zgals.shape[0]), catalog
        )
    )
    got = np.asarray(build_observed_density_cache(catalog).dN_obs_kde)
    assert got.tobytes() == before.tobytes()


@pytest.mark.parametrize("weighting", ("conditional", "field"))
def test_float32_catalog_count_ratio_likelihood_matches_float64(weighting):
    catalog = STORE.catalog
    arrays32 = {
        name: np.asarray(getattr(catalog, name), dtype=np.float32)
        for name in ("zgals", "dzgals", "wgals")
    }
    arrays64 = {name: values.astype(np.float64) for name, values in arrays32.items()}
    kwargs = dict(completeness="incomplete", catalog_sky_weighting=weighting)
    low = _values(_with(STORE, **arrays32), **kwargs)
    high = _values(_with(STORE, **arrays64), **kwargs)
    assert np.isfinite(low).all()
    # Before the fix the two differed by 0.6 to 3.8 (conditional) and by 42 to
    # 44 (field) on this fixture.
    np.testing.assert_allclose(low, high, rtol=0.0, atol=1.0e-6)


# ---------------------------------------------------------------------------
# Non-finite redshifts in the padding


@pytest.mark.parametrize("value", (np.nan, np.inf, -np.inf))
def test_non_finite_redshift_padding_is_refused(value):
    catalog = STORE.catalog
    z = np.where(_padding(catalog), value, catalog.zgals)
    with pytest.raises(ValueError, match="non-finite value.* in its padding"):
        validate_catalog(catalog._replace(zgals=z))
    analysis = ds.model(
        cosmology=COSMOLOGY, population=POPULATION, catalog=_with(STORE, zgals=z),
        completeness="complete",
    )
    with pytest.raises(ValueError, match="in its padding"):
        bind_analysis(analysis, events=EVENTS, injections=INJECTIONS)


def test_non_finite_padding_of_widths_and_weights_is_still_ignored():
    catalog = STORE.catalog
    pad = _padding(catalog)
    for name in ("dzgals", "wgals"):
        values = np.where(pad, np.nan, getattr(catalog, name))
        assert validate_catalog(catalog._replace(**{name: values})) is not None


def test_finite_padding_is_ignored_exactly():
    catalog = STORE.catalog
    kwargs = dict(completeness="incomplete")
    reference = _values(STORE, **kwargs)
    z = np.where(_padding(catalog), -1.0, catalog.zgals)
    assert _values(_with(STORE, zgals=z), **kwargs).tobytes() == reference.tobytes()


# ---------------------------------------------------------------------------
# load_catalog


def _write_catalog(path, *, nside=None, surplus=0, **replace):
    catalog = STORE.catalog
    arrays = {
        name: np.array(getattr(catalog, name)) for name in ("zgals", "dzgals", "wgals", "ngals")
    }
    arrays.update(replace)
    if surplus:
        arrays = {name: np.concatenate([a, a[:surplus]]) for name, a in arrays.items()}
    with h5py.File(path, "w") as f:
        f.attrs["nside"] = STORE.nside if nside is None else nside
        for name, values in arrays.items():
            f.create_dataset(name, data=values)
    return path


def test_load_catalog_accepts_a_full_sky_file_quietly(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store = load_catalog(_write_catalog(tmp_path / "c.h5"))
    assert store.catalog.zgals.shape[0] == 12 * store.nside**2
    np.testing.assert_array_equal(store.catalog.zgals, STORE.catalog.zgals)


def test_load_catalog_refuses_more_rows_than_pixels(tmp_path):
    # 48 rows written for nside 2, declared as nside 1 (12 pixels): binding
    # used to read the first 12 rows as the sky.
    with pytest.raises(ValueError, match="48 rows but nside=1 has only 12 pixels"):
        load_catalog(_write_catalog(tmp_path / "wrong_nside.h5", nside=1))
    with pytest.raises(ValueError, match="60 rows but nside=2 has only 48 pixels"):
        load_catalog(_write_catalog(tmp_path / "surplus.h5", surplus=12))


def test_load_catalog_warns_on_fewer_rows_than_pixels(tmp_path):
    with pytest.warns(UserWarning, match="48 rows for nside=4 .192 pixels."):
        store = load_catalog(_write_catalog(tmp_path / "c.h5", nside=4))
    assert store.nside == 4


def test_load_catalog_warns_on_a_negative_redshift_of_a_real_galaxy(tmp_path):
    # The kernel is defined for it and blueshifted nearby galaxies are real.
    z = np.array(STORE.catalog.zgals)
    first, last = np.flatnonzero(STORE.catalog.ngals > 0)[[0, -1]]
    z[first, 0], z[last, 0] = -0.01, -0.002
    with pytest.warns(
        UserWarning, match=r"2 real galaxies have a negative redshift \(minimum -0\.01\)"
    ) as caught:
        store = load_catalog(_write_catalog(tmp_path / "c.h5", zgals=z))
    assert store.catalog.zgals.min() == -0.01
    # It used to say every such galaxy stays a host near z = 0; one many
    # kernel widths below zero is refused at bind.
    message = str(caught[0].message)
    assert "within a few kernel widths of zero stays a host" in message
    assert "binding refuses one farther below" in message
    # In the padding a negative redshift is only a placeholder.
    z = np.where(_padding(STORE.catalog), -1.0, STORE.catalog.zgals)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_catalog(_write_catalog(tmp_path / "pad.h5", zgals=z))


def test_catalog_checks_read_every_row_block(tmp_path, monkeypatch):
    # The checks run over row blocks; a problem in the last row of the last
    # block must be found, and counts must add up across blocks.
    from darksirens.catalog import types

    catalog = STORE.catalog
    n_max = catalog.zgals.shape[1]
    monkeypatch.setattr(types, "_CHECK_BLOCK_SLOTS", 5 * n_max)
    assert len(list(types.row_blocks(catalog.zgals.shape[0], n_max))) == 10
    assert validate_catalog(catalog, require_sorted=True) is catalog
    last = int(np.flatnonzero(catalog.ngals > 1)[-1])
    assert last >= 45

    pad = _padding(catalog)
    with pytest.raises(ValueError, match=f"{int(pad.sum())} non-finite value"):
        validate_catalog(catalog._replace(zgals=np.where(pad, np.nan, catalog.zgals)))
    for name, value, match in (
        ("zgals", np.nan, "redshifts must be finite"),
        ("dzgals", -1.0, "redshift errors must be finite and >= 0"),
        ("wgals", 0.0, "strictly positive"),
    ):
        values = np.array(getattr(catalog, name))
        values[last, 0] = value
        with pytest.raises(ValueError, match=match):
            validate_catalog(catalog._replace(**{name: values}))
    z = np.array(catalog.zgals)
    z[last, :2] = z[last, 1::-1]
    assert z[last, 0] > z[last, 1]
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_catalog(catalog._replace(zgals=z), require_sorted=True)
    z = np.array(catalog.zgals)
    z[0, 0], z[last, 0] = -0.01, -0.03
    with pytest.warns(UserWarning, match=r"2 real galaxies .*minimum -0\.03"):
        load_catalog(_write_catalog(tmp_path / "c.h5", zgals=z))


@pytest.mark.parametrize(
    "replace, match",
    [
        (dict(ngals=np.asarray(STORE.catalog.ngals, dtype=np.float64)), "integer array"),
        (dict(wgals=np.zeros_like(STORE.catalog.wgals)), "strictly positive"),
        (dict(dzgals=np.asarray(STORE.catalog.dzgals)[:, :-1]), "identical padded shapes"),
        (
            dict(zgals=np.where(_padding(STORE.catalog), np.nan, STORE.catalog.zgals)),
            "in its padding",
        ),
    ],
)
def test_load_catalog_checks_what_binding_checks(tmp_path, replace, match):
    path = _write_catalog(tmp_path / "c.h5", **replace)
    with pytest.raises(ValueError, match=match) as info:
        load_catalog(path)
    assert str(path) in str(info.value)


# ---------------------------------------------------------------------------
# Event blocks of the PE store

NOBS, NSAMP = 6, 64
PE, _ = gw_stores(n_events=NOBS, nsamp=NSAMP)
N = NOBS * NSAMP
ROUND_ROBIN = np.arange(N).reshape(NOBS, NSAMP).T.ravel()
SHUFFLED = np.random.default_rng(0).permutation(N)
INSIDE = np.concatenate(
    [i * NSAMP + np.random.default_rng(i).permutation(NSAMP) for i in range(NOBS)]
)


def _columns(order):
    return {name: np.asarray(values)[order] for name, values in PE.columns.items()}


def _write_pe(path, order):
    columns = _columns(order)
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = "gwcat-pe-2.1"
        f.attrs["spin_basis"] = "chieff"
        f.attrs["nsamp"] = NSAMP
        f.attrs["nobs"] = NOBS
        f.attrs["pe_cosmology_H0"] = 67.7
        f.attrs["pe_cosmology_Om0"] = 0.31
        f.attrs["chi_eff_in_p_pe"] = True
        f.attrs["chi_eff_amax"] = 0.99
        for name, values in columns.items():
            f.create_dataset(name, data=values)
        f.create_dataset("p_pe", data=np.ones(N))
        f.create_dataset("m1src", data=columns["m1det"] / 1.1)
        f.create_dataset("m2src", data=columns["m2det"] / 1.1)
    return path


def test_event_blocks_of_a_valid_store_pass():
    assert event_block_problems(_columns(np.arange(N)), NOBS, NSAMP) == ([], [])
    # Order inside an event, and the order of the events, carry no meaning.
    assert event_block_problems(_columns(INSIDE), NOBS, NSAMP) == ([], [])
    reordered = np.arange(N).reshape(NOBS, NSAMP)[::-1].ravel()
    assert event_block_problems(_columns(reordered), NOBS, NSAMP) == ([], [])


def test_sample_major_order_is_an_error():
    errors, cautions = event_block_problems(_columns(ROUND_ROBIN), NOBS, NSAMP)
    assert cautions == []
    (message,) = errors
    assert "interleaved across events" in message
    assert "[i * nsamp, (i + 1) * nsamp)" in message


def test_shuffled_samples_are_a_warning():
    errors, cautions = event_block_problems(_columns(SHUFFLED), NOBS, NSAMP)
    assert errors == []
    (message,) = cautions
    assert "no column separates the 6 declared event blocks of 64 rows" in message


def test_event_block_check_skips_what_it_cannot_judge():
    columns = _columns(np.arange(N))
    # One event, or one sample per event: no scatter to compare.
    assert event_block_problems({k: v[:NSAMP] for k, v in columns.items()}, 1, NSAMP) == ([], [])
    assert event_block_problems(columns, N, 1) == ([], [])
    # Constant columns say nothing; identical events only warn.
    constant = {name: np.full(N, 1.0) for name in columns}
    assert event_block_problems(constant, NOBS, NSAMP) == ([], [])
    one_event = {name: np.tile(values[:NSAMP], NOBS) for name, values in columns.items()}
    errors, cautions = event_block_problems(one_event, NOBS, NSAMP)
    assert errors == [] and len(cautions) == 1


def _alike_sorted_events(nobs, nsamp, seed=0):
    """Events drawn from one posterior, each event's samples sorted by dL."""
    rng = np.random.default_rng(seed)
    n = nobs * nsamp
    columns = {
        "m1det": 35.0 * np.exp(rng.normal(0.0, 0.05, n)),
        "dL": 700.0 * np.exp(rng.normal(0.0, 0.12, n)),
        "ra": rng.uniform(1.0, 1.3, n),
        "dec": rng.uniform(-0.2, 0.1, n),
    }
    order = np.argsort(columns["dL"].reshape(nobs, nsamp), axis=1)
    return {
        name: np.take_along_axis(values.reshape(nobs, nsamp), order, axis=1).ravel()
        for name, values in columns.items()
    }


@pytest.mark.parametrize("nobs, nsamp", [(64, 2048), (32, 32)])
def test_alike_events_sorted_inside_each_event_only_warn(nobs, nsamp):
    # Reading rows i, i + nobs, ... picks the same dL ranks out of every
    # sorted event, which separates beyond chance; the layout is still valid.
    errors, cautions = event_block_problems(_alike_sorted_events(nobs, nsamp), nobs, nsamp)
    assert errors == []
    (message,) = cautions
    assert f"no column separates the {nobs} declared event blocks" in message


@pytest.mark.parametrize("nobs, nsamp", [(8, 64), (64, 2048)])
def test_sample_major_order_is_an_error_when_nobs_divides_nsamp(nobs, nsamp):
    # Here every rank of an event lands in one sample-major group, so the
    # sorted-event comparison is live; distinct events must still be caught.
    pe, _ = gw_stores(n_events=nobs, nsamp=nsamp)
    sample_major = np.arange(nobs * nsamp).reshape(nobs, nsamp).T.ravel()
    errors, _ = event_block_problems(
        {name: np.asarray(values)[sample_major] for name, values in pe.columns.items()},
        nobs,
        nsamp,
    )
    (message,) = errors
    assert "interleaved across events" in message


def test_load_events_checks_the_event_blocks(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store = load_gw_store(_write_pe(tmp_path / "ok.h5", np.arange(N)))
    assert (store.n_events, store.nsamp) == (NOBS, NSAMP)
    with pytest.raises(RuntimeError, match="Malformed store layout.*interleaved across events"):
        load_gw_store(_write_pe(tmp_path / "round_robin.h5", ROUND_ROBIN))
    with pytest.warns(RuntimeWarning, match="not shuffled across events"):
        load_gw_store(_write_pe(tmp_path / "shuffled.h5", SHUFFLED))


# ---------------------------------------------------------------------------
# A fixed log10n0 needs its unit stated


def _incomplete(**kwargs):
    kwargs.setdefault("catalog", STORE)
    return ds.model(cosmology=COSMOLOGY, population=POPULATION, **kwargs)


def test_fixed_log10n0_without_n0_units_warns_and_keeps_the_default():
    with pytest.warns(UserWarning, match="'log10n0' is fixed at -2.0 without n0_units") as caught:
        default = _incomplete(fixed_survey={"log10n0": -2.0})
    assert len(caught) == 1 and caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        physical = _incomplete(fixed_survey={"log10n0": -2.0}, n0_units="physical")
        h_scaled = _incomplete(fixed_survey={"log10n0": -2.0}, n0_units="h_scaled")
        # Sampled, the density carries its own prior and the unit only relabels it.
        _incomplete()
        _incomplete(fixed_survey={"delta": 0.0, "sigma_kde": 0.01})
        _incomplete(completeness="complete", fixed_survey={"sigma_kde": 0.01})
    assert default.parameters == physical.parameters
    assert h_scaled.parameters.n0_units == "h_scaled"


def test_fixed_log10n0_of_any_catalog_warns_once():
    other = catalog_store(23, nside=4, empty=(5, 40, 41, 100), n_max=4)
    with pytest.warns(UserWarning, match="without n0_units") as caught:
        _incomplete(
            catalog=[STORE, other],
            catalog_sky_weighting="field",
            fixed_survey={"log10n0": -2.0, "log10n0_c2": -2.4},
            # The catalogs' nside differ (2 and 4): state the branch
            # convention, which silences that warning.
            mixture_density="pixel",
        )
    assert len(caught) == 1


# ---------------------------------------------------------------------------
# A real galaxy beyond the redshift grid

Z_TOP = float(np.asarray(zgrid)[-1])
SELECTION = GaussianMagnitudeSelection(
    m_lim=21.0, M0hat=-20.3, sigma_M=0.72, k_corr_coeffs=(1.13, -4.89, 8.59)
)
CATALOG_MODES = {
    "complete": dict(completeness="complete"),
    "count_ratio": dict(completeness="incomplete"),
    "selection": dict(completeness="selection", selection=SELECTION),
    "field_complete": dict(completeness="complete", catalog_sky_weighting="field"),
    "field_selection": dict(
        completeness="selection", selection=SELECTION, catalog_sky_weighting="field"
    ),
}
#: Rows with a galaxy and a free slot, where one more galaxy can be appended.
ROOMY = np.flatnonzero(
    (STORE.catalog.ngals > 0) & (STORE.catalog.ngals < STORE.catalog.zgals.shape[1])
)


def _with_galaxy(store, row, z, dz=1.0e-4):
    """``store`` with one more real galaxy in ``row``, the row kept sorted by redshift."""
    catalog = store.catalog
    arrays = {
        name: np.array(getattr(catalog, name)) for name in ("zgals", "dzgals", "wgals", "ngals")
    }
    n = arrays["ngals"][row] + 1
    arrays["zgals"][row, n - 1] = z
    arrays["dzgals"][row, n - 1] = dz
    arrays["wgals"][row, n - 1] = 1.0
    arrays["ngals"][row] = n
    order = np.argsort(arrays["zgals"][row, :n], kind="stable")
    for name in ("zgals", "dzgals", "wgals"):
        arrays[name][row, :n] = arrays[name][row, :n][order]
    return _with(store, **arrays)


@pytest.mark.parametrize("mode", sorted(CATALOG_MODES))
def test_real_galaxy_beyond_the_grid_is_refused_at_bind(mode):
    row = int(ROOMY[-1])
    slot = int(STORE.catalog.ngals[row])
    store = _with_galaxy(STORE, row, 5.5)
    analysis = ds.model(
        cosmology=COSMOLOGY, population=POPULATION, catalog=store, **CATALOG_MODES[mode]
    )
    with pytest.raises(
        ValueError,
        match=rf"1 real galaxy lies beyond the redshift grid, which ends at z = 5\.0 "
        rf"\(first: row {row}, slot {slot}, z = 5\.5; largest z = 5\.5\)",
    ):
        bind_analysis(analysis, events=EVENTS, injections=INJECTIONS)


def test_galaxies_beyond_the_grid_are_counted_over_row_blocks(monkeypatch):
    from darksirens.catalog import types

    first, last = int(ROOMY[0]), int(ROOMY[-1])
    store = _with_galaxy(_with_galaxy(STORE, last, 7.0), first, np.nextafter(Z_TOP, 6.0))
    monkeypatch.setattr(types, "_CHECK_BLOCK_SLOTS", 5 * store.catalog.zgals.shape[1])
    with pytest.raises(
        ValueError, match=rf"2 real galaxies lie beyond .*first: row {first}, .*largest z = 7\.0\)"
    ):
        validate_catalog(store.catalog, z_max=Z_TOP)
    # The grid is the model's: without it the arrays alone are a valid catalog.
    assert validate_catalog(store.catalog) is store.catalog


@pytest.mark.parametrize("above", (1.0e-9, None))
def test_refusal_prints_a_galaxy_just_above_the_top_apart_from_it(above):
    # At six significant digits 5 + 1e-9 printed as the grid's end, 5.
    row = int(ROOMY[-1])
    z = Z_TOP + above if above else np.nextafter(Z_TOP, 6.0)
    store = _with_galaxy(STORE, row, z)
    with pytest.raises(ValueError) as caught:
        validate_catalog(store.catalog, z_max=Z_TOP)
    message = str(caught.value)
    assert f"which ends at z = {Z_TOP!r} (first: row {row}, slot " in message
    assert f", z = {float(z)!r}; largest z = {float(z)!r})" in message
    assert repr(float(z)) != repr(Z_TOP)


def test_padding_beyond_the_grid_is_not_a_galaxy():
    # The surveys writer pads redshifts with 100.0; only the first ngals slots
    # of a row are galaxies. A survey depth changes nothing about that.
    store = catalog_store(11, z_depth=0.22)
    catalog = store.catalog
    pad = _padding(catalog)
    assert pad.any() and np.all(catalog.zgals[pad] == 100.0)
    assert validate_catalog(catalog, z_max=Z_TOP) is catalog
    inside = _with(store, zgals=np.where(pad, 0.5, catalog.zgals))
    for kwargs in (CATALOG_MODES["complete"], CATALOG_MODES["selection"]):
        values = _values(store, **kwargs)
        assert np.isfinite(values).all()
        assert values.tobytes() == _values(inside, **kwargs).tobytes()


def test_galaxy_above_the_survey_depth_and_inside_the_grid_is_accepted():
    store = catalog_store(11, z_depth=0.22)
    deep = _with_galaxy(store, int(ROOMY[-1]), 3.0, dz=0.04)
    assert validate_catalog(deep.catalog, z_max=Z_TOP) is deep.catalog
    for kwargs in (CATALOG_MODES["complete"], CATALOG_MODES["selection"]):
        assert np.isfinite(_values(deep, **kwargs)).all()


@pytest.mark.parametrize("mode", ("complete", "selection", "field_complete", "field_selection"))
def test_galaxy_at_the_top_of_the_grid_is_evaluated_as_one_inside(mode):
    # A kernel that straddles the top is truncated there and renormalised, so
    # the galaxy keeps its share of the row's weight and puts no host near the
    # samples (z < 0.3): the same likelihood as with the galaxy at z = 4.
    row = int(ROOMY[-1])
    reference = _values(_with_galaxy(STORE, row, 4.0), **CATALOG_MODES[mode])
    assert np.isfinite(reference).all()
    for z in (Z_TOP - 0.01, np.nextafter(Z_TOP, 0.0), Z_TOP):
        got = _values(_with_galaxy(STORE, row, z), **CATALOG_MODES[mode])
        np.testing.assert_allclose(got, reference, rtol=0.0, atol=1.0e-9)


# ---------------------------------------------------------------------------
# A real galaxy far below z = 0, in kernel widths

FIXED_WIDTH = {"sigma_kde": 0.01}


def _bind_quietly(store, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*redshift widths below")
        return _values(store, **kwargs)


@pytest.mark.parametrize("mode", ("complete", "selection", "field_complete"))
@pytest.mark.parametrize("z", (-0.002, -0.02))
def test_small_negative_redshift_is_accepted_and_evaluated(mode, z):
    # 0.2 and 2 widths below zero at sigma_kde = 0.01: the truncated kernel
    # sits at z = 0+, far below the samples, as a galaxy at z = 4 is far above.
    row = int(ROOMY[-1])
    kwargs = dict(fixed_survey=FIXED_WIDTH, **CATALOG_MODES[mode])
    reference = _bind_quietly(_with_galaxy(STORE, row, 4.0), **kwargs)
    got = _bind_quietly(_with_galaxy(STORE, row, z), **kwargs)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, reference, rtol=0.0, atol=1.0e-5)


@pytest.mark.parametrize("mode", sorted(CATALOG_MODES))
def test_galaxy_many_widths_below_zero_is_refused_at_bind(mode):
    # z = -0.1 at width 0.01 is 10 widths below zero: the row had no hosts
    # left (-inf for a complete catalog and with the selection completeness).
    row = int(ROOMY[-1])
    store = _with_galaxy(STORE, row, -0.1)
    analysis = ds.model(
        cosmology=COSMOLOGY, population=POPULATION, catalog=store,
        fixed_survey=FIXED_WIDTH, **CATALOG_MODES[mode],
    )
    with pytest.raises(
        ValueError,
        match=rf"1 real galaxy lies more than 5 effective redshift widths below z = 0 "
        rf"\(first: row {row}, slot 0, z = -0\.1, width 0\.01.* at sigma_kde = 0\.01, "
        r"10 widths\)",
    ):
        bind_analysis(analysis, events=EVENTS, injections=INJECTIONS)


def test_sampled_sigma_kde_refuses_what_fails_everywhere_and_warns_for_the_rest():
    # The default prior is sigma_kde in [0, 0.05]. z = -0.3 is 6 widths below
    # zero at its upper edge: no proposal can evaluate the row.
    row = int(ROOMY[-1])
    with pytest.raises(ValueError, match="more than 5 effective redshift widths below z = 0"):
        _values(_with_galaxy(STORE, row, -0.3), completeness="complete")
    # z = -0.1 is 2 widths below at the upper edge and out of reach below
    # sigma_kde = 0.02: accepted, and the warning says where it goes wrong.
    with pytest.warns(
        UserWarning, match=r"1 real galaxy at negative redshift is more than 5 .* when "
        r"sigma_kde is below 0\.02, and sigma_kde reaches 0 here",
    ):
        analysis, bound = _bound(_with_galaxy(STORE, row, -0.1), completeness="complete")

    def value(sigma_kde):
        return float(bound(theta_of(analysis, {**SURVEY, "H0": 70.0, "sigma_kde": sigma_kde})))

    assert np.isfinite(value(0.04))
    assert value(0.01) == -np.inf


def test_width_rule_below_zero_reads_real_galaxies_in_every_block(monkeypatch):
    from darksirens.catalog import types

    catalog = STORE.catalog
    monkeypatch.setattr(types, "_CHECK_BLOCK_SLOTS", 5 * catalog.zgals.shape[1])
    # Negative padding is a placeholder, whatever its value.
    padded = catalog._replace(zgals=np.where(_padding(catalog), -1.0, catalog.zgals))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_kernels_below_zero(padded, 0.0, 0.05)
    assert _bind_quietly(_with(STORE, zgals=padded.zgals), completeness="complete").tobytes() == (
        _values(STORE, completeness="complete").tobytes()
    )
    first, last = int(ROOMY[0]), int(ROOMY[-1])
    far = _with_galaxy(_with_galaxy(STORE, last, -0.2), first, -0.06).catalog
    with pytest.raises(ValueError, match=rf"2 real galaxies lie .*first: row {first}, slot 0"):
        check_kernels_below_zero(far, 0.01, 0.01)
    # Just inside the limit of 5 widths of sqrt(dz^2 + sigma_kde^2).
    width = float(np.hypot(1.0e-4, 0.01))
    edge = _with_galaxy(STORE, last, -0.999 * KERNEL_WIDTHS_BELOW_ZERO_MAX * width).catalog
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_kernels_below_zero(edge, 0.01, 0.01)


def test_width_rule_below_zero_counts_widths_of_the_active_kernel_floor():
    # The kernel's width is max(sqrt(dz^2 + sigma_kde^2), sigma_eff_floor).
    # At a 1e-5 floor a dz = 0 galaxy at z = -3e-4 is 30 widths below zero
    # (its row's catalog term is -inf at every redshift); the rule counted
    # 1e-4 widths (3) and passed it. At a 1e-3 floor one at z = -8e-4 is 0.8
    # widths below zero and evaluated correctly; the rule refused it (8).
    row = int(ROOMY[-1])
    deep = _with_galaxy(STORE, row, -3.0e-4, dz=0.0).catalog
    shallow = _with_galaxy(STORE, row, -8.0e-4, dz=0.0).catalog
    with catalog_settings(sigma_eff_floor=1.0e-5):
        with pytest.raises(
            ValueError,
            match=r"1 real galaxy lies more than 5 effective redshift widths below z = 0 "
            r".* width 1e-05 at sigma_kde = 0, 30 widths\)",
        ):
            check_kernels_below_zero(deep, 0.0, 0.0)
        with pytest.warns(UserWarning, match=r"when sigma_kde is below 6e-05"):
            check_kernels_below_zero(deep, 0.0, 0.05)
    with catalog_settings(sigma_eff_floor=1.0e-3), warnings.catch_warnings():
        warnings.simplefilter("error")
        check_kernels_below_zero(shallow, 0.0, 0.0)


# ---------------------------------------------------------------------------
# A draw count below the number of detected injections: 1/N_eff = S2/S^2 -
# 1/n_draw went negative, its round-off clamp made N_eff = +inf, and every
# reliability guard passed (the HDF5 loader refused it; in-memory stores and
# the likelihood seams did not).


def test_bind_refuses_ndraw_below_the_detected_injections():
    from dataclasses import replace

    analysis = ds.model(cosmology=COSMOLOGY, population=POPULATION)
    short = replace(INJECTIONS, ndraw=INJECTIONS.n_injections // 4)
    with pytest.raises(ValueError, match="ndraw=192 is smaller than its 768 detected injections"):
        bind_analysis(analysis, events=EVENTS, injections=short)
    # Every injection detected (a no-selection mock) is legal.
    bind_analysis(analysis, events=EVENTS, injections=replace(INJECTIONS, ndraw=INJECTIONS.n_injections))


class _VolumeRedshift:
    """A host-density extension with no parameters: the comoving-volume prior."""

    def parameter_spec(self):
        from darksirens.analysis import ParameterPlan

        return ParameterPlan(labels=(), lower=(), upper=(), prior_kinds=(), joint_constraints=())

    def log_density(self, z, pixel, cosmology, parameters, state):
        from darksirens.cosmology.volume import log_comoving_volume_prior

        return log_comoving_volume_prior(z, cosmology)

    def log_auxiliary_likelihood(self, parameters, state):
        return 0.0


def _spectral_seam(pe, sel, n_draw):
    from darksirens.cosmology.parameters import CosmologyParameters
    from darksirens.likelihood.hierarchical import spectral_siren_log_likelihood
    from darksirens.population import get_fixed_population_params

    return spectral_siren_log_likelihood(
        CosmologyParameters(H0=70.0, Om0=0.3075, w0=-1.0, wa=0.0),
        jnp.asarray(get_fixed_population_params(MODEL)),
        pe, sel, EVENTS.n_events, EVENTS.nsamp, n_draw,
        pop_model=MODEL, max_likelihood_variance=1.0e6,
    )


def _host_density_seam(pe, sel, n_draw):
    # The ordinary reducer (_validate_hierarchy_inputs) behind a host-density
    # companion's sampler target, jitted as a sampler runs it: the injections
    # are concrete constants of the traced program.
    from darksirens.likelihood.host_density import make_host_density_target

    target = make_host_density_target(
        ds.model(cosmology=COSMOLOGY, population=POPULATION),
        redshift_model=_VolumeRedshift(),
        gw_pe=pe, gw_selection=sel, pe_state=None, selection_state=None,
        n_events=EVENTS.n_events, nsamp=EVENTS.nsamp, n_draw=n_draw,
        max_likelihood_variance=1.0e6,
    )
    plan = target.parameters
    theta = 0.5 * (np.asarray(plan.lower, dtype=float) + np.asarray(plan.upper, dtype=float))
    return jax.jit(target.log_likelihood)(jnp.asarray(theta))


@pytest.mark.parametrize("seam", [_spectral_seam, _host_density_seam])
def test_likelihood_seams_refuse_ndraw_below_the_live_injections(seam):
    from darksirens.gw.runtime import make_gw_event

    def event(store):
        c = store.columns
        return make_gw_event(
            m1det=c["m1det"], m2det=c["m2det"], dL=c["dL"], chieff=c["chieff"],
            prior_wt=store.prior_wt, pixels=np.zeros(len(c["dL"]), dtype=np.int32),
        )

    pe, sel = event(EVENTS), event(INJECTIONS)
    with pytest.raises(ValueError, match="n_draw=192.0 is smaller than the 768 live"):
        seam(pe, sel, 192.0)
    assert np.isfinite(float(seam(pe, sel, 768.0)))


# ---------------------------------------------------------------------------
# The survey depth


def _with_depth(store, z_depth):
    return CatalogStore(
        path=store.path, nside=store.nside, z_depth=z_depth, catalog=store.catalog
    )


DEPTH_MODES = {
    "count_ratio_row": dict(completeness="incomplete", count_ratio="row"),
    "count_ratio_pooled": dict(completeness="incomplete", count_ratio="pooled"),
    "selection": CATALOG_MODES["selection"],
    "field_selection": CATALOG_MODES["field_selection"],
    "complete": CATALOG_MODES["complete"],
}


@pytest.mark.parametrize("mode", sorted(DEPTH_MODES))
@pytest.mark.parametrize("z_depth", (np.nan, np.inf, 0.0, -1.0, 6.0))
def test_a_survey_depth_outside_the_grid_is_refused_at_bind(mode, z_depth):
    # A NaN or zero depth dropped every galaxy from the observed branch (the
    # selection completeness then gave the catalog-free value, +11.07 against
    # -14.78 at H0 = 55); a depth beyond the grid gave a row more observed
    # hosts than galaxies. Both bound and evaluated with no error.
    analysis = ds.model(
        cosmology=COSMOLOGY,
        population=POPULATION,
        catalog=_with_depth(STORE, z_depth),
        **DEPTH_MODES[mode],
    )
    with pytest.raises(ValueError, match="z_depth"):
        bind_analysis(analysis, events=EVENTS, injections=INJECTIONS)


@pytest.mark.parametrize("z_depth", (0.22, Z_TOP))
def test_a_survey_depth_inside_the_grid_binds(z_depth):
    for kwargs in (DEPTH_MODES["count_ratio_row"], DEPTH_MODES["selection"]):
        assert np.isfinite(_values(_with_depth(STORE, z_depth), **kwargs)).all()


def test_a_mixture_names_the_catalog_whose_depth_is_refused():
    analysis = ds.model(
        cosmology=COSMOLOGY,
        population=POPULATION,
        catalog=[STORE, _with_depth(catalog_store(12), np.nan)],
        completeness="selection",
        selection=[SELECTION, SELECTION],
        catalog_sky_weighting="field",
    )
    with pytest.raises(ValueError, match=r"catalog 2 \(catalog-fixture-12\.h5\): z_depth"):
        bind_analysis(analysis, events=EVENTS, injections=INJECTIONS)


@pytest.mark.parametrize("z_depth", (np.nan, 0.0, -0.3))
def test_load_catalog_refuses_a_survey_depth_that_is_not_a_redshift(tmp_path, z_depth):
    path = _write_catalog(tmp_path / "c.h5")
    with h5py.File(path, "a") as f:
        f.attrs["z_depth"] = z_depth
    with pytest.raises(ValueError, match="z_depth must be a finite redshift above 0") as info:
        load_catalog(path)
    assert str(path) in str(info.value)
    with h5py.File(path, "a") as f:
        f.attrs["z_depth"] = 0.3
    assert load_catalog(path).z_depth == 0.3


def test_the_depth_normaliser_reads_a_depth_beyond_the_grid_as_its_end():
    # Direct callers of the kernel are not checked at bind: there a depth
    # beyond the grid gave a mass below the depth above one (1.058 for this
    # row), so N_obs * m counted more hosts than galaxies.
    from darksirens.catalog.redshift import build_catalog_kernel_state
    from darksirens.catalog.types import CatalogParameters, GalaxyCatalog
    from darksirens.cosmology.parameters import CosmologyParameters

    catalog = _jax_catalog(
        GalaxyCatalog(
            apix=1.0,
            zgals=np.array([[0.5, 2.0, 4.5]]),
            dzgals=np.array([[0.05, 0.2, 0.5]]),
            wgals=np.ones((1, 3)),
            ngals=np.array([3], dtype=np.int32),
        )
    )
    cosmo = CosmologyParameters(H0=70.0, Om0=0.3075, w0=-1.0, wa=0.0)

    def mass(z_depth):
        params = CatalogParameters(sigma_kde=0.0, z_depth=z_depth)
        state = build_catalog_kernel_state(cosmo, params, catalog)
        return float(np.exp(state.log_depth_mass[0]))

    at_top = mass(Z_TOP)
    assert abs(at_top - 1.0) < 1e-12
    for beyond in (6.0, 10.0):
        assert mass(beyond) == at_top
    assert mass(1.0) < 1.0
