from __future__ import annotations

import warnings

import h5py
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from darksirens.gw import samples as gw_samples
from darksirens.gw.samples import load_gw_store, load_selection_store

NOBS = 2
NSAMP = 3
N = NOBS * NSAMP
NSEL = 5

PE = {
    "ra": np.linspace(0.1, 1.0, N),
    "dec": np.linspace(-0.5, 0.5, N),
    "m1det": np.linspace(30.0, 40.0, N),
    "m2det": np.linspace(24.0, 32.0, N),
    "dL": np.linspace(400.0, 900.0, N),
    "chieff": np.linspace(-0.2, 0.2, N),
    "p_pe": np.linspace(1.0, 2.0, N),
    "m1src": np.linspace(20.0, 28.0, N),
    "m2src": np.linspace(16.0, 22.0, N),
}
SEL = {
    "m1det": np.linspace(31.0, 41.0, NSEL),
    "m2det": np.linspace(25.0, 33.0, NSEL),
    "dL": np.linspace(410.0, 910.0, NSEL),
    "chieff": np.linspace(-0.15, 0.15, NSEL),
    "ra": np.linspace(0.2, 1.1, NSEL),
    "dec": np.linspace(-0.4, 0.4, NSEL),
    "pdraw": np.linspace(1e-6, 5e-6, NSEL),
    "m1src": np.linspace(21.0, 29.0, NSEL),
    "m2src": np.linspace(17.0, 23.0, NSEL),
}
COMPONENT = ("a1", "a2", "cost1", "cost2")
COMPONENT_FIT = ("m1det", "q", "dL", "a1", "a2", "cost1", "cost2")


def write_pe(path, fmt="gwcat-pe-2.1", basis="chieff", *, p_pe=None):
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = fmt
        f.attrs["spin_basis"] = basis
        f.attrs["nsamp"] = NSAMP
        f.attrs["nobs"] = NOBS
        f.attrs["pe_cosmology_H0"] = 67.7
        f.attrs["pe_cosmology_Om0"] = 0.31
        if basis != "component":
            f.attrs["chi_eff_in_p_pe"] = True
            f.attrs["chi_eff_amax"] = 0.99
        data = dict(PE)
        if p_pe is not None:
            data["p_pe"] = p_pe
        for name, values in data.items():
            f.create_dataset(name, data=values)
        if basis == "component":
            for name in COMPONENT:
                values = np.linspace(0.1, 0.9, N) if name.startswith("a") else np.linspace(-0.8, 0.8, N)
                f.create_dataset(name, data=values)


def write_sel(path, fmt="gwcat-selection-2.1", basis="chieff", *, swap=True, pdraw=None, reference_amax=True):
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = fmt
        f.attrs["spin_basis"] = basis
        f.attrs["ndraw"] = 1000
        f.attrs["chi_eff_swap_applied"] = bool(swap)
        f.attrs["chi_eff_amax"] = 0.99
        if basis == "chieff_reference" and reference_amax:
            f.attrs["spin_reference_amax"] = 0.99
        data = dict(SEL)
        if pdraw is not None:
            data["pdraw"] = pdraw
        for name, values in data.items():
            f.create_dataset(name, data=values)
        if basis in ("component", "chieff_reference"):
            for name in COMPONENT:
                values = np.linspace(0.1, 0.9, NSEL) if name.startswith("a") else np.linspace(-0.8, 0.8, NSEL)
                f.create_dataset(name, data=values)


def test_pe_prior_is_normalized_per_event(tmp_path):
    path = tmp_path / "pe.h5"
    write_pe(path)
    store = load_gw_store(path)
    w = store.prior_wt.reshape(NOBS, NSAMP)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    assert store.n_events == NOBS
    assert store.nsamp == NSAMP


def test_selection_keeps_physical_pdraw_scale(tmp_path):
    path = tmp_path / "sel.h5"
    write_sel(path)
    store = load_selection_store(path)
    np.testing.assert_array_equal(store.prior_wt, SEL["pdraw"])
    assert store.ndraw == 1000
    assert store.n_injections == NSEL


def test_chieff_reference_selection_is_accepted(tmp_path):
    path = tmp_path / "ref.h5"
    write_sel(path, basis="chieff_reference", swap=True)
    store = load_selection_store(path)
    assert store.fit_columns == ("m1det", "q", "dL", "chieff")
    np.testing.assert_array_equal(store.prior_wt, SEL["pdraw"])


def test_chieff_reference_requires_named_reference_prior(tmp_path):
    path = tmp_path / "ref_bad.h5"
    write_sel(path, basis="chieff_reference", swap=True, reference_amax=False)
    with pytest.raises(RuntimeError, match="spin_reference_amax"):
        load_selection_store(path)


def test_component_basis_requires_component_model(tmp_path):
    pe = tmp_path / "pe_component.h5"
    write_pe(pe, basis="component")
    with pytest.raises(RuntimeError, match="ADVISORY"):
        load_gw_store(pe)
    store = load_gw_store(pe, fit_columns=COMPONENT_FIT)
    assert store.fit_columns == COMPONENT_FIT

    sel = tmp_path / "sel_component.h5"
    write_sel(sel, basis="component", swap=False)
    with pytest.raises(RuntimeError, match="ADVISORY"):
        load_selection_store(sel)
    store = load_selection_store(sel, fit_columns=COMPONENT_FIT)
    assert store.fit_columns == COMPONENT_FIT


def test_zero_ppe_is_legal_but_zero_pdraw_is_not(tmp_path):
    pe = tmp_path / "pe_zero.h5"
    p = PE["p_pe"].copy()
    p[0] = 0.0
    write_pe(pe, p_pe=p)
    with pytest.warns(RuntimeWarning, match="p_pe == 0"):
        store = load_gw_store(pe)
    assert store.prior_wt[0] == 0.0

    sel = tmp_path / "sel_zero.h5"
    pdraw = SEL["pdraw"].copy()
    pdraw[0] = 0.0
    write_sel(sel, pdraw=pdraw)
    with pytest.raises(RuntimeError, match="non-positive"):
        load_selection_store(sel)


def test_bad_sky_and_mass_order_are_rejected(tmp_path):
    pe = tmp_path / "bad.h5"
    write_pe(pe)
    with h5py.File(pe, "a") as f:
        f["ra"][0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        load_gw_store(pe)

    sel = tmp_path / "badmass.h5"
    write_sel(sel)
    with h5py.File(sel, "a") as f:
        f["m2det"][0] = f["m1det"][0] + 1.0
    with pytest.raises(RuntimeError, match="exceeds"):
        load_selection_store(sel)


def test_singleton_column_cannot_broadcast(tmp_path):
    pe = tmp_path / "short.h5"
    write_pe(pe)
    with h5py.File(pe, "a") as f:
        del f["ra"]
        f.create_dataset("ra", data=[0.25])
    with pytest.raises(RuntimeError, match="expected"):
        load_gw_store(pe)


def _drop_sky(path, *names, available=None):
    with h5py.File(path, "a") as f:
        for name in names:
            del f[name]
        if available is not None:
            f.attrs["sky_position_available"] = np.array(available)


def test_selection_without_sky_positions_loads(tmp_path):
    # LVK publishes the O1 and O2 injections of its cumulative mixture without
    # sky positions; gwcat then exports neither ra nor dec, and says so.
    path = tmp_path / "skyless.h5"
    write_sel(path, basis="chieff_reference")
    _drop_sky(path, "ra", "dec", available=[False])
    store = load_selection_store(path)
    assert "ra" not in store.columns and "dec" not in store.columns
    for name in ("m1det", "m2det", "dL", "chieff", "m1src", "m2src"):
        np.testing.assert_array_equal(store.columns[name], SEL[name])
    np.testing.assert_array_equal(store.prior_wt, SEL["pdraw"])
    assert store.n_injections == NSEL


def test_selection_with_sky_positions_loads_them(tmp_path):
    path = tmp_path / "sky.h5"
    write_sel(path)
    _drop_sky(path, available=[True])
    store = load_selection_store(path)
    for name, values in SEL.items():
        np.testing.assert_array_equal(store.columns[name], values)


def test_selection_sky_positions_are_both_or_neither(tmp_path):
    half = tmp_path / "half.h5"
    write_sel(half)
    _drop_sky(half, "dec")
    with pytest.raises(RuntimeError, match=r"missing datasets: dec\."):
        load_selection_store(half)

    declared = tmp_path / "declared.h5"
    write_sel(declared)
    _drop_sky(declared, "ra", "dec", available=[True])
    with pytest.raises(RuntimeError, match=r"sky_position_available=\[True\] but carries neither ra nor dec"):
        load_selection_store(declared)


def test_selection_sky_checks_still_apply_to_stored_positions(tmp_path):
    placeholders = tmp_path / "placeholders.h5"
    write_sel(placeholders)
    with h5py.File(placeholders, "a") as f:
        f["ra"][0] = np.nan
        f["dec"][0] = np.nan
        f.attrs["sky_position_available"] = np.array([True, False])
    with pytest.raises(RuntimeError, match="non-finite") as excinfo:
        load_selection_store(placeholders)
    assert "sky_position_available=[True, False]" in str(excinfo.value)

    out_of_range = tmp_path / "range.h5"
    write_sel(out_of_range)
    with h5py.File(out_of_range, "a") as f:
        f["dec"][0] = 2.0
    with pytest.raises(RuntimeError, match="'dec' contains 1 values outside"):
        load_selection_store(out_of_range)


def test_pe_store_still_requires_sky_positions(tmp_path):
    path = tmp_path / "pe_skyless.h5"
    write_pe(path)
    _drop_sky(path, "ra", "dec")
    with pytest.raises(RuntimeError, match="missing datasets: ra, dec"):
        load_gw_store(path)


def test_tuple_loader_refuses_a_skyless_selection_store(tmp_path):
    path = tmp_path / "skyless_tuple.h5"
    write_sel(path)
    _drop_sky(path, "ra", "dec", available=[False])
    with pytest.raises(RuntimeError, match=r"missing datasets: ra, dec\), but load_selection_samples"):
        gw_samples.load_selection_samples(path)


def test_ndraw_must_cover_detected_rows(tmp_path):
    path = tmp_path / "ndraw.h5"
    write_sel(path)
    with h5py.File(path, "a") as f:
        f.attrs.modify("ndraw", 3)
    with pytest.raises(RuntimeError, match="smaller"):
        load_selection_store(path)


def test_declared_unswapped_chieff_density_is_folded_in(tmp_path, monkeypatch):
    path = tmp_path / "unswapped.h5"
    write_sel(path, swap=False)
    monkeypatch.setattr(
        gw_samples,
        "chi_eff_prior_logprob",
        lambda chieff, m1src, m2src, amax=0.99: np.full(np.shape(chieff), np.log(2.0)),
    )
    store = load_selection_store(path)
    np.testing.assert_allclose(store.prior_wt, 2.0 * SEL["pdraw"])


# ---------------------------------------------------------------------------
# The chi_eff fold with gwcat's real prior (the test above replaces it with a
# constant, so it cannot see the support). gwcat's plain logprob returns a
# finite ~1e-12 density past amax; the fold must treat that as outside.

def _write_unfolded_pe(path, chieff=None, p_pe=None, **attrs):
    write_pe(path, p_pe=p_pe)
    with h5py.File(path, "a") as f:
        f.attrs.modify("chi_eff_in_p_pe", False)
        for name, value in attrs.items():
            f.attrs[name] = value
        if chieff is not None:
            f["chieff"][...] = chieff
    return path


def test_declared_unfolded_pe_chieff_density_is_folded_in(tmp_path, monkeypatch):
    # The PE fold multiplies p_pe by the chi_eff prior; this runs without
    # gwcat, so the fold's direction is checked in every environment. The stub
    # must depend on chi_eff: a constant cancels in the per-event normalisation.
    monkeypatch.setattr(
        gw_samples,
        "chi_eff_prior_logprob",
        lambda chieff, m1src, m2src, amax=0.99: np.log1p(np.abs(np.asarray(chieff))),
    )
    store = load_gw_store(_write_unfolded_pe(tmp_path / "pe_fold_stub.h5"))
    w = (PE["p_pe"] * (1.0 + np.abs(PE["chieff"]))).reshape(NOBS, NSAMP)
    np.testing.assert_allclose(
        store.prior_wt, (w / w.sum(axis=1, keepdims=True)).ravel(), rtol=1e-14, atol=0
    )


def test_selection_fold_refuses_an_injection_beyond_amax(tmp_path):
    pytest.importorskip("gwcat.spin")
    # At m1 = 50, m2 = 25 gwcat's unmasked grid returns 2.7e-12 here, not zero.
    chieff, m1src, m2src = SEL["chieff"].copy(), SEL["m1src"].copy(), SEL["m2src"].copy()
    chieff[-1], m1src[-1], m2src[-1] = 0.995, 50.0, 25.0
    path = tmp_path / "unswapped_out.h5"
    write_sel(path, swap=False)
    with h5py.File(path, "a") as f:
        f["chieff"][...] = chieff
        f["m1src"][...] = m1src
        f["m2src"][...] = m2src
    with pytest.raises(RuntimeError, match="1 detected injection.*outside the chi_eff prior support"):
        load_selection_store(path)


def test_selection_fold_refuses_a_non_finite_ceiling(tmp_path):
    path = tmp_path / "unswapped_nan.h5"
    write_sel(path, swap=False)
    with h5py.File(path, "a") as f:
        f.attrs.modify("chi_eff_amax", np.nan)
    with pytest.raises(RuntimeError, match="not a positive finite spin ceiling"):
        load_selection_store(path)


def test_chi_eff_prior_is_minus_inf_beyond_amax():
    pytest.importorskip("gwcat.spin")
    logp = gw_samples.chi_eff_prior_logprob(
        np.array([0.1, 0.985, 0.995]), np.full(3, 50.0), np.full(3, 25.0), amax=0.99
    )
    assert np.isfinite(logp[:2]).all()
    assert logp[2] == -np.inf


def test_pe_fold_matches_the_support_gated_gwcat_prior(tmp_path):
    spin = pytest.importorskip("gwcat.spin")
    store = load_gw_store(_write_unfolded_pe(tmp_path / "pe_fold.h5"))
    logp, inside = spin.chi_eff_prior_logprob_in_support(
        PE["chieff"], PE["m1src"], PE["m2src"], amax=0.99
    )
    assert inside.all()
    expected = (PE["p_pe"] * np.exp(logp)).reshape(NOBS, NSAMP)
    expected = (expected / expected.sum(axis=1, keepdims=True)).ravel()
    np.testing.assert_allclose(store.prior_wt, expected, rtol=1e-15, atol=0)


def test_pe_fold_refuses_a_sample_beyond_amax(tmp_path):
    pytest.importorskip("gwcat.spin")
    chieff = PE["chieff"].copy()
    chieff[4] = 0.995
    path = _write_unfolded_pe(tmp_path / "pe_out.h5", chieff=chieff)
    with h5py.File(path, "a") as f:
        f["m1src"][4], f["m2src"][4] = 50.0, 25.0
    with pytest.raises(RuntimeError, match=r"1 posterior sample\(s\) in 1 event\(s\) \[event 1 \(1\)\]"):
        load_gw_store(path)


@pytest.mark.parametrize(
    "scalar, a1, a2",
    [
        (np.nan, [0.99, 0.99], [0.99, 0.05]),  # mixed ceilings: gwcat writes a NaN scalar
        (0.99, [0.99, 0.99], [0.05, 0.05]),  # one asymmetric (NSBH-like) pair
    ],
)
def test_pe_fold_refuses_per_event_ceilings_it_cannot_fold(tmp_path, scalar, a1, a2):
    path = _write_unfolded_pe(
        tmp_path / "pe_ceilings.h5",
        chi_eff_amax_1_per_event=np.asarray(a1),
        chi_eff_amax_2_per_event=np.asarray(a2),
    )
    with h5py.File(path, "a") as f:
        f.attrs.modify("chi_eff_amax", scalar)
    with pytest.raises(RuntimeError, match=r"per-body spin ceilings \(amax_1, amax_2\)"):
        load_gw_store(path)


@pytest.mark.parametrize(
    "recorded, match",
    [
        ({"chi_eff_amax_1_per_event": np.full(NOBS, 0.99)}, "but not chi_eff_amax_2_per_event"),
        ({"chi_eff_amax_2_per_event": np.full(NOBS, 0.99)}, "but not chi_eff_amax_1_per_event"),
        (
            {"chi_eff_amax_1_per_event": np.full(NOBS + 1, 0.99),
             "chi_eff_amax_2_per_event": np.full(NOBS + 1, 0.99)},
            r"not one ceiling per event \(2,\)",
        ),
    ],
)
def test_pe_fold_refuses_per_event_ceilings_it_cannot_check(tmp_path, recorded, match):
    path = _write_unfolded_pe(tmp_path / "pe_partial.h5", **recorded)
    with pytest.raises(RuntimeError, match=match):
        load_gw_store(path)


def test_pe_fold_keeps_one_shared_symmetric_ceiling(tmp_path):
    pytest.importorskip("gwcat.spin")
    plain = load_gw_store(_write_unfolded_pe(tmp_path / "plain.h5"))
    recorded = load_gw_store(_write_unfolded_pe(
        tmp_path / "recorded.h5",
        chi_eff_amax_1_per_event=np.full(NOBS, 0.99),
        chi_eff_amax_2_per_event=np.full(NOBS, 0.99),
    ))
    np.testing.assert_array_equal(recorded.prior_wt, plain.prior_wt)
    # One ceiling recorded twice is compared to 1e-9, as gwcat compares it.
    rounded = load_gw_store(_write_unfolded_pe(
        tmp_path / "rounded.h5",
        chi_eff_amax_1_per_event=np.full(NOBS, 0.99 * (1.0 + 1.0e-12)),
        chi_eff_amax_2_per_event=np.full(NOBS, 0.99),
    ))
    np.testing.assert_array_equal(rounded.prior_wt, plain.prior_wt)
    # A float32 record is another ceiling; the refusal shows its digits.
    single = _write_unfolded_pe(
        tmp_path / "single.h5",
        chi_eff_amax_1_per_event=np.full(NOBS, 0.99, dtype=np.float32),
        chi_eff_amax_2_per_event=np.full(NOBS, 0.99, dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match=r"\(0\.9900000095367432, 0\.9900000095367432\)"):
        load_gw_store(single)


def test_pe_event_with_no_positive_p_pe_is_refused(tmp_path):
    p = PE["p_pe"].copy()
    p[NSAMP:] = 0.0
    path = tmp_path / "pe_empty_event.h5"
    write_pe(path, p_pe=p)
    with pytest.raises(RuntimeError, match=r"1 event\(s\) \[event 1\] have p_pe == 0 for every sample"):
        load_gw_store(path)


def test_zero_weighted_pe_samples_are_reported(tmp_path):
    p = PE["p_pe"].copy()
    p[0] = 0.0
    path = tmp_path / "pe_partial.h5"
    write_pe(path, p_pe=p)
    with pytest.warns(RuntimeWarning, match=r"1 sample\(s\) in 1 event\(s\) have p_pe == 0"):
        load_gw_store(path)


def test_bootstrapped_pe_events_are_reported(tmp_path):
    path = tmp_path / "pe_bootstrap.h5"
    write_pe(path)
    with h5py.File(path, "a") as f:
        f.attrs["n_unique_samples_per_event"] = np.array([NSAMP, 2])
        f.attrs["resampled_with_replacement"] = True
    with pytest.warns(RuntimeWarning, match=r"1 event\(s\) were bootstrapped.*event 1 \(2\).*up to 2\.5"):
        load_gw_store(path)

    with h5py.File(path, "a") as f:
        f.attrs.modify("n_unique_samples_per_event", np.array([NSAMP, NSAMP]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_gw_store(path)


# ---------------------------------------------------------------------------
# One event, one block. gwcat's waveform_policy='all' writes an event once per
# sample set and only flags it (homogeneous_sample_sets=False, repeated
# event_names); the likelihood would count every block as a detection.

@pytest.mark.parametrize(
    "attrs, match",
    [
        ({"event_names": np.asarray(["GW_A", "GW_A"], dtype="S")},
         r"1 event\(s\) appear more than once in event_names \(\['GW_A'\]\)"),
        ({"event_names": np.asarray(["GW_A", "GW_B"], dtype="S"),
          "homogeneous_sample_sets": False, "waveform_policy": "all"},
         r"homogeneous_sample_sets=False \(waveform_policy='all'\)"),
        ({"event_names": np.asarray(["GW_A"], dtype="S")},
         r"1 event_names for nobs=2"),
    ],
)
def test_pe_store_holding_an_event_more_than_once_is_refused(tmp_path, attrs, match):
    path = tmp_path / "pe_repeated.h5"
    write_pe(path)
    with h5py.File(path, "a") as f:
        for name, value in attrs.items():
            f.attrs[name] = value
    with pytest.raises(RuntimeError, match=r"does not hold exactly one sample block per event: .*" + match):
        load_gw_store(path)


def test_pe_store_with_one_block_per_named_event_loads(tmp_path):
    path = tmp_path / "pe_named.h5"
    write_pe(path)
    with h5py.File(path, "a") as f:
        f.attrs["event_names"] = np.asarray(["GW_A", "GW_B"], dtype="S")
        f.attrs["homogeneous_sample_sets"] = True
    store = load_gw_store(path)
    assert store.event_names == ("GW_A", "GW_B")
    unnamed = tmp_path / "pe_unnamed.h5"
    write_pe(unnamed)
    np.testing.assert_array_equal(store.prior_wt, load_gw_store(unnamed).prior_wt)
