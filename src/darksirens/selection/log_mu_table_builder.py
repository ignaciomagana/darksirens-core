"""Build a :class:`~darksirens.selection.log_mu_table.LogMuTable` from a set of injections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from darksirens.gw.types import GWStore, SelectionStore
from darksirens.runtime_binding import _population_labels_by_name, bind_analysis
from darksirens.selection.log_mu_table import (
    LogMuTable,
    log_mu_table_settings,
    make_log_mu_interpolator,
)


def _placeholder_events(injections: SelectionStore) -> GWStore:
    """Build a one-sample event store for a likelihood whose ``log mu`` alone is read.

    Parameters
    ----------
    injections : SelectionStore
        Injections of the table. The first one is the sample.

    Returns
    -------
    GWStore
        Store of one event with one sample and no attributes.
    """
    columns = {"ra": np.zeros(1), "dec": np.zeros(1)}
    columns.update({key: np.asarray(value)[:1] for key, value in injections.columns.items()})
    return GWStore(
        format_version=injections.format_version,
        path="<no events: log mu table build>",
        fit_columns=injections.fit_columns,
        columns=columns,
        attrs={},
        n_events=1,
        nsamp=1,
        prior_wt=np.ones(1),
    )


def build_log_mu_table(
    analysis,
    *,
    injections,
    nodes: Mapping[str, object],
    n_check: int = 64,
    seed: int = 0,
    sel_batch_size: int | None = None,
) -> LogMuTable:
    """Tabulate the selection integral of an analysis on a grid of its sampled parameters.

    ``log mu`` and its ``N_eff`` at each node are those of the likelihood that
    ``ds.infer`` would sample with ``injections``. The Monte-Carlo error of a
    node is ``1 / sqrt(N_eff)``. The interpolation error is the largest
    difference between the interpolated and the exact ``log mu`` at the centers
    of ``n_check`` grid cells, drawn without replacement.

    Parameters
    ----------
    analysis : Analysis
        Spectral, incomplete-catalog, or complete-catalog analysis.
    injections : SelectionStore
        Injections to sum over.
    nodes : mapping of str to array_like
        Node values of every sampled parameter, by label or ASCII name. The
        order of the mapping is the order of the axes.
    n_check : int, optional
        Number of cells at which the interpolation is checked.
    seed : int, optional
        Seed of the draw of those cells.
    sel_batch_size : int, optional
        As in ``bind_analysis``.

    Returns
    -------
    LogMuTable
        Table with the fixed values and settings of ``analysis`` and the
        attributes of ``injections``.

    Raises
    ------
    ValueError
        If ``nodes`` does not name exactly the sampled parameters,
        ``n_check`` is not positive, or ``log mu`` is not finite at a node or
        at a checked point.
    """
    if n_check < 1:
        raise ValueError(f"n_check must be at least 1, got {n_check}")
    plan = analysis.parameters
    by_name = _population_labels_by_name(analysis)
    labels = tuple(by_name.get(axis, axis) for axis in nodes)
    if sorted(labels) != sorted(plan.labels):
        raise ValueError(
            f"nodes must name every sampled parameter once: got {list(labels)}, "
            f"sampled {list(plan.labels)}"
        )
    axes = tuple(np.asarray(values, dtype=np.float64) for values in nodes.values())
    # Without attributes, binding does not check the injections against the placeholder.
    bound = bind_analysis(
        analysis,
        events=_placeholder_events(injections),
        injections=replace(injections, attrs={}),
        sel_batch_size=sel_batch_size,
    )
    order = [labels.index(label) for label in plan.labels]

    def injection_log_mu_at(point):
        """Return the log mu and N_eff at a point in the sampled parameter space."""
        found = bound.diagnostics(np.array([point[i] for i in order]))
        log_mu, n_eff = float(found.log_mu), float(found.n_eff)
        if not np.isfinite(log_mu):
            at = ", ".join(f"{label} = {value:g}" for label, value in zip(labels, point))
            raise ValueError(f"log mu is {log_mu} at {at}: no injection has weight there")
        return log_mu, n_eff

    # Build the table with zeroes, then fill it in.
    shape = tuple(axis.size for axis in axes)
    table = LogMuTable(
        labels, axes, np.zeros(shape), np.zeros(shape), 0.0,
        fixed=plan.fixed_values(), settings=log_mu_table_settings(analysis),
        injection_attrs=injections.attrs,
    )
    log_mu, n_eff = np.zeros(shape), np.zeros(shape)
    for index in np.ndindex(shape):
        log_mu[index], n_eff[index] = injection_log_mu_at([axis[i] for axis, i in zip(axes, index)])
    table = replace(table, log_mu=log_mu, log_mu_err=1.0 / np.sqrt(n_eff))

    # Find the worst interpolation error at the centers of n_check cells drawn without replacement.
    interpolate = make_log_mu_interpolator(table)
    cells = tuple(size - 1 for size in shape)
    n_cells = int(np.prod(cells))
    drawn = np.random.default_rng(seed).choice(n_cells, min(n_check, n_cells), replace=False)
    worst = 0.0
    for index in zip(*np.unravel_index(drawn, cells)):
        center = [0.5 * (axis[i] + axis[i + 1]) for axis, i in zip(axes, index)]
        worst = max(worst, abs(float(interpolate(center)[0]) - injection_log_mu_at(center)[0]))
    return replace(table, interp_err=worst)


__all__ = ["build_log_mu_table"]
