"""Tabulate the selection integral ``log mu`` on a parameter grid and interpolate it.

``bind_analysis(..., log_mu_table=...)`` (or ``ds.infer`` and ``ds.log_likelihood``)
then reads ``log mu`` from the table instead of summing over a set of injections.
The table records its per-node Monte-Carlo error and its interpolation error. The
likelihood reads them as the effective sample size ``N_eff = 1 / Var(log mu)``, so
the selection guards and the Monte-Carlo correction act on them as they act on the
``N_eff`` of an injection sum. Binding a table with more than
``MAX_RECOMMENDED_AXES`` axes warns.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from darksirens.cosmology._interpolation import interpnd

# Written to and required in every table file.
FORMAT_VERSION = "darksirens-log-mu-table-1.0"
# Number of axes above which binding a table warns.
MAX_RECOMMENDED_AXES = 4


@dataclass(frozen=True, eq=False)
class LogMuTable:
    """Hold a tabulated ``log mu`` on a rectilinear grid and its error budget.

    Parameters
    ----------
    labels : sequence of str
        Parameter label of each axis, in axis order. An axis may also be the
        ASCII name of a population parameter, as in ``Population(fixed=...)``.
    nodes : sequence of array_like
        Strictly increasing node values of each axis, at least two per axis.
    log_mu : array_like
        ``log mu`` at every node, of shape ``tuple(len(n) for n in nodes)``.
    log_mu_err : array_like
        Monte-Carlo standard error of ``log mu`` at every node, of the same
        shape.
    interp_err : float
        Estimate of the interpolation error, in nats.
    fixed : mapping of str to float, optional
        Value of every parameter held fixed when the table was built, by label
        or ASCII name. Binding requires it to hold every parameter the analysis
        fixes that is not an axis, at the analysis's value.

    Raises
    ------
    ValueError
        If the labels are not unique non-empty strings, an axis has fewer than
        two nodes or nodes that are not finite and strictly increasing,
        ``log_mu`` or ``log_mu_err`` does not have the shape of the node grid or
        holds a non-finite value, an error is negative or not finite, or a
        ``fixed`` key is an axis or its value is not finite.
    """

    labels: tuple[str, ...]
    nodes: tuple[np.ndarray, ...]
    log_mu: np.ndarray
    log_mu_err: np.ndarray
    interp_err: float
    fixed: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        labels = tuple(self.labels)
        if not all(isinstance(label, str) and label for label in labels):
            raise ValueError(f"axis labels must be non-empty strings, got {list(labels)}")
        if len(set(labels)) != len(labels):
            raise ValueError(f"axis labels {list(labels)} name a parameter twice")
        nodes = tuple(np.asarray(n, dtype=np.float64) for n in self.nodes)
        if len(nodes) != len(labels):
            raise ValueError(f"{len(labels)} axis labels but {len(nodes)} node arrays")
        for label, n in zip(labels, nodes):
            if n.ndim != 1 or n.size < 2 or not np.all(np.isfinite(n)):
                raise ValueError(f"axis {label!r} must have >= 2 finite nodes in a 1-D array")
            if not np.all(np.diff(n) > 0):
                raise ValueError(f"the nodes of axis {label!r} must strictly increase")
        shape = tuple(n.size for n in nodes)
        log_mu = np.asarray(self.log_mu, dtype=np.float64)
        log_mu_err = np.asarray(self.log_mu_err, dtype=np.float64)
        for name, array in (("log_mu", log_mu), ("log_mu_err", log_mu_err)):
            if array.shape != shape:
                raise ValueError(
                    f"{name} has shape {array.shape}, not that of the node grid {shape}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite at every node")
        if np.any(log_mu_err < 0):
            raise ValueError("log_mu_err must be >= 0")
        interp_err = float(self.interp_err)
        if not (math.isfinite(interp_err) and interp_err >= 0):
            raise ValueError(f"interp_err must be finite and >= 0, got {interp_err}")
        fixed = {}
        for key, value in dict(self.fixed).items():
            if not isinstance(key, str) or key in labels:
                raise ValueError(f"fixed key {key!r} must be a string that is not an axis")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"fixed value of {key!r} must be finite, got {value}")
            fixed[key] = value
        for name, value in (
            ("labels", labels),
            ("nodes", nodes),
            ("log_mu", log_mu),
            ("log_mu_err", log_mu_err),
            ("interp_err", interp_err),
            ("fixed", fixed),
        ):
            object.__setattr__(self, name, value)

    @property
    def sigma_log_mu(self) -> float:
        """Return the total error budget of ``log mu``.

        Returns
        -------
        float
            Largest per-node Monte-Carlo error and the interpolation error,
            added in quadrature, in nats.
        """
        return float(np.sqrt(float(np.max(self.log_mu_err)) ** 2 + self.interp_err ** 2))


def check_axes_cover_sampled(
    table_labels: Sequence[str],
    sampled_labels: Sequence[str],
) -> None:
    """Check that every sampled parameter is an axis of the table.

    Parameters
    ----------
    table_labels : sequence of str
        Label of each axis of the table.
    sampled_labels : sequence of str
        Label of each sampled parameter of the analysis.

    Raises
    ------
    ValueError
        If a sampled parameter is not an axis of the table.
    """
    axes = set(table_labels)
    missing = [label for label in sampled_labels if label not in axes]
    if missing:
        raise ValueError(
            f"the log mu table has no axis for the sampled parameter(s) {missing}: "
            "log mu must be tabulated along every sampled parameter"
        )


def _read(f, name):
    """Return dataset ``name`` of an open table file.

    Parameters
    ----------
    f : h5py.File
        Open table file.
    name : str
        Path of the dataset in the file.

    Returns
    -------
    ndarray
        Values of the dataset.

    Raises
    ------
    ValueError
        If the file has no such dataset.
    """
    if not isinstance(f.get(name), h5py.Dataset):
        raise ValueError(f"no dataset {name!r}")
    return f[name][()]


def load_log_mu_table(path) -> LogMuTable:
    """Read a table written by :func:`save_log_mu_table`.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the HDF5 file.

    Returns
    -------
    LogMuTable
        Table stored in the file.

    Raises
    ------
    ValueError
        If the file's ``format_version`` is missing or unknown, a dataset or
        attribute is missing or malformed, there are node arrays beyond the
        labels, or the stored table is invalid (see :class:`LogMuTable`).
    """
    try:
        with h5py.File(path, "r") as f:
            version = f.attrs.get("format_version")
            if isinstance(version, bytes):
                version = version.decode()
            if version != FORMAT_VERSION:
                raise ValueError(f"format_version {version!r} is not {FORMAT_VERSION!r}")
            labels = tuple(
                s.decode() if isinstance(s, bytes) else str(s) for s in _read(f, "labels")
            )
            nodes = tuple(_read(f, f"nodes/{i}") for i in range(len(labels)))
            if len(f["nodes"]) != len(nodes):
                raise ValueError(f"{len(labels)} axis labels but {len(f['nodes'])} node arrays")
            log_mu = _read(f, "log_mu")
            log_mu_err = _read(f, "log_mu_err")
            if "interp_err" not in f.attrs or "fixed" not in f.attrs:
                raise ValueError("the attributes interp_err and fixed are required")
            interp_err = f.attrs["interp_err"]
            fixed = json.loads(f.attrs["fixed"])
            if not isinstance(fixed, dict):
                raise ValueError("fixed must be a JSON object")
        return LogMuTable(labels, nodes, log_mu, log_mu_err, interp_err, fixed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"log mu table {str(path)!r}: {exc}") from None


def save_log_mu_table(path, table: LogMuTable) -> None:
    """Write a table, including its error budget and fixed values.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the HDF5 file to write.
    table : LogMuTable
        Table to store.
    """
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["interp_err"] = table.interp_err
        f.attrs["fixed"] = json.dumps(table.fixed)
        f.create_dataset("labels", data=np.array([s.encode() for s in table.labels]))
        grp = f.create_group("nodes")
        for i, n in enumerate(table.nodes):
            grp.create_dataset(str(i), data=n)
        f.create_dataset("log_mu", data=table.log_mu)
        f.create_dataset("log_mu_err", data=table.log_mu_err)


def log_mu_table_arrays(table: LogMuTable) -> dict:
    """Return the arrays the interpolator reads, as a pytree of JAX arrays.

    Parameters
    ----------
    table : LogMuTable
        Table to interpolate.

    Returns
    -------
    dict
        ``nodes`` (one array per axis), ``log_mu``, and ``var``, the
        Monte-Carlo variance of ``log mu`` at every node.
    """
    return {
        "nodes": tuple(jnp.asarray(n, dtype=jnp.float64) for n in table.nodes),
        "log_mu": jnp.asarray(table.log_mu, dtype=jnp.float64),
        "var": jnp.asarray(np.square(table.log_mu_err), dtype=jnp.float64),
    }


def make_log_mu_interpolator(table: LogMuTable, arrays: Mapping | None = None):
    """Build a jit-friendly multilinear interpolator of ``log mu`` and its ``N_eff``.

    Parameters
    ----------
    table : LogMuTable
        Table to interpolate.
    arrays : mapping, optional
        :func:`log_mu_table_arrays` of ``table``, passed by a jitted caller
        that takes them as arguments.

    Returns
    -------
    callable
        Function ``f(values) -> (log_mu, n_eff)``, where ``values`` is a
        sequence of scalars in the table's axis order and
        ``n_eff = 1 / (interp(log_mu_err**2) + interp_err**2)``, the
        effective sample size of ``log mu`` (``inf`` for a table without
        error). It raises ``ValueError`` at a concrete point outside the
        table or at NaN; under ``jax.jit`` it returns ``(-inf, 0)`` there,
        which every selection guard turns into a log-likelihood of ``-inf``.
    """
    arrays = log_mu_table_arrays(table) if arrays is None else arrays
    nodes = arrays["nodes"]
    interp_var = table.interp_err ** 2

    def log_mu_at(values):
        check_inside_table(table, dict(zip(table.labels, values)))
        coords = [jnp.asarray(v, dtype=jnp.float64) for v in values]
        log_mu = interpnd(coords, nodes, arrays["log_mu"], fill_value=-jnp.inf)
        var = interpnd(coords, nodes, arrays["var"]) + interp_var
        positive = var > 0
        n_eff = jnp.where(positive, 1.0 / jnp.where(positive, var, 1.0), jnp.inf)
        return log_mu, jnp.where(jnp.isfinite(log_mu), n_eff, 0.0)

    return log_mu_at


def make_plan_log_mu_fn(
    table: LogMuTable,
    sampled_labels: Sequence[str],
    fixed_values: Mapping[str, float],
    arrays: Mapping | None = None,
):
    """Return a function that maps the sampled parameter vector to ``(log_mu, n_eff)``.

    Parameters
    ----------
    table : LogMuTable
        Table to interpolate, with axes named by label.
    sampled_labels : sequence of str
        Label of each entry of ``theta``, in order.
    fixed_values : mapping of str to float
        Value of each parameter the analysis holds fixed.
    arrays : mapping, optional
        As in :func:`make_log_mu_interpolator`.

    Returns
    -------
    callable
        Function of the sampled vector ``theta`` returning ``(log_mu, n_eff)``
        (see :func:`make_log_mu_interpolator`).
    """
    interp = make_log_mu_interpolator(table, arrays)
    index = {label: i for i, label in enumerate(sampled_labels)}
    constants = {
        label: float(fixed_values[label]) for label in table.labels if label not in index
    }

    def log_mu_at_theta(theta):
        return interp(
            [theta[index[label]] if label in index else constants[label] for label in table.labels]
        )

    return log_mu_at_theta


def prior_escapes(
    table: LogMuTable,
    lower: Mapping[str, float],
    upper: Mapping[str, float],
) -> list[str]:
    """Return the axes whose prior range escapes the table's node span.

    Parameters
    ----------
    table : LogMuTable
        Table to check.
    lower, upper : mapping of str to float
        Prior bounds by parameter label.

    Returns
    -------
    list of str
        One message per escaping axis, giving its prior range and the table's
        span. Empty if the table covers the prior.
    """
    bad = []
    for label, n in zip(table.labels, table.nodes):
        lo, hi = lower.get(label), upper.get(label)
        if lo is None or hi is None:
            continue
        if lo < float(n[0]) or hi > float(n[-1]):
            bad.append(
                f"{label}: prior [{lo:g}, {hi:g}] escapes table span "
                f"[{float(n[0]):g}, {float(n[-1]):g}]"
            )
    return bad


def check_inside_table(table: LogMuTable, values: Mapping[str, object]) -> None:
    """Check that a point lies inside the table's grid.

    Parameters
    ----------
    table : LogMuTable
        Table to check against.
    values : mapping of str to array
        Value by parameter label. An axis missing from it, or whose value is
        being traced by JAX, is not checked.

    Raises
    ------
    ValueError
        If a value is NaN or outside the node span of its axis.
    """
    for label, n in zip(table.labels, table.nodes):
        value = values.get(label)
        if value is None or isinstance(value, jax.core.Tracer):
            continue
        value = np.asarray(value, dtype=float)
        if not np.all((value >= n[0]) & (value <= n[-1])):
            raise ValueError(
                f"{label} = {value} is outside the log mu table, which spans "
                f"[{float(n[0]):g}, {float(n[-1]):g}]: log mu is not tabulated there"
            )


def log_mu_table_digest(table: LogMuTable) -> str:
    """Return the SHA-256 of the table's values, whatever its axes are named.

    The digest covers the nodes, ``log_mu``, ``log_mu_err``, ``interp_err``,
    and the fixed values, as little-endian float64, not the axis labels or
    the keys of ``fixed``: a table that names a population parameter by label
    and one that names it by ASCII name have the same digest.

    Parameters
    ----------
    table : LogMuTable
        Table to digest.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    h = hashlib.sha256()
    fixed = np.sort(np.fromiter(table.fixed.values(), dtype=np.float64, count=len(table.fixed)))
    arrays = (*table.nodes, table.log_mu, table.log_mu_err, [table.interp_err], fixed)
    for array in arrays:
        a = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


__all__ = [
    "FORMAT_VERSION",
    "LogMuTable",
    "MAX_RECOMMENDED_AXES",
    "load_log_mu_table",
    "log_mu_table_digest",
    "make_log_mu_interpolator",
    "save_log_mu_table",
]
