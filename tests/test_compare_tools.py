"""The legacy-parity comparators in tools/ accept only matching non-finite values.

A probe that writes raw floats (``json.dump(..., allow_nan=True)``, or the
default ``json.dumps``) can hand a comparator NaN or +-inf. A NaN on one side
only, or two different infinities, is a parity failure: ``abs(x - y)`` is then
NaN or inf, and a tolerance test on it alone (``err > rtol * abs(x)``) is False,
so it must be decided before the arithmetic.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"

# compare_cosmology_probe.py takes unlabelled probes; the others refuse a probe
# that is not labelled legacy/candidate.
LABELLED = (
    "compare_spectral_probe.py",
    "compare_catalog_kernel_probe.py",
    "compare_catalog_completeness_probe.py",
)
COMPARATORS = LABELLED + ("compare_cosmology_probe.py",)

NAN, INF = float("nan"), float("inf")


def _run(tmp_path, tool, legacy, candidate):
    paths = []
    for label, values in (("legacy", legacy), ("candidate", candidate)):
        payload = {"v": list(values)}
        if tool in LABELLED:
            payload["implementation"] = label
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(payload, allow_nan=True))
        paths.append(str(path))
    proc = subprocess.run(
        [sys.executable, str(TOOLS / tool), *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout


@pytest.mark.parametrize("tool", COMPARATORS)
@pytest.mark.parametrize(
    "legacy, candidate",
    [
        ([1.0, 2.0], [NAN, 2.0]),  # candidate NaN where legacy is finite
        ([NAN, 2.0], [1.0, 2.0]),  # legacy NaN where candidate is finite
        ([INF, 2.0], [-INF, 2.0]),  # two different infinities
        ([INF, 2.0], [1.0, 2.0]),  # an infinity against a finite value
        ([NAN, 2.0], [INF, 2.0]),  # NaN against an infinity
        ([1.0, 2.0], [1.5, 2.0]),  # control: a plain finite difference
    ],
)
def test_comparator_fails_on_a_one_sided_non_finite_value(tmp_path, tool, legacy, candidate):
    code, out = _run(tmp_path, tool, legacy, candidate)
    assert code == 1, out
    assert "FAIL" in out


@pytest.mark.parametrize("tool", COMPARATORS)
@pytest.mark.parametrize(
    "values",
    [
        [1.0, 2.0],
        [NAN, 2.0],  # NaN on both sides agrees
        [INF, -INF],  # the same infinity on both sides agrees
    ],
)
def test_comparator_passes_matching_values(tmp_path, tool, values):
    code, out = _run(tmp_path, tool, values, values)
    assert code == 0, out
    assert out.rstrip().endswith("PASS")
