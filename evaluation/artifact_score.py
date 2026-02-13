from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

_EPSILON = 1e-12


@dataclass(frozen=True)
class ArtifactMetricColumns:
    """Column names used by the artifact aggregate score."""

    niqe: str = "niqe"
    brisque: str = "brisque"
    lpips_bg: str = "lpips_bg"
    gmsd_bg: str = "gmsd_bg"
    musiq: str = "musiq"

    def ordered(self) -> tuple[str, str, str, str, str]:
        """Return metric columns in the aggregate-score computation order."""
        # Keep column order deterministic for extraction and reporting.
        return (self.niqe, self.brisque, self.lpips_bg, self.gmsd_bg, self.musiq)


def _safe_float(value: object) -> float:
    """Convert a raw value to float; return NaN on parse failures."""
    # Normalize mixed CSV/JSON values so downstream math can stay vectorized.
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def compute_zscore(values: Sequence[object], eps: float = _EPSILON) -> np.ndarray:
    """Compute z-scores while ignoring NaNs."""
    # Standardize only valid entries and leave invalid entries as NaN.
    data = np.asarray([_safe_float(v) for v in values], dtype=np.float64)
    zscore = np.full(data.shape, np.nan, dtype=np.float64)

    valid = np.isfinite(data)
    if not np.any(valid):
        return zscore

    mean = data[valid].mean()
    std = data[valid].std(ddof=0)
    if std <= eps:
        zscore[valid] = 0.0
        return zscore

    zscore[valid] = (data[valid] - mean) / std
    return zscore


def _extract_metric_arrays(
    rows: Sequence[Mapping[str, object]],
    columns: ArtifactMetricColumns,
) -> dict[str, np.ndarray]:
    """Extract metric arrays from tabular rows."""
    # Pull each required metric into its own float array.
    metric_arrays: dict[str, np.ndarray] = {}
    for column_name in columns.ordered():
        metric_arrays[column_name] = np.asarray(
            [_safe_float(row.get(column_name, float("nan"))) for row in rows],
            dtype=np.float64,
        )
    return metric_arrays


def compute_artifact_components(
    rows: Sequence[Mapping[str, object]],
    columns: ArtifactMetricColumns = ArtifactMetricColumns(),
) -> dict[str, np.ndarray]:
    """Compute z-scored components used by the artifact aggregate score."""
    # Z-normalize each metric independently over valid rows.
    arrays = _extract_metric_arrays(rows=rows, columns=columns)
    return {
        column_name: compute_zscore(arrays[column_name])
        for column_name in columns.ordered()
    }


def compute_artifact_score(
    rows: Sequence[Mapping[str, object]],
    columns: ArtifactMetricColumns = ArtifactMetricColumns(),
) -> np.ndarray:
    """
    Compute the aggregate artifact score.

    Formula:
        score = z(niqe) + z(brisque) + z(lpips_bg) + z(gmsd_bg) - z(musiq)
    """
    # Apply the recommended weighted sum with MUSIQ reversed in sign.
    components = compute_artifact_components(rows=rows, columns=columns)
    score = (
        components[columns.niqe]
        + components[columns.brisque]
        + components[columns.lpips_bg]
        + components[columns.gmsd_bg]
        - components[columns.musiq]
    )

    invalid = np.zeros_like(score, dtype=bool)
    for column_name in columns.ordered():
        invalid |= ~np.isfinite(components[column_name])
    score[invalid] = np.nan
    return score


def add_artifact_score_to_rows(
    rows: Sequence[Mapping[str, object]],
    columns: ArtifactMetricColumns = ArtifactMetricColumns(),
    score_column: str = "artifact_score",
    include_components: bool = False,
) -> list[dict[str, object]]:
    """Return copied rows with the aggregate artifact score appended."""
    # Attach per-row aggregate scores (and optional z-components) for CSV export.
    components = compute_artifact_components(rows=rows, columns=columns)
    scores = compute_artifact_score(rows=rows, columns=columns)

    scored_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        updated_row = dict(row)
        score_value = scores[index]
        updated_row[score_column] = (
            float(score_value) if np.isfinite(score_value) else "nan"
        )

        if include_components:
            for column_name in columns.ordered():
                z_value = components[column_name][index]
                updated_row[f"z_{column_name}"] = (
                    float(z_value) if np.isfinite(z_value) else "nan"
                )

        scored_rows.append(updated_row)

    return scored_rows
