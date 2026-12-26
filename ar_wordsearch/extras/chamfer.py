"""Optional T3 extra: symmetric chamfer matching for close glyph ties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np

from ..types import Candidate


@dataclass(frozen=True)
class ChamferTemplate:
    edges: np.ndarray
    distance: np.ndarray
    points: np.ndarray


def precache(mask: np.ndarray) -> ChamferTemplate:
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    edges = cv2.Canny(binary, 50, 120)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(edges)
    points = np.stack([xs, ys], axis=1).astype(np.int32)
    return ChamferTemplate(edges=edges, distance=distance, points=points)


def _forward(observed: ChamferTemplate, template: ChamferTemplate, clip: float) -> float:
    if template.points.size == 0:
        return clip
    values = observed.distance[template.points[:, 1], template.points[:, 0]]
    return float(np.mean(np.minimum(values, clip)))


def distance(
    observed: np.ndarray,
    template: ChamferTemplate,
    *,
    clip: float = 4.0,
) -> float:
    obs = precache(observed) if not isinstance(observed, ChamferTemplate) else observed
    if obs.points.size == 0 or template.points.size == 0:
        return float(clip)
    forward = _forward(obs, template, clip)
    reverse = _forward(template, obs, clip)
    return float((forward + reverse) / 2.0)


def rerank(
    glyph: np.ndarray,
    candidates: Sequence[Candidate],
    templates: Mapping[str, Sequence[ChamferTemplate]],
    *,
    base_scores: Mapping[str, float] | None = None,
    weight: float = 0.15,
    clip: float = 4.0,
) -> tuple[Candidate, ...]:
    """Blend chamfer evidence into the three template-matching candidates."""
    if not candidates:
        return ()
    obs = precache(glyph)
    values: list[Candidate] = []
    for candidate in candidates:
        variants = templates.get(candidate.symbol, ())
        if not variants:
            values.append(candidate)
            continue
        best = min(distance(obs, template, clip=clip) for template in variants)
        base = (base_scores or {}).get(candidate.symbol, candidate.score)
        values.append(
            Candidate(candidate.symbol, float(0.85 * base + weight * np.exp(-best / 1.5)))
        )
    values.sort(key=lambda c: (-c.score, c.symbol))
    return tuple(values)


def bank_templates(bank) -> dict[str, tuple[ChamferTemplate, ...]]:
    """Precompute chamfer templates for every bank variant (once at startup)."""
    return {
        letter: tuple(precache(variant) for variant in bank.variants[letter])
        for letter in bank.letters
    }
