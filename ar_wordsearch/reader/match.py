"""Single-cell recognition: isolate, normalize, match and rank."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import ReaderConfig
from ..extras.chamfer import ChamferTemplate, rerank as chamfer_rerank
from ..types import Read
from .glyph import Glyph, InvalidGlyph, extract_glyph
from .shape import describe
from .templates import Bank


def confidence_from_scores(s1: float, s2: float) -> float:
    a = float(np.clip(s1, 0.0, 1.0))
    b = float(np.clip((s1 - s2) / 0.20, 0.0, 1.0))
    return float(np.clip(0.65 * a + 0.35 * b, 0.0, 1.0))


def read_cell(
    cell_mask: np.ndarray,
    bank: Bank,
    config: ReaderConfig | None = None,
    *,
    chamfer_templates: dict[str, tuple[ChamferTemplate, ...]] | None = None,
) -> Read:
    config = config or ReaderConfig()
    glyph = extract_glyph(cell_mask, config)
    if isinstance(glyph, InvalidGlyph):
        return Read(
            letter="?",
            confidence=0.0,
            top=(),
            valid=False,
            reason=glyph.reason,
            features={
                "_glyph_present": 0.0,
                "_glyph_height": 0.0,
                "_glyph_ink_ratio": 0.0,
            },
        )
    assert isinstance(glyph, Glyph)
    features = describe(glyph.mask > 0)
    inner_h = max(1, int(glyph.mask.shape[0]))
    glyph_height = (float(glyph.bbox[3]) - float(glyph.bbox[1])) / float(inner_h)
    read_features = dict(features)
    read_features.update(
        {
            "_glyph_present": 1.0,
            "_glyph_height": float(glyph_height),
            "_glyph_ink_ratio": float(glyph.ink_ratio),
        }
    )
    scores, top = bank.recognize(glyph.normalized, features, config)
    if config.blur_fallback and top and confidence_from_scores(
        top[0].score,
        top[1].score if len(top) > 1 else 0.0,
    ) < config.low_confidence:
        # A defocused/blurred cell has thicker strokes than the sharp bank
        # templates; matching a slightly blurred copy often recovers it.
        blurred = cv2.GaussianBlur(
            glyph.normalized.astype(np.float32),
            (0, 0),
            float(config.blur_fallback_sigma),
        )
        blurred_scores, blurred_top = bank.recognize(
            blurred, features, config
        )
        if blurred_top and blurred_top[0].score > top[0].score:
            top = blurred_top
            scores = blurred_scores
    if chamfer_templates and top:
        top = chamfer_rerank(
            glyph.normalized,
            top,
            chamfer_templates,
            base_scores={candidate.symbol: candidate.score for candidate in top},
        )
    if not top:
        return Read(
            letter="?",
            confidence=0.0,
            top=(),
            valid=False,
            reason="no template candidates",
            scores=scores,
            features=read_features,
        )
    s1 = top[0].score
    s2 = top[1].score if len(top) > 1 else 0.0
    confidence = confidence_from_scores(s1, s2)
    valid = s1 >= config.unknown_score
    reason = ""
    if not valid:
        reason = "score below unknown threshold"
    elif confidence < config.low_confidence or (s1 - s2) < config.low_gap:
        reason = "low confidence"
    return Read(
        letter=top[0].symbol if valid else "?",
        confidence=confidence,
        top=top,
        valid=valid,
        reason=reason,
        scores=scores,
        features=read_features,
    )
