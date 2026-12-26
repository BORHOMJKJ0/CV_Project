"""Multi-font, multi-thickness template bank for uppercase letters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np

from ..config import ReaderConfig
from ..types import Candidate
from .glyph import normalize_mask
from .shape import describe, penalty

FONT_MAP: dict[str, int] = {
    "SIMPLEX": cv2.FONT_HERSHEY_SIMPLEX,
    "DUPLEX": cv2.FONT_HERSHEY_DUPLEX,
    "COMPLEX": cv2.FONT_HERSHEY_COMPLEX,
    "TRIPLEX": cv2.FONT_HERSHEY_TRIPLEX,
    "COMPLEX_SMALL": cv2.FONT_HERSHEY_COMPLEX_SMALL,
    "PLAIN": cv2.FONT_HERSHEY_PLAIN,
}

LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True)
class Bank:
    letters: tuple[str, ...]
    variants: Mapping[str, tuple[np.ndarray, ...]]
    vectors: Mapping[str, np.ndarray]
    norms: Mapping[str, np.ndarray]
    features: Mapping[str, tuple[Mapping[str, float], ...]]
    manifest: Mapping[str, object]
    matrix: Optional[np.ndarray] = None
    matrix_norms: Optional[np.ndarray] = None
    matrix_letters: Optional[np.ndarray] = None
    # Grouped views for fast batched scoring/ranking.  Each letter occupies
    # one row; unused padded slots have ``grouped_valid == False``.
    grouped_vectors: Optional[np.ndarray] = None
    grouped_norms: Optional[np.ndarray] = None
    grouped_valid: Optional[np.ndarray] = None
    grouped_feature_arrays: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def score(self, glyph: np.ndarray) -> np.ndarray:
        flat = np.asarray(glyph, dtype=np.float32).reshape(-1)
        centered = flat - float(flat.mean())
        norm = float(np.linalg.norm(centered))
        scores = np.full(len(self.letters), -1.0, dtype=np.float64)
        if norm <= 1e-8:
            return scores
        unit = centered / norm
        if (
            self.grouped_vectors is not None
            and self.grouped_norms is not None
            and self.grouped_valid is not None
        ):
            # One small BLAS matvec for the whole bank; avoid ufunc.at and
            # per-letter Python loops (the original path was ~12x slower).
            n_letters, n_variants, dim = self.grouped_vectors.shape
            values = (self.grouped_vectors.reshape(-1, dim) @ unit).reshape(
                n_letters, n_variants
            )
            values = values / self.grouped_norms
            values = np.where(self.grouped_valid, values, -2.0)
            best = values.max(axis=1)
            valid_letters = self.grouped_valid.any(axis=1)
            clipped = np.clip(best, -1.0, 1.0).astype(np.float64)
            scores = np.where(valid_letters, clipped, -1.0)
            return scores
        if (
            self.matrix is not None
            and self.matrix_norms is not None
            and self.matrix_letters is not None
        ):
            valid = self.matrix_norms > 1e-8
            if np.any(valid):
                values = (self.matrix[valid] @ unit) / self.matrix_norms[valid]
                np.maximum.at(scores, self.matrix_letters[valid], np.clip(values, -1.0, 1.0))
            return scores
        for i, letter in enumerate(self.letters):
            vectors = self.vectors.get(letter)
            if vectors is None or len(vectors) == 0:
                continue
            norms = self.norms.get(letter)
            if norms is None:
                continue
            valid = norms > 1e-8
            if not np.any(valid):
                continue
            values = (vectors[valid] @ unit) / norms[valid]
            scores[i] = float(np.max(np.clip(values, -1.0, 1.0)))
        return scores

    def recognize(
        self,
        glyph: np.ndarray,
        observed_features: Mapping[str, float],
        config: ReaderConfig,
    ) -> tuple[np.ndarray, tuple[Candidate, ...]]:
        """Score and rank one normalized glyph in a single batched pass."""
        if (
            self.grouped_vectors is None
            or self.grouped_norms is None
            or self.grouped_valid is None
            or self.grouped_feature_arrays is None
        ):
            scores = self.score(glyph)
            ranked, _ = self.rank(glyph, scores, observed_features, config)
            return scores, ranked
        flat = np.asarray(glyph, dtype=np.float32).reshape(-1)
        centered = flat - float(flat.mean())
        norm = float(np.linalg.norm(centered))
        if norm <= 1e-8:
            scores = self.score(glyph)
            ranked, _ = self.rank(glyph, scores, observed_features, config)
            return scores, ranked
        unit = centered / norm
        n_letters, n_variants, dim = self.grouped_vectors.shape
        values = (self.grouped_vectors.reshape(-1, dim) @ unit).reshape(
            n_letters, n_variants
        )
        values = values / self.grouped_norms
        valid = self.grouped_valid
        values = np.where(valid, values, -2.0)
        best = values.max(axis=1)
        valid_letters = valid.any(axis=1)
        scores = np.where(
            valid_letters,
            np.clip(best, -1.0, 1.0).astype(np.float64),
            -1.0,
        )
        order = np.argsort(-scores)
        raw_best = float(scores[order[0]]) if order.size else -1.0
        adjusted = scores.copy()
        near_mask = (raw_best - scores) <= config.shape_penalty_gap
        near_idx = np.flatnonzero(near_mask)
        if near_idx.size:
            bases = values[near_idx].astype(np.float64)
            bases = np.where(valid[near_idx], bases, -np.inf)
            holes_arr, aspect_arr, tail_arr, foot_arr = (
                self.grouped_feature_arrays
            )
            holes = np.abs(
                float(observed_features.get("holes", 0.0))
                - holes_arr[near_idx].astype(np.float64)
            )
            obs_aspect = max(
                1e-6, float(observed_features.get("aspect", 1.0))
            )
            tpl_aspect = np.maximum(
                1e-6, aspect_arr[near_idx].astype(np.float64)
            )
            aspect = np.abs(np.log(obs_aspect / tpl_aspect))
            tail = np.abs(
                float(observed_features.get("tail", 0.0))
                - tail_arr[near_idx].astype(np.float64)
            )
            foot = np.abs(
                float(observed_features.get("foot", 0.0))
                - foot_arr[near_idx].astype(np.float64)
            )
            penalties = (
                config.holes_penalty * np.minimum(1.0, holes)
                + config.aspect_penalty * np.minimum(1.0, aspect)
                + config.tail_penalty * tail
                + config.foot_penalty * foot
            )
            best_adjusted = np.maximum(
                -1.0, np.max(bases - penalties, axis=1)
            )
            update = best_adjusted >= 0.0
            adjusted[near_idx[update]] = best_adjusted[update]
        ranked = np.argsort(-adjusted)
        top: list[Candidate] = []
        seen: set[str] = set()
        for idx in ranked:
            letter = self.letters[int(idx)]
            if letter in seen:
                continue
            seen.add(letter)
            top.append(
                Candidate(letter, float(np.clip(adjusted[int(idx)], 0.0, 1.0)))
            )
            if len(top) == 3:
                break
        return scores, tuple(top)

    def rank(
        self,
        glyph: np.ndarray,
        scores: np.ndarray,
        observed_features: Mapping[str, float],
        config: ReaderConfig,
    ) -> tuple[tuple[Candidate, ...], int]:
        """Return top-3 distinct letters and the count of near-tie letters."""
        if scores.size != len(self.letters):
            raise ValueError("score vector does not match bank letters")
        flat = np.asarray(glyph, dtype=np.float32).reshape(-1)
        centered = flat - float(flat.mean())
        norm = float(np.linalg.norm(centered))
        if norm > 1e-8:
            unit = centered / norm
        else:
            unit = None
        order = np.argsort(-scores)
        raw_best = float(scores[order[0]]) if order.size else -1.0
        near = [
            int(i)
            for i in order
            if raw_best - float(scores[i]) <= config.shape_penalty_gap
        ]
        adjusted = scores.copy()
        if unit is not None:
            if (
                near
                and self.grouped_vectors is not None
                and self.grouped_norms is not None
                and self.grouped_valid is not None
                and self.grouped_feature_arrays is not None
            ):
                # Vectorized shape-penalty reranking for the close candidates.
                n_letters, n_variants, dim = self.grouped_vectors.shape
                near_idx = np.asarray(near, dtype=np.int64)
                dots = (
                    self.grouped_vectors[near_idx].reshape(-1, dim) @ unit
                ).reshape(len(near), n_variants).astype(np.float64)
                bases = dots / self.grouped_norms[near_idx].astype(np.float64)
                holes_arr, aspect_arr, tail_arr, foot_arr = (
                    self.grouped_feature_arrays
                )
                holes = np.abs(
                    float(observed_features.get("holes", 0.0))
                    - holes_arr[near_idx].astype(np.float64)
                )
                obs_aspect = max(
                    1e-6, float(observed_features.get("aspect", 1.0))
                )
                tpl_aspect = np.maximum(
                    1e-6, aspect_arr[near_idx].astype(np.float64)
                )
                aspect = np.abs(np.log(obs_aspect / tpl_aspect))
                tail = np.abs(
                    float(observed_features.get("tail", 0.0))
                    - tail_arr[near_idx].astype(np.float64)
                )
                foot = np.abs(
                    float(observed_features.get("foot", 0.0))
                    - foot_arr[near_idx].astype(np.float64)
                )
                penalties = (
                    config.holes_penalty * np.minimum(1.0, holes)
                    + config.aspect_penalty * np.minimum(1.0, aspect)
                    + config.tail_penalty * tail
                    + config.foot_penalty * foot
                )
                values = np.where(
                    self.grouped_valid[near_idx],
                    bases - penalties,
                    -np.inf,
                )
                best = np.maximum(-1.0, values.max(axis=1))
                update = best >= 0.0
                adjusted[near_idx[update]] = best[update]
            elif near:
                for i in near:
                    letter = self.letters[i]
                    vectors = self.vectors.get(letter, None)
                    norms = self.norms.get(letter, None)
                    feats = self.features.get(letter, ())
                    if vectors is None or norms is None or len(vectors) != len(feats):
                        continue
                    best = -1.0
                    for vector, norm_v, template_feat in zip(vectors, norms, feats):
                        if norm_v <= 1e-8:
                            continue
                        base = float(np.dot(vector, unit) / norm_v)
                        base -= penalty(observed_features, template_feat, config)
                        best = max(best, base)
                    if best >= 0:
                        adjusted[i] = best
        ranked = np.argsort(-adjusted)
        top: list[Candidate] = []
        seen: set[str] = set()
        for idx in ranked:
            letter = self.letters[int(idx)]
            if letter in seen:
                continue
            seen.add(letter)
            top.append(Candidate(letter, float(np.clip(adjusted[idx], 0.0, 1.0))))
            if len(top) == 3:
                break
        return tuple(top), len(near)


def _render_letter(
    letter: str,
    font_name: str,
    thickness: int,
    config: ReaderConfig,
) -> Optional[np.ndarray]:
    font = FONT_MAP.get(font_name)
    if font is None:
        raise ValueError(f"unknown font: {font_name}")
    canvas_size = config.template_canvas
    target = config.template_cap_height
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    (base_w, base_h), base_baseline = cv2.getTextSize(letter, font, 1.0, 1)
    if base_h <= 0:
        return None
    scale = target / float(base_h)
    (text_w, text_h), baseline = cv2.getTextSize(letter, font, scale, thickness)
    if text_w > canvas_size - 8 or text_h > canvas_size - 8:
        scale *= min(
            (canvas_size - 8) / max(1.0, text_w),
            (canvas_size - 8) / max(1.0, text_h),
        )
        (text_w, text_h), baseline = cv2.getTextSize(letter, font, scale, thickness)
    org = (
        int(round((canvas_size - text_w) / 2.0)),
        int(round((canvas_size + text_h) / 2.0 - baseline)),
    )
    cv2.putText(
        canvas,
        letter,
        org,
        font,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    _, binary = cv2.threshold(canvas, config.template_threshold, 255, cv2.THRESH_BINARY)
    return normalize_mask(
        binary, canvas_size=config.template_size, glyph_size=config.glyph_size
    )


def build_bank(config: ReaderConfig | None = None) -> Bank:
    config = config or ReaderConfig()
    variants: dict[str, list[np.ndarray]] = {letter: [] for letter in LETTERS}
    manifest_variants: list[dict] = []
    for font_name in config.font_names:
        for thickness in config.thicknesses:
            for letter in LETTERS:
                normalized = _render_letter(letter, font_name, thickness, config)
                if normalized is None:
                    continue
                variants[letter].append(normalized)
                manifest_variants.append(
                    {"letter": letter, "font": font_name, "thickness": int(thickness)}
                )
    missing = [letter for letter in LETTERS if not variants[letter]]
    if missing:
        raise RuntimeError(f"template generation failed for letters: {missing}")
    manifest = {
        "letters": list(LETTERS),
        "fonts": list(config.font_names),
        "thicknesses": list(config.thicknesses),
        "canvas": config.template_canvas,
        "cap_height": config.template_cap_height,
        "template_size": config.template_size,
        "glyph_size": config.glyph_size,
        "variant_count": len(manifest_variants),
        "opencv": cv2.__version__,
    }
    return make_bank(variants, manifest)


def make_bank(
    variants: Mapping[str, Sequence[np.ndarray]],
    manifest: Mapping[str, object],
    letters: Sequence[str] | None = None,
) -> Bank:
    """Build a Bank from already-normalized 32×32 glyph variants."""
    alphabet = tuple(letters or manifest.get("letters") or LETTERS)
    complete: dict[str, tuple[np.ndarray, ...]] = {}
    features: dict[str, tuple[Mapping[str, float], ...]] = {}
    vectors: dict[str, np.ndarray] = {}
    norms: dict[str, np.ndarray] = {}
    for letter in alphabet:
        values = tuple(np.asarray(v, dtype=np.float32) for v in variants.get(letter, ()))
        if not values:
            raise ValueError(f"no variants for letter {letter!r}")
        complete[letter] = values
        features[letter] = tuple(describe(v > 0.5) for v in values)
        flat = np.asarray([v.reshape(-1) for v in values], dtype=np.float32)
        centered = flat - flat.mean(axis=1, keepdims=True)
        vectors[letter] = centered
        norms[letter] = np.linalg.norm(centered, axis=1)
    digest = hashlib.sha256()
    for letter in alphabet:
        for variant in complete[letter]:
            digest.update(np.round(variant * 255).astype(np.uint8).tobytes())
    full_manifest = dict(manifest)
    full_manifest["letters"] = list(alphabet)
    full_manifest["variant_count"] = sum(len(v) for v in complete.values())
    full_manifest["sha256"] = digest.hexdigest()
    stacked_vectors = np.concatenate([vectors[letter] for letter in alphabet], axis=0)
    stacked_norms = np.concatenate([norms[letter] for letter in alphabet], axis=0)
    stacked_letters = np.concatenate(
        [np.full(len(vectors[letter]), i, dtype=np.int64) for i, letter in enumerate(alphabet)]
    )
    n_letters = len(alphabet)
    max_variants = max(len(vectors[letter]) for letter in alphabet)
    dim = stacked_vectors.shape[1]
    grouped_vectors = np.zeros((n_letters, max_variants, dim), dtype=np.float32)
    grouped_norms = np.ones((n_letters, max_variants), dtype=np.float32)
    grouped_valid = np.zeros((n_letters, max_variants), dtype=bool)
    feat_holes = np.zeros((n_letters, max_variants), dtype=np.float32)
    feat_aspect = np.ones((n_letters, max_variants), dtype=np.float32)
    feat_tail = np.zeros((n_letters, max_variants), dtype=np.float32)
    feat_foot = np.zeros((n_letters, max_variants), dtype=np.float32)
    for i, letter in enumerate(alphabet):
        letter_vectors = vectors[letter]
        letter_norms = norms[letter]
        letter_features = features[letter]
        count = len(letter_vectors)
        valid = letter_norms > 1e-8
        grouped_vectors[i, :count] = letter_vectors
        grouped_norms[i, :count] = np.where(valid, letter_norms, 1.0)
        grouped_valid[i, :count] = valid
        for j, item in enumerate(letter_features):
            feat_holes[i, j] = float(item.get("holes", 0.0))
            feat_aspect[i, j] = float(item.get("aspect", 1.0))
            feat_tail[i, j] = float(item.get("tail", 0.0))
            feat_foot[i, j] = float(item.get("foot", 0.0))
    return Bank(
        letters=alphabet,
        variants=complete,
        vectors=vectors,
        norms=norms,
        features=features,
        manifest=full_manifest,
        matrix=stacked_vectors,
        matrix_norms=stacked_norms,
        matrix_letters=stacked_letters,
        grouped_vectors=grouped_vectors,
        grouped_norms=grouped_norms,
        grouped_valid=grouped_valid,
        grouped_feature_arrays=(feat_holes, feat_aspect, feat_tail, feat_foot),
    )


def manifest_json(bank: Bank) -> str:
    return json.dumps(bank.manifest, indent=2, sort_keys=True)


def save_bank(path: str | Path, bank: Bank) -> None:
    """Persist normalized variants and their manifest as a portable .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for letter in bank.letters:
        for i, variant in enumerate(bank.variants[letter]):
            arrays[f"{letter}_{i}"] = np.asarray(variant, dtype=np.float32)
    arrays["manifest"] = np.array(json.dumps(bank.manifest, sort_keys=True))
    np.savez_compressed(path, **arrays)


def load_bank(path: str | Path) -> Bank:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        alphabet = tuple(manifest.get("letters", LETTERS))
        variants: dict[str, list[np.ndarray]] = {letter: [] for letter in alphabet}
        for key in data.files:
            if key == "manifest":
                continue
            letter, _, index = key.rpartition("_")
            if letter not in variants:
                continue
            variants[letter].append(np.asarray(data[key], dtype=np.float32))
    return make_bank(variants, manifest, letters=alphabet)


def load_or_build_bank(
    path: str | Path | None = None,
    config: ReaderConfig | None = None,
) -> Bank:
    if path is not None and Path(path).is_file():
        return load_bank(path)
    return build_bank(config)

