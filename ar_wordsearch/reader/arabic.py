"""B1 Arabic support: body/dot separation and two-step classification."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from ..config import PreprocessConfig, ReaderConfig
from ..grid.rules import suppress_rules
from ..preprocess import ink_mask
from ..types import Board, Candidate, Grid, Read
from .glyph import normalize_mask
from .match import confidence_from_scores
from .templates import Bank, make_bank

ARABIC_ALPHABET: tuple[str, ...] = tuple("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")

# Isolated/final/initial/medial presentation forms for the 28 letters.
PRESENTATION_FORMS: dict[str, dict[str, str]] = {
    "ا": {"isolated": "\ufe8d", "final": "\ufe8e"},
    "ب": {"isolated": "\ufe8f", "final": "\ufe90", "initial": "\ufe91", "medial": "\ufe92"},
    "ت": {"isolated": "\ufe95", "final": "\ufe96", "initial": "\ufe97", "medial": "\ufe98"},
    "ث": {"isolated": "\ufe99", "final": "\ufe9a", "initial": "\ufe9b", "medial": "\ufe9c"},
    "ج": {"isolated": "\ufe9d", "final": "\ufe9e", "initial": "\ufe9f", "medial": "\ufea0"},
    "ح": {"isolated": "\ufea1", "final": "\ufea2", "initial": "\ufea3", "medial": "\ufea4"},
    "خ": {"isolated": "\ufea5", "final": "\ufea6", "initial": "\ufea7", "medial": "\ufea8"},
    "د": {"isolated": "\ufea9", "final": "\ufeaa"},
    "ذ": {"isolated": "\ufeab", "final": "\ufeac"},
    "ر": {"isolated": "\ufead", "final": "\ufeae"},
    "ز": {"isolated": "\ufeaf", "final": "\ufeb0"},
    "س": {"isolated": "\ufeb1", "final": "\ufeb2", "initial": "\ufeb3", "medial": "\ufeb4"},
    "ش": {"isolated": "\ufeb5", "final": "\ufeb6", "initial": "\ufeb7", "medial": "\ufeb8"},
    "ص": {"isolated": "\ufeb9", "final": "\ufeba", "initial": "\ufebb", "medial": "\ufebc"},
    "ض": {"isolated": "\ufebd", "final": "\ufebe", "initial": "\ufebf", "medial": "\ufec0"},
    "ط": {"isolated": "\ufec1", "final": "\ufec2", "initial": "\ufec3", "medial": "\ufec4"},
    "ظ": {"isolated": "\ufec5", "final": "\ufec6", "initial": "\ufec7", "medial": "\ufec8"},
    "ع": {"isolated": "\ufec9", "final": "\ufeca", "initial": "\ufecb", "medial": "\ufecc"},
    "غ": {"isolated": "\ufecd", "final": "\ufece", "initial": "\ufecf", "medial": "\ufed0"},
    "ف": {"isolated": "\ufed1", "final": "\ufed2", "initial": "\ufed3", "medial": "\ufed4"},
    "ق": {"isolated": "\ufed5", "final": "\ufed6", "initial": "\ufed7", "medial": "\ufed8"},
    "ك": {"isolated": "\ufed9", "final": "\ufeda", "initial": "\ufedb", "medial": "\ufedc"},
    "ل": {"isolated": "\ufedd", "final": "\ufede", "initial": "\ufedf", "medial": "\ufee0"},
    "م": {"isolated": "\ufee1", "final": "\ufee2", "initial": "\ufee3", "medial": "\ufee4"},
    "ن": {"isolated": "\ufee5", "final": "\ufee6", "initial": "\ufee7", "medial": "\ufee8"},
    "ه": {"isolated": "\ufee9", "final": "\ufeea", "initial": "\ufeeb", "medial": "\ufeec"},
    "و": {"isolated": "\ufeed", "final": "\ufeee"},
    "ي": {"isolated": "\ufef1", "final": "\ufef2", "initial": "\ufef3", "medial": "\ufef4"},
}
RIGHT_JOINING = frozenset("ادذرزو")


@dataclass(frozen=True)
class ArabicParts:
    body: np.ndarray
    dots: tuple[tuple[int, int, int, int], ...]
    above: int
    below: int
    uncertain: bool
    body_area: int


@dataclass(frozen=True)
class ArabicAtlas:
    alphabet: tuple[str, ...]
    body_bank: Bank
    full_bank: Bank
    full_variants: Mapping[str, tuple[np.ndarray, ...]]
    signatures: Mapping[str, tuple[tuple[int, int], ...]]
    manifest: Mapping[str, object]
    label_glyphs: Mapping[tuple[str, str], tuple[np.ndarray, float, float, float]] = field(default_factory=dict)


def load_label_glyphs(path: Path) -> dict[tuple[str, str], tuple[np.ndarray, float, float, float]]:
    result: dict[tuple[str, str], tuple[np.ndarray, float, float, float]] = {}
    if not path.is_file():
        return result
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        for key in data.files:
            if key == "meta" or key == "manifest":
                continue
            if not key.startswith("glyph__"):
                continue
            rest = key[len("glyph__") :]
            letter, _, form = rest.rpartition("_")
            if key not in meta:
                continue
            info = meta[key]
            result[(letter, form)] = (
                np.asarray(data[key], dtype=np.float32),
                float(info["x"]),
                float(info["y"]),
                float(info["advance"]),
            )
    return result


def load_atlas(path: str | Path) -> ArabicAtlas:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        alphabet = tuple(manifest.get("alphabet", ARABIC_ALPHABET))
        body_variants: dict[str, list[np.ndarray]] = {ch: [] for ch in alphabet}
        full_variants: dict[str, list[np.ndarray]] = {ch: [] for ch in alphabet}
        for key in data.files:
            if key == "manifest" or key == "signatures":
                continue
            if key.startswith("body__"):
                rest = key[len("body__") :]
                letter, _, index = rest.rpartition("_")
                if letter in body_variants:
                    body_variants[letter].append(np.asarray(data[key], dtype=np.float32))
            elif key.startswith("full__"):
                rest = key[len("full__") :]
                letter, _, index = rest.rpartition("_")
                if letter in full_variants:
                    full_variants[letter].append(np.asarray(data[key], dtype=np.float32))
        signatures_raw = json.loads(str(data["signatures"]))
    signatures = {
        ch: tuple((int(a), int(b)) for a, b in signatures_raw.get(ch, []))
        for ch in alphabet
    }
    body_bank = make_bank(body_variants, manifest, letters=alphabet)
    full_bank = make_bank(full_variants, manifest, letters=alphabet)
    label_glyphs = load_label_glyphs(path.with_name("label_atlas.npz"))
    return ArabicAtlas(
        alphabet=alphabet,
        body_bank=body_bank,
        full_bank=full_bank,
        full_variants={ch: tuple(v) for ch, v in full_variants.items()},
        signatures=signatures,
        manifest=manifest,
        label_glyphs=label_glyphs,
    )


def _components(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    return cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )


def split_parts(cell_mask: np.ndarray, pitch: int) -> Optional[ArabicParts]:
    """Separate the main letter body from detached dots/marks."""
    mask = (cell_mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return None
    inset = max(1, int(round(0.035 * pitch)))
    if h <= 2 * inset + 2 or w <= 2 * inset + 2:
        return None
    inner = mask[inset : h - inset, inset : w - inset]
    count, labels, stats, centroids = _components(inner)
    if count <= 1:
        return None
    ih, iw = inner.shape[:2]
    comps = []
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        # A frame/rule residue is a thin strip spanning almost the whole cell.
        # Ordinary glyph strokes may legitimately touch the inset boundary
        # (e.g. normalized 32 px templates), so do not discard every component
        # that reaches an inner border.
        border_strip = (
            (cw >= 0.95 * iw and ch <= 0.12 * ih)
            or (ch >= 0.95 * ih and cw <= 0.12 * iw)
        )
        if border_strip:
            continue
        comps.append((int(area), label, x, y, cw, ch, float(centroids[label][0]), float(centroids[label][1])))
    if not comps:
        return None
    comps.sort(reverse=True)
    min_body_area = max(2.0, 0.001 * pitch * pitch)
    body_comps = [c for c in comps if c[0] >= min_body_area]
    if not body_comps:
        return None
    body_area, body_label, bx, by, bw, bh, bcx, bcy = body_comps[0]
    body = (labels == body_label).astype(np.uint8) * 255
    dots: list[tuple[int, int, int, int]] = []
    above = below = 0
    uncertain = False
    # Dot filtering is relative to the extracted body so a small glyph
    # padded into a larger cell keeps its dots at the same physical scale.
    min_dot_area = max(2.0, 0.004 * body_area)
    for area, label, x, y, cw, ch, cx, cy in comps:
        if label == body_label or area < min_dot_area:
            continue
        inside_body = (
            bx - 0.12 * bw <= cx <= bx + 1.12 * bw
            and by - 0.12 * bh <= cy <= by + 1.12 * bh
        )
        core_distance = float(np.hypot(cx - bcx, cy - bcy))
        if (
            inside_body
            and core_distance < 0.18 * max(1.0, min(bw, bh))
            and area < 0.35 * body_area
        ):
            body = cv2.bitwise_or(body, (labels == label).astype(np.uint8) * 255)
            continue
        aspect = cw / max(1.0, float(ch))
        # Dots are a small fraction of the body; allow thinner/smaller dots at
        # low resolution while still rejecting stray specks below min_area.
        if not (min_dot_area <= area <= 0.32 * body_area):
            continue
        if not (0.25 <= aspect <= 3.5):
            continue
        if not (bx - 0.20 * pitch <= cx <= bx + bw + 0.20 * pitch):
            continue
        dots.append((x, y, cw, ch))
        if cy < bcy - 0.06 * bh:
            above += 1
        elif cy > bcy + 0.06 * bh:
            below += 1
        else:
            uncertain = True
    if not np.any(body):
        return None
    return ArabicParts(
        body=body,
        dots=tuple(dots),
        above=above,
        below=below,
        uncertain=uncertain,
        body_area=body_area,
    )


def _signature_penalty(above: int, below: int, signatures: tuple[tuple[int, int], ...]) -> float:
    if not signatures:
        return 0.25
    if (above, below) in signatures:
        return 0.0
    best = min(abs(above - a) + abs(below - b) for a, b in signatures)
    return min(0.60, 0.30 + 0.10 * best)


def identify(
    cell_mask: np.ndarray,
    atlas: ArabicAtlas,
    config: ReaderConfig | None = None,
    *,
    pitch: int = 48,
) -> Read:
    config = config or ReaderConfig()
    parts = split_parts(cell_mask, pitch)
    if parts is None:
        return Read(letter="?", confidence=0.0, top=(), valid=False, reason="no Arabic body")
    normalized = normalize_mask(
        parts.body, canvas_size=config.template_size, glyph_size=config.glyph_size
    )
    if normalized is None:
        return Read(letter="?", confidence=0.0, top=(), valid=False, reason="body normalization failed")
    full_normalized = normalize_mask(
        cell_mask, canvas_size=config.template_size, glyph_size=config.glyph_size
    )
    body_scores = atlas.body_bank.score(normalized)
    full_scores = (
        atlas.full_bank.score(full_normalized)
        if full_normalized is not None
        else np.zeros_like(body_scores)
    )
    adjusted: list[tuple[str, float]] = []
    body_weight = float(np.clip(config.arabic_body_weight, 0.0, 1.0))
    full_weight = 1.0 - body_weight
    for letter, body_score, full_score in zip(
        atlas.body_bank.letters, body_scores, full_scores
    ):
        base = body_weight * float(body_score) + full_weight * float(full_score)
        penalty = config.arabic_dot_penalty * _signature_penalty(
            parts.above, parts.below, atlas.signatures.get(letter, ())
        )
        if parts.uncertain:
            penalty *= 0.5
        adjusted.append((letter, base - penalty))
    adjusted.sort(key=lambda item: (-item[1], item[0]))
    top = tuple(
        Candidate(letter, float(np.clip(score, 0, 1)))
        for letter, score in adjusted[:3]
    )
    if not top:
        return Read(letter="?", confidence=0.0, top=(), valid=False, reason="no candidates")
    s1 = top[0].score
    s2 = top[1].score if len(top) > 1 else 0.0
    confidence = confidence_from_scores(s1, s2)
    valid = s1 >= config.unknown_score and not parts.uncertain
    reason = ""
    if not valid:
        reason = "uncertain dots" if parts.uncertain else "score below unknown threshold"
    return Read(
        letter=top[0].symbol if valid else "?",
        confidence=confidence,
        top=top,
        valid=valid,
        reason=reason,
        features={"above": float(parts.above), "below": float(parts.below)},
    )


def observe_arabic_board(
    rectified: np.ndarray,
    grid: Grid,
    atlas: ArabicAtlas,
    config: ReaderConfig | None = None,
) -> tuple[Read, ...]:
    config = config or ReaderConfig()
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    # Arabic dots and thin strokes benefit from a larger sampling grid.  Otsu
    # is more stable than local adaptive thresholding on shadowed hard cases;
    # fall back to adaptive only when Otsu produces an empty board.
    scale = 2
    p = grid.pitch * scale
    gray = cv2.resize(
        gray, (gray.shape[1] * scale, gray.shape[0] * scale),
        interpolation=cv2.INTER_CUBIC,
    )
    pre = PreprocessConfig()
    mask = ink_mask(gray, pre, pitch=p, method="otsu")
    if float(np.mean(mask > 0)) < 0.005:
        mask = ink_mask(gray, pre, pitch=p, method="adaptive")
    mask = suppress_rules(mask, grid.rows, grid.cols, gray=gray)
    reads: list[Read] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            cell = mask[r * p : (r + 1) * p, c * p : (c + 1) * p]
            reads.append(identify(cell, atlas, config, pitch=p))
    return tuple(reads)


def build_arabic_board(
    rectified: np.ndarray,
    grid: Grid,
    atlas: ArabicAtlas,
    config: ReaderConfig | None = None,
    *,
    k: int = 0,
) -> Board:
    from ..grid.cells import build_cells

    reads = observe_arabic_board(rectified, grid, atlas, config)
    return Board(
        grid=grid,
        cells=build_cells(grid),
        reads=reads,
        letters=tuple(read.letter for read in reads),
        k=k,
    )


def _shape_forms(text: str) -> list[tuple[str, str]]:
    forms: list[tuple[str, str]] = []
    for i, ch in enumerate(text):
        if ch not in PRESENTATION_FORMS:
            continue
        prev_connects = (
            i > 0
            and text[i - 1] in PRESENTATION_FORMS
            and text[i - 1] not in RIGHT_JOINING
        )
        next_connects = i < len(text) - 1 and ch not in RIGHT_JOINING
        form = (
            "medial" if prev_connects and next_connects
            else "final" if prev_connects
            else "initial" if next_connects
            else "isolated"
        )
        if form not in PRESENTATION_FORMS[ch]:
            form = "final" if prev_connects else "isolated"
        forms.append((ch, form))
    return forms


def _connected_mask(text: str, atlas: ArabicAtlas) -> np.ndarray:
    forms = _shape_forms(text)
    placements: list[tuple[np.ndarray, float, float]] = []
    pen = 0.0
    for ch, form in reversed(forms):
        glyph = atlas.label_glyphs.get((ch, form))
        if glyph is None:
            glyph = atlas.label_glyphs.get((ch, "isolated"))
        if glyph is None:
            continue
        mask, x_off, y_off, advance = glyph
        placements.append((mask, pen + x_off, y_off))
        pen += advance
    if not placements:
        return np.zeros((1, 1), dtype=np.uint8)
    min_x = min(int(np.floor(x)) for _, x, _ in placements)
    max_x = max(int(np.ceil(x + m.shape[1])) for m, x, _ in placements)
    min_y = min(int(np.floor(y)) for _, _, y in placements)
    max_y = max(int(np.ceil(y + m.shape[0])) for m, _, y in placements)
    width = max(1, max_x - min_x)
    height = max(1, max_y - min_y)
    canvas = np.zeros((height, width), dtype=np.float32)
    for mask, x, y in placements:
        x0 = int(round(x - min_x))
        y0 = int(round(y - min_y))
        x1 = min(width, x0 + mask.shape[1])
        y1 = min(height, y0 + mask.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        region = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = np.maximum(
            region, mask[: y1 - y0, : x1 - x0]
        )
    mask = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(mask > 20)
    if xs.size == 0:
        return mask
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return mask


def word_mask(text: str, atlas: ArabicAtlas, height: int = 18) -> np.ndarray:
    """Compose a right-to-left Arabic label, connected where the font allows."""
    connected = _connected_mask(text, atlas) if atlas.label_glyphs else None
    if connected is not None and connected.size and connected.shape[0] > 1:
        scale = height / max(1.0, float(connected.shape[0]))
        nw = max(1, int(round(connected.shape[1] * scale)))
        resized = cv2.resize(connected, (nw, height), interpolation=cv2.INTER_AREA)
        return (resized > 35).astype(np.uint8) * 255
    glyphs: list[np.ndarray] = []
    for ch in text:
        variants = atlas.full_variants.get(ch, ())
        if not variants:
            continue
        glyph = variants[0]
        h, w = glyph.shape[:2]
        scale = height / max(1.0, float(h))
        nw = max(1, int(round(w * scale)))
        resized = cv2.resize(glyph, (nw, height), interpolation=cv2.INTER_AREA)
        glyphs.append((resized > 0.35).astype(np.uint8) * 255)
    if not glyphs:
        return np.zeros((height, 1), dtype=np.uint8)
    width = sum(g.shape[1] for g in glyphs) + max(0, len(glyphs) - 1)
    out = np.zeros((height, width), dtype=np.uint8)
    x = width
    for glyph in glyphs:
        x -= glyph.shape[1]
        out[:, x : x + glyph.shape[1]] = np.maximum(
            out[:, x : x + glyph.shape[1]], glyph
        )
        x -= 1
    return out
