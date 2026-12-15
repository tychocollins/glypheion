"""Phase 3.1: Visual + Contextual Allograph Discovery for Linear A (SigLA Paleography Upgrade).

Combines:
1. Visual glyph topology embeddings extracted from real carved tablet drawing crops
   (`mwenge/lineara.xyz` GORILA facsimiles + `items_image_map.js` bounding boxes) via
   OpenCV contour normalization (HOG + spatial zoning + Hu moments) fused with
   pretrained ResNet-18 embeddings.
2. Scribe-hand & site paleographic control: samples diverse scribes/sites per sign and
   computes cross-scribe visual similarity so single-scribe handwriting quirks are not
   mistaken for true allograph merges.
3. SigLA (`sigla_db.json`) + `pyaegean` integration: excludes SigLA-flagged uncertain,
   erased, or fractional signs from clean contextual training and annotates every sign
   with SigLA role & Linear B lineage.
4. Permutation-gated allograph merge discovery (1,000 visual-contextual alignment
   permutations) + Kober morphological bridge finder + 3D UMAP projection for the
   interactive Glyph Galaxy.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.decomposition import TruncatedSVD

from glypheion.benchmarks.blind_kober_ventris import detect_kober_triplets
from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import load_sigla_index

NUMERAL_OR_FRAC_RE = re.compile(r"^[\d.,⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄/½¼¾⅓⅔⅕⅙⅛]+$")
VARIANT_SUFFIX_RE = re.compile(r"[₂₃₄234]$")


def _is_mystery_or_variant_sign(sign: str, sigla_profile: dict[str, Any]) -> bool:
    """Return True if a sign is undeciphered/numbered (`*...`), a variant (`PA₃`, `RA₂`), or SigLA-unknown."""
    s = sign.strip()
    if s.startswith("*"):
        return True
    if VARIANT_SUFFIX_RE.search(s):
        return True
    if sigla_profile.get("sigla_role") == "unknown":
        return True
    return bool(sigla_profile.get("linear_a_only"))


def compute_same_scribe_contrast_matrix(
    records: list[dict[str, Any]],
    vis_signs: list[str],
) -> dict[str, np.ndarray]:
    """Compute same-word, minimal-pair, and same-scribe contrast matrices for allograph vetoing.

    Two signs CANNOT be handwriting allographs of each other if the same scribe uses both
    contrastively within the same word (e.g., PA and TO in PA-I-TO), in minimal pairs
    (P + a + Q vs P + b + Q), or repeatedly across the same tablet/scribe inventory.
    """
    n_v = len(vis_signs)
    s2i = {s: i for i, s in enumerate(vis_signs)}

    same_word = np.zeros((n_v, n_v), dtype=np.int32)
    same_tablet = np.zeros((n_v, n_v), dtype=np.int32)
    same_scribe = np.zeros((n_v, n_v), dtype=np.int32)
    minimal_pairs = np.zeros((n_v, n_v), dtype=np.int32)

    scribe_tablets: dict[str, list[set[int]]] = defaultdict(list)
    frame_to_signs: dict[tuple[tuple[str, ...], tuple[str, ...]], set[int]] = defaultdict(set)

    for rec in records:
        scribe = str(rec.get("scribe_hand") or "").strip()
        tab_signs: set[int] = set()
        for tok in rec.get("transliterated_tokens") or []:
            t = tok.strip()
            if not t or t == "[DAMAGED]" or NUMERAL_OR_FRAC_RE.match(t):
                continue
            parts = [_normalize_sign_label(p) for p in t.split("-")]
            parts = [p for p in parts if _is_valid_sign(p)]
            if not parts:
                continue
            idxs = [s2i[p] for p in parts if p in s2i]
            tab_signs.update(idxs)
            # 1. Co-occurrence inside the exact same word (strongest contrast veto: PA-I-TO!)
            if len(idxs) >= 2:
                uniq = sorted(set(idxs))
                for a in range(len(uniq)):
                    for b in range(a + 1, len(uniq)):
                        same_word[uniq[a], uniq[b]] += 1
                        same_word[uniq[b], uniq[a]] += 1
            # 2. Exact minimal-pair frames (P + x + Q)
            if len(parts) >= 2:
                for pos, p in enumerate(parts):
                    if p in s2i:
                        frame = (tuple(parts[:pos]), tuple(parts[pos + 1 :]))
                        frame_to_signs[frame].add(s2i[p])

        if len(tab_signs) >= 2:
            uniq_t = sorted(tab_signs)
            for a in range(len(uniq_t)):
                for b in range(a + 1, len(uniq_t)):
                    same_tablet[uniq_t[a], uniq_t[b]] += 1
                    same_tablet[uniq_t[b], uniq_t[a]] += 1
        if scribe and tab_signs:
            scribe_tablets[scribe].append(tab_signs)

    # 3. Same-scribe contrastive co-attestations (sum of tablets where that scribe uses both)
    for tab_list in scribe_tablets.values():
        scribe_union: set[int] = set()
        for ts in tab_list:
            scribe_union.update(ts)
        uniq_s = sorted(scribe_union)
        for a in range(len(uniq_s)):
            for b in range(a + 1, len(uniq_s)):
                same_scribe[uniq_s[a], uniq_s[b]] += 1
                same_scribe[uniq_s[b], uniq_s[a]] += 1

    # 4. Minimal pair count across shared word frames
    for signs_in_frame in frame_to_signs.values():
        if 2 <= len(signs_in_frame) <= 5:
            uniq_f = sorted(signs_in_frame)
            for a in range(len(uniq_f)):
                for b in range(a + 1, len(uniq_f)):
                    minimal_pairs[uniq_f[a], uniq_f[b]] += 1
                    minimal_pairs[uniq_f[b], uniq_f[a]] += 1

    # Contrast penalty multiplier in (0, 1]:
    # Heavily penalizes pairs that appear in the same word, minimal pairs, or multiple same-scribe tablets.
    penalty = np.exp(
        -0.55 * np.minimum(same_word, 6)
        - 0.35 * np.minimum(minimal_pairs, 6)
        - 0.14 * np.minimum(same_tablet, 10)
        - 0.12 * np.minimum(same_scribe, 8)
    )
    np.fill_diagonal(penalty, 0.0)

    vetoed = (same_word >= 1) | (minimal_pairs >= 2) | (same_tablet >= 3) | (same_scribe >= 3)
    return {
        "same_word": same_word,
        "same_tablet": same_tablet,
        "same_scribe": same_scribe,
        "minimal_pairs": minimal_pairs,
        "penalty": penalty,
        "vetoed": vetoed,
    }


def _normalize_sign_label(raw: str) -> str:
    """Normalize a Linear A transliterated sign label cleanly (preserving distinct catalog IDs)."""
    s = raw.strip().strip("[]()?.,;:")
    s = s.replace("𐝫", "").strip()
    return s


def _is_valid_sign(sign: str) -> bool:
    if not sign or sign in {"[DAMAGED]", "𐄁", "·", "\n", "vac.", "vest.", "vac"}:
        return False
    if NUMERAL_OR_FRAC_RE.match(sign):
        return False
    return "+" not in sign and "/" not in sign


def _normalize_crop_opencv(crop_bgr: np.ndarray, size: int = 96) -> np.ndarray:
    """Contour-normalize a carved glyph crop: adaptive ink isolation, tight crop, centered pad."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 7
    )
    mask = cv2.bitwise_and(otsu, adapt)
    if mask.mean() < 3.0:
        mask = otsu

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    ys, xs = np.where(mask > 0)
    if len(xs) >= 10:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        roi = mask[y0:y1, x0:x1]
    else:
        roi = mask

    h, w = roi.shape[:2]
    inner = int(size * 0.80)
    scale = inner / max(1, max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - new_h) // 2
    x_off = (size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _opencv_shape_descriptor(norm_img: np.ndarray) -> np.ndarray:
    """Compute a deterministic 203-dim OpenCV contour & topological shape descriptor."""
    img_f = norm_img.astype(np.float32) / 255.0

    zone = cv2.resize(img_f, (8, 8), interpolation=cv2.INTER_AREA).flatten()

    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang_bins = np.clip(np.floor((ang % 180.0) / 22.5).astype(np.int32), 0, 7)
    hog_parts = []
    cell = norm_img.shape[0] // 4
    for r in range(4):
        for c in range(4):
            m_cell = mag[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            b_cell = ang_bins[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            hist = np.bincount(b_cell.ravel(), weights=m_cell.ravel(), minlength=8)
            hog_parts.append(hist)
    hog = np.concatenate(hog_parts).astype(np.float32)
    hog /= max(float(np.linalg.norm(hog)), 1e-6)

    moments = cv2.moments(norm_img)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-12))
    hu_log = np.clip(hu_log / 10.0, -1.5, 1.5).astype(np.float32)

    ink_ratio = float(img_f.mean())
    h_sym = 1.0 - float(np.abs(img_f - np.fliplr(img_f)).mean())
    v_sym = 1.0 - float(np.abs(img_f - np.flipud(img_f)).mean())
    contours, _ = cv2.findContours(norm_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n_holes = min(len(contours), 10) / 10.0
    topo = np.array([ink_ratio, h_sym, v_sym, n_holes], dtype=np.float32)

    feat = np.concatenate([zone * 1.2, hog * 1.5, hu_log * 0.4, topo * 0.5])
    norm = float(np.linalg.norm(feat))
    return feat / max(norm, 1e-8)


def _try_load_resnet_backbone() -> tuple[Any | None, str]:
    """Load pretrained ResNet-18 feature extractor if weights are cached locally."""
    try:
        import torch
        from torchvision import models

        cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        local_weights = Path("data/models/resnet18.pth")
        has_cached = local_weights.exists() or (
            cache_dir.exists() and any(cache_dir.glob("resnet18*.pth"))
        )
        if not has_cached:
            return None, "opencv_contour_hog_hu"

        model = models.resnet18(weights=None)
        if local_weights.exists():
            state = torch.load(local_weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        else:
            ckpt = next(cache_dir.glob("resnet18*.pth"))
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        model.fc = torch.nn.Identity()
        model.eval()
        return model, "resnet18+opencv_contour_hog_hu"
    except Exception:
        return None, "opencv_contour_hog_hu"


def _inscription_id_from_img_key(img_key: str) -> str:
    for suf in ("-Facsimile", "-Inscription", "-Corpus"):
        if img_key.endswith(suf):
            return img_key[: -len(suf)]
    return img_key


def extract_visual_embeddings(
    glyph_boxes_path: Path,
    images_root: Path,
    target_signs: set[str],
    tablet_meta: dict[str, tuple[str, str]],
    sigla_docs: dict[str, dict[str, Any]],
    max_crops_per_sign: int = 12,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, list[tuple[np.ndarray, str, str]]],
    dict[str, int],
    str,
]:
    """Crop real carved Linear A glyphs with scribe/site metadata and SigLA certainty filtering."""
    if not glyph_boxes_path.exists():
        return {}, {}, {}, "none"

    boxes_map: dict[str, list[dict[str, Any]]] = json.loads(
        glyph_boxes_path.read_text(encoding="utf-8")
    )
    resnet_model, backbone_name = _try_load_resnet_backbone()

    # Track per-sign (crop_img, scribe_key, site) while prioritizing scribe/site diversity
    sign_crops_raw: dict[str, list[tuple[np.ndarray, str, str]]] = defaultdict(list)
    sign_scribe_counts: dict[str, Counter[str]] = defaultdict(Counter)

    ordered_keys = sorted(
        boxes_map.keys(),
        key=lambda k: (0 if "Facsimile" in k else 1, k),
    )

    img_dir = images_root / "images"
    for img_key in ordered_keys:
        ins_id = _inscription_id_from_img_key(img_key)
        scribe_hand, site = tablet_meta.get(ins_id, ("", ""))
        sigla_doc = sigla_docs.get(ins_id)
        if not site and sigla_doc:
            site = sigla_doc.get("site", "")
        scribe_key = scribe_hand if scribe_hand else (f"site:{site}" if site else f"doc:{ins_id}")
        flagged_in_doc = set(sigla_doc.get("uncertain_labels", []) + sigla_doc.get("erased_labels", [])) if sigla_doc else set()

        boxes = boxes_map[img_key]
        relevant = []
        for b in boxes:
            sign = _normalize_sign_label(str(b.get("ideogram", "")))
            if sign not in target_signs:
                continue
            if len(sign_crops_raw[sign]) >= max_crops_per_sign:
                continue
            # Skip SigLA-flagged uncertain/erased readings when cleaner crops are preferred
            if sign.upper() in flagged_in_doc and len(sign_crops_raw[sign]) >= 2:
                continue
            # Cap crops per single scribe to 3 so prototypes genuinely span multiple hands
            if sign_scribe_counts[sign][scribe_key] >= 3:
                continue
            relevant.append(b)
        if not relevant:
            continue

        img_path = img_dir / f"{img_key}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{img_key}.png"
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        for b in relevant:
            sign = _normalize_sign_label(str(b.get("ideogram", "")))
            if len(sign_crops_raw[sign]) >= max_crops_per_sign:
                continue
            if sign_scribe_counts[sign][scribe_key] >= 3:
                continue
            c = b.get("coords") or {}
            x = max(0, int(c.get("x", 0)))
            y = max(0, int(c.get("y", 0)))
            w = int(c.get("width", 0))
            h = int(c.get("height", 0))
            if w < 8 or h < 8:
                continue
            x2 = min(w_img, x + w)
            y2 = min(h_img, y + h)
            if x2 - x < 8 or y2 - y < 8:
                continue
            crop = img[y:y2, x:x2]
            norm_crop = _normalize_crop_opencv(crop, size=96)
            sign_crops_raw[sign].append((norm_crop, scribe_key, site or "Unknown"))
            sign_scribe_counts[sign][scribe_key] += 1

    visual_embeddings: dict[str, np.ndarray] = {}
    per_crop_embeddings: dict[str, list[tuple[np.ndarray, str, str]]] = {}
    crop_counts: dict[str, int] = {}

    if resnet_model is not None:
        import torch

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    for sign, crop_items in sign_crops_raw.items():
        if not crop_items:
            continue
        crop_counts[sign] = len(crop_items)
        crops = [c for c, _, _ in crop_items]
        ocv_vecs = np.stack([_opencv_shape_descriptor(c) for c in crops], axis=0)

        if resnet_model is not None:
            import torch

            batch = []
            for c in crops:
                inv = 255 - c
                resized = cv2.resize(inv, (224, 224), interpolation=cv2.INTER_LINEAR)
                rgb = np.stack([resized, resized, resized], axis=0).astype(np.float32) / 255.0
                batch.append(rgb)
            x_t = (torch.from_numpy(np.stack(batch, axis=0)) - mean) / std
            with torch.no_grad():
                r_feats = resnet_model(x_t).numpy()
            r_norms = np.linalg.norm(r_feats, axis=1, keepdims=True)
            r_feats = r_feats / np.maximum(r_norms, 1e-8)
            fused_per_crop = np.hstack([ocv_vecs * 0.65, r_feats * 0.75])
            fused_per_crop /= np.maximum(np.linalg.norm(fused_per_crop, axis=1, keepdims=True), 1e-8)
        else:
            fused_per_crop = ocv_vecs

        per_crop_embeddings[sign] = [
            (fused_per_crop[idx].astype(np.float64), crop_items[idx][1], crop_items[idx][2])
            for idx in range(len(crop_items))
        ]
        proto = fused_per_crop.mean(axis=0).astype(np.float64)
        proto /= max(float(np.linalg.norm(proto)), 1e-8)
        visual_embeddings[sign] = proto

    return visual_embeddings, per_crop_embeddings, crop_counts, backbone_name


def extract_contextual_embeddings(
    records: list[dict[str, Any]],
    sigla_index: dict[str, Any],
    min_sign_freq: int = 5,
    emb_dim: int = 24,
    seed: int = 42,
) -> tuple[
    list[str],
    np.ndarray,
    dict[str, dict[str, float]],
    list[tuple[tuple[str, ...], int]],
    Counter[str],
    int,
]:
    """Build Skip-gram PPMI-SVD contextual + positional grammar embeddings with SigLA filtering."""
    sign_counts: Counter[str] = Counter()
    word_counts: Counter[tuple[str, ...]] = Counter()
    sequences: list[list[str]] = []
    sigla_docs = sigla_index["doc_by_corpus_id"]
    sigla_profiles = sigla_index["sign_profiles"]
    sigla_filtered_tokens = 0

    pos_init: Counter[str] = Counter()
    pos_medial: Counter[str] = Counter()
    pos_final: Counter[str] = Counter()
    pos_solo: Counter[str] = Counter()
    before_num: Counter[str] = Counter()

    for rec in records:
        ins_id = rec["inscription_id"]
        sig_doc = sigla_docs.get(ins_id)
        flagged_in_doc = (
            set(sig_doc.get("uncertain_labels", []) + sig_doc.get("erased_labels", []))
            if sig_doc
            else set()
        )
        lines = rec.get("lines") or [rec.get("transliterated_tokens") or []]
        for line in lines:
            line_seq: list[str] = ["<BOS>"]
            for idx, tok in enumerate(line):
                t = tok.strip()
                if not t or t == "[DAMAGED]":
                    line_seq.append("<MASK>")
                    continue
                if NUMERAL_OR_FRAC_RE.match(t):
                    line_seq.append("<NUM>")
                    continue
                parts = [_normalize_sign_label(p) for p in t.split("-")]
                parts = [p for p in parts if _is_valid_sign(p)]
                if not parts:
                    continue

                # Mask any sign flagged as uncertain/erased by SigLA on this tablet
                clean_parts: list[str] = []
                for p in parts:
                    if p.upper() in flagged_in_doc:
                        clean_parts.append("<MASK>")
                        sigla_filtered_tokens += 1
                    else:
                        clean_parts.append(p)

                next_is_num = (
                    idx + 1 < len(line) and bool(NUMERAL_OR_FRAC_RE.match(line[idx + 1].strip()))
                )
                if len(clean_parts) == 1:
                    s = clean_parts[0]
                    if s != "<MASK>":
                        sign_counts[s] += 1
                        pos_solo[s] += 1
                        if next_is_num:
                            before_num[s] += 1
                else:
                    if "<MASK>" not in clean_parts:
                        word_counts[tuple(clean_parts)] += 1
                    for j, s in enumerate(clean_parts):
                        if s == "<MASK>":
                            continue
                        sign_counts[s] += 1
                        if j == 0:
                            pos_init[s] += 1
                        elif j == len(clean_parts) - 1:
                            pos_final[s] += 1
                            if next_is_num:
                                before_num[s] += 1
                        else:
                            pos_medial[s] += 1

                line_seq.append("<WB>")
                line_seq.extend(clean_parts)
                line_seq.append("</WB>")
            line_seq.append("<EOS>")
            if len(line_seq) > 3:
                sequences.append(line_seq)

    # Filter out SigLA-identified fraction signs from lexical sign vocabulary
    vocab = sorted(
        s
        for s, c in sign_counts.items()
        if c >= min_sign_freq and sigla_profiles.get(s.upper(), {}).get("sigla_role") != "fraction"
    )
    v2i = {s: i for i, s in enumerate(vocab)}

    ctx_counts: Counter[tuple[int, str]] = Counter()
    pair_counts: Counter[tuple[int, tuple[int, str]]] = Counter()
    for seq in sequences:
        for i, tok in enumerate(seq):
            if tok not in v2i:
                continue
            ti = v2i[tok]
            for offset in (-2, -1, 1, 2):
                j = i + offset
                if 0 <= j < len(seq):
                    ctx = (offset, seq[j])
                    ctx_counts[ctx] += 1
                    pair_counts[(ti, ctx)] += 1

    ctx_vocab = [c for c, cnt in ctx_counts.items() if cnt >= 2]
    c2i = {c: i for i, c in enumerate(ctx_vocab)}

    M = np.zeros((len(vocab), len(ctx_vocab)), dtype=np.float64)
    for (ti, ctx), cnt in pair_counts.items():
        if ctx in c2i:
            M[ti, c2i[ctx]] = float(cnt)

    total = max(float(M.sum()), 1.0)
    row_sum = M.sum(axis=1, keepdims=True)
    col_sum = M.sum(axis=0, keepdims=True)
    expected = np.maximum((row_sum @ col_sum) / total, 1e-9)
    ppmi = np.maximum(np.log2(np.maximum(M, 1e-9) / expected), 0.0)

    k = min(emb_dim, max(2, min(ppmi.shape) - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    ctx_svd = svd.fit_transform(ppmi)
    ctx_svd /= np.maximum(np.linalg.norm(ctx_svd, axis=1, keepdims=True), 1e-8)

    grammar_profiles: dict[str, dict[str, float]] = {}
    pos_mat = np.zeros((len(vocab), 5), dtype=np.float64)
    for i, s in enumerate(vocab):
        tot = float(max(1, sign_counts[s]))
        vec = np.array(
            [
                pos_init[s] / tot,
                pos_medial[s] / tot,
                pos_final[s] / tot,
                pos_solo[s] / tot,
                before_num[s] / tot,
            ],
            dtype=np.float64,
        )
        pos_mat[i] = vec
        grammar_profiles[s] = {
            "initial_rate": round(float(vec[0]), 4),
            "medial_rate": round(float(vec[1]), 4),
            "final_rate": round(float(vec[2]), 4),
            "standalone_rate": round(float(vec[3]), 4),
            "before_numeral_rate": round(float(vec[4]), 4),
            "frequency": int(sign_counts[s]),
        }

    pos_norm = pos_mat / np.maximum(np.linalg.norm(pos_mat, axis=1, keepdims=True), 1e-8)
    ctx_emb = np.hstack([ctx_svd * 0.72, pos_norm * 0.69])
    ctx_emb /= np.maximum(np.linalg.norm(ctx_emb, axis=1, keepdims=True), 1e-8)

    words_list = [(w, c) for w, c in word_counts.items() if all(s in v2i for s in w)]
    return vocab, ctx_emb, grammar_profiles, words_list, sign_counts, sigla_filtered_tokens


def run_allograph_discovery(
    corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    glyph_boxes_path: Path = Path("data/processed/linear_a_glyph_boxes.json"),
    images_root: Path = Path("data/raw/mwenge_lineara_xyz"),
    metrics_dir: Path = Path("metrics"),
    n_permutations: int = 1000,
    min_sign_freq: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Scribe-Controlled Visual + Contextual Allograph Discovery gated by permutation testing."""
    records = load_corpus_jsonl(corpus_path)
    sigla_index = load_sigla_index()
    sigla_profiles = sigla_index["sign_profiles"]
    sigla_docs = sigla_index["doc_by_corpus_id"]

    tablet_meta = {
        rec["inscription_id"]: (str(rec.get("scribe_hand") or ""), str(rec.get("site") or ""))
        for rec in records
    }

    vocab, ctx_emb, grammar_profiles, words_list, sign_counts, sigla_filtered = (
        extract_contextual_embeddings(records, sigla_index, min_sign_freq=min_sign_freq, seed=seed)
    )
    v2i = {s: i for i, s in enumerate(vocab)}

    visual_map, per_crop_map, crop_counts, backbone_name = extract_visual_embeddings(
        glyph_boxes_path=glyph_boxes_path,
        images_root=images_root,
        target_signs=set(vocab),
        tablet_meta=tablet_meta,
        sigla_docs=sigla_docs,
        max_crops_per_sign=12,
    )

    vis_signs = sorted(s for s in vocab if s in visual_map and crop_counts.get(s, 0) >= 2)
    vis_idx_in_vocab = [v2i[s] for s in vis_signs]

    # Global centering vector across all visual prototypes (removes shared ink/paper baseline)
    V_mat = np.stack([visual_map[s] for s in vis_signs], axis=0)
    v_global_mean = V_mat.mean(axis=0, keepdims=True)
    V_centered = V_mat - v_global_mean
    V_centered /= np.maximum(np.linalg.norm(V_centered, axis=1, keepdims=True), 1e-8)

    C_mat = ctx_emb[vis_idx_in_vocab]
    C_centered = C_mat - C_mat.mean(axis=0, keepdims=True)
    C_centered /= np.maximum(np.linalg.norm(C_centered, axis=1, keepdims=True), 1e-8)

    sim_vis_raw = V_centered @ V_centered.T
    sim_ctx = C_centered @ C_centered.T
    np.fill_diagonal(sim_vis_raw, -1.0)
    np.fill_diagonal(sim_ctx, -1.0)

    # --- Scribe-Hand Controlled Visual Similarity Matrix ---
    # Center every individual crop embedding by the same global mean and compute cross-scribe
    # mean cosine similarity (only across crop pairs from DIFFERENT scribes/sites!).
    centered_crops: dict[str, list[tuple[np.ndarray, str, str]]] = {}
    sign_distinct_scribes: dict[str, set[str]] = {}
    sign_distinct_sites: dict[str, set[str]] = {}
    for s in vis_signs:
        c_list = []
        scribes: set[str] = set()
        sites: set[str] = set()
        for vec, scr, st in per_crop_map[s]:
            cv = vec - v_global_mean[0]
            cv /= max(float(np.linalg.norm(cv)), 1e-8)
            c_list.append((cv, scr, st))
            scribes.add(scr)
            sites.add(st)
        centered_crops[s] = c_list
        sign_distinct_scribes[s] = scribes
        sign_distinct_sites[s] = sites

    n_v = len(vis_signs)
    sim_vis_controlled = sim_vis_raw.copy()
    cross_scribe_pair_count = np.zeros((n_v, n_v), dtype=np.int32)
    same_scribe_only_flag = np.zeros((n_v, n_v), dtype=bool)

    for i in range(n_v):
        crops_i = centered_crops[vis_signs[i]]
        vecs_i = np.stack([c[0] for c in crops_i], axis=0)
        scrs_i = [c[1] for c in crops_i]
        for j in range(i + 1, n_v):
            crops_j = centered_crops[vis_signs[j]]
            vecs_j = np.stack([c[0] for c in crops_j], axis=0)
            scrs_j = [c[1] for c in crops_j]

            pair_cos = vecs_i @ vecs_j.T
            diff_mask = np.array(
                [[si != sj for sj in scrs_j] for si in scrs_i], dtype=bool
            )
            n_cross = int(diff_mask.sum())
            cross_scribe_pair_count[i, j] = cross_scribe_pair_count[j, i] = n_cross
            if n_cross > 0:
                cross_mean = float(pair_cos[diff_mask].mean())
                # Blend prototype similarity with cross-scribe crop similarity (guards against
                # single-scribe idiosyncrasies while keeping strong prototype signal!)
                ctrl = 0.50 * float(sim_vis_raw[i, j]) + 0.50 * cross_mean
                sim_vis_controlled[i, j] = sim_vis_controlled[j, i] = ctrl
            else:
                # Only attested within the exact same scribe hand -> apply paleographic confound penalty
                same_scribe_only_flag[i, j] = same_scribe_only_flag[j, i] = True
                sim_vis_controlled[i, j] = sim_vis_controlled[j, i] = float(sim_vis_raw[i, j]) * 0.70

    # --- Same-Scribe Minimal-Pair & Co-Attestation Veto ---
    contrast = compute_same_scribe_contrast_matrix(records, vis_signs)
    contrast_penalty = contrast["penalty"]

    # Raw joint score (visual x contextual) AND contrast-vetoed allograph score
    joint_mat_raw = np.sqrt(np.maximum(sim_vis_controlled, 0.0) * np.maximum(sim_ctx, 0.0))
    joint_mat = joint_mat_raw * contrast_penalty

    # --- 1,000-Shuffle Permutation Gate on Scribe-Controlled Visual-Contextual Alignment ---
    rng = np.random.default_rng(seed + 77)
    triu_i, triu_j = np.triu_indices(n_v, k=1)
    obs_vis_vec = sim_vis_controlled[triu_i, triu_j]
    obs_ctx_vec = sim_ctx[triu_i, triu_j]
    obs_pen_vec = contrast_penalty[triu_i, triu_j]
    obs_joint_raw_vec = joint_mat_raw[triu_i, triu_j]
    obs_joint_vec = joint_mat[triu_i, triu_j]

    obs_mantel_r = float(np.corrcoef(obs_vis_vec, obs_ctx_vec)[0, 1]) if len(obs_vis_vec) > 2 else 0.0

    null_max_joint = np.zeros(n_permutations, dtype=np.float64)
    null_top10_mean = np.zeros(n_permutations, dtype=np.float64)
    null_mantel = np.zeros(n_permutations, dtype=np.float64)
    null_exceed_counts = np.zeros(len(obs_joint_vec), dtype=np.int64)

    for b in range(n_permutations):
        perm = rng.permutation(n_v)
        perm_vis = sim_vis_controlled[np.ix_(perm, perm)]
        pv = perm_vis[triu_i, triu_j]
        pj_raw = np.sqrt(np.maximum(pv, 0.0) * np.maximum(obs_ctx_vec, 0.0))
        pj = pj_raw * obs_pen_vec
        null_max_joint[b] = float(pj.max()) if len(pj) else 0.0
        if len(pj) >= 10:
            null_top10_mean[b] = float(np.partition(pj, -10)[-10:].mean())
        if len(pv) > 2:
            null_mantel[b] = float(np.corrcoef(pv, obs_ctx_vec)[0, 1])
        null_exceed_counts += (pj >= obs_joint_vec - 1e-12).astype(np.int64)

    all_scored_pairs: list[dict[str, Any]] = []
    for k_idx in range(len(obs_joint_vec)):
        i, j = int(triu_i[k_idx]), int(triu_j[k_idx])
        sa, sb = vis_signs[i], vis_signs[j]
        sv_ctrl = float(obs_vis_vec[k_idx])
        sv_raw = float(sim_vis_raw[i, j])
        sc = float(obs_ctx_vec[k_idx])
        sj_raw = float(obs_joint_raw_vec[k_idx])
        sj = float(obs_joint_vec[k_idx])
        if sv_ctrl <= 0.10 or sc <= 0.10:
            continue
        p_pair = float((1 + int(null_exceed_counts[k_idx])) / (n_permutations + 1))
        p_fwer = float((1 + int(np.sum(null_max_joint >= sj - 1e-12))) / (n_permutations + 1))
        prof_a = sigla_profiles.get(sa.upper(), {})
        prof_b = sigla_profiles.get(sb.upper(), {})
        is_mystery_pair = _is_mystery_or_variant_sign(sa, prof_a) or _is_mystery_or_variant_sign(
            sb, prof_b
        )
        all_scored_pairs.append(
            {
                "sign_a": sa,
                "sign_b": sb,
                "is_mystery_pair": is_mystery_pair,
                "visual_similarity": round(sv_ctrl, 4),
                "raw_visual_similarity": round(sv_raw, 4),
                "contextual_similarity": round(sc, 4),
                "raw_joint_score": round(sj_raw, 4),
                "contrast_penalty": round(float(obs_pen_vec[k_idx]), 4),
                "joint_score": round(sj, 4),
                "vetoed_by_contrast": bool(contrast["vetoed"][i, j]),
                "same_word_cooccurrences": int(contrast["same_word"][i, j]),
                "minimal_pair_contrasts": int(contrast["minimal_pairs"][i, j]),
                "same_tablet_cooccurrences": int(contrast["same_tablet"][i, j]),
                "same_scribe_cooccurrences": int(contrast["same_scribe"][i, j]),
                "p_value": round(p_pair, 6),
                "p_fwer": round(p_fwer, 6),
                "cross_scribe_pairs": int(cross_scribe_pair_count[i, j]),
                "same_scribe_only": bool(same_scribe_only_flag[i, j]),
                "scribes_a": len(sign_distinct_scribes[sa]),
                "scribes_b": len(sign_distinct_scribes[sb]),
                "sites_a": len(sign_distinct_sites[sa]),
                "sites_b": len(sign_distinct_sites[sb]),
                "sigla_role_a": prof_a.get("sigla_role", "unknown"),
                "sigla_role_b": prof_b.get("sigla_role", "unknown"),
                "freq_a": int(sign_counts[sa]),
                "freq_b": int(sign_counts[sb]),
                "crops_a": int(crop_counts[sa]),
                "crops_b": int(crop_counts[sb]),
            }
        )

    # Split into two scientifically distinct tables:
    # A) True Mystery Sign Identifications: >= 1 mystery/variant sign AND NOT vetoed by same-scribe contrast!
    mystery_sign_identifications = [
        c for c in all_scored_pairs if c["is_mystery_pair"] and not c["vetoed_by_contrast"]
    ]
    mystery_sign_identifications.sort(key=lambda x: (-x["joint_score"], x["p_value"]))

    # B) Structural/Visual Confusability Pairs: well-attested distinct core signs (or contrast-vetoed pairs)
    structural_confusability_pairs = [
        c for c in all_scored_pairs if (not c["is_mystery_pair"]) or c["vetoed_by_contrast"]
    ]
    structural_confusability_pairs.sort(key=lambda x: (-x["raw_joint_score"], x["p_value"]))

    # Dedicated forensic report for HT 13's mystery sign `*118`
    ht13_118_report: dict[str, Any] = {"sign": "*118", "present_in_analysis": "*118" in vis_signs}
    if "*118" in vis_signs:
        idx_118 = vis_signs.index("*118")
        matches_118 = []
        for j in range(n_v):
            if j == idx_118:
                continue
            other = vis_signs[j]
            sv = float(sim_vis_controlled[idx_118, j])
            sc = float(sim_ctx[idx_118, j])
            pen = float(contrast_penalty[idx_118, j])
            raw_j = float(joint_mat_raw[idx_118, j])
            ctrl_j = float(joint_mat[idx_118, j])
            # Look up exact pair p-value from permutation array
            a_i, b_i = min(idx_118, j), max(idx_118, j)
            matches_118.append(
                {
                    "candidate_sign": other,
                    "sigla_role": sigla_profiles.get(other.upper(), {}).get("sigla_role", "unknown"),
                    "visual_similarity": round(sv, 4),
                    "raw_visual_similarity": round(float(sim_vis_raw[idx_118, j]), 4),
                    "contextual_similarity": round(sc, 4),
                    "raw_joint_score": round(raw_j, 4),
                    "contrast_penalty": round(pen, 4),
                    "joint_score": round(ctrl_j, 4),
                    "vetoed_by_contrast": bool(contrast["vetoed"][a_i, b_i]),
                    "same_word_cooccurrences": int(contrast["same_word"][a_i, b_i]),
                    "same_tablet_cooccurrences": int(contrast["same_tablet"][a_i, b_i]),
                    "cross_scribe_pairs": int(cross_scribe_pair_count[a_i, b_i]),
                }
            )
        matches_118_unvetoed = sorted(
            [m for m in matches_118 if not m["vetoed_by_contrast"]],
            key=lambda x: -x["joint_score"],
        )
        matches_118_visual = sorted(matches_118, key=lambda x: -x["visual_similarity"])
        matches_118_context = sorted(matches_118, key=lambda x: -x["contextual_similarity"])
        ht13_118_report.update(
            {
                "frequency": int(sign_counts["*118"]),
                "crops_extracted": int(crop_counts["*118"]),
                "distinct_scribes": len(sign_distinct_scribes["*118"]),
                "distinct_sites": sorted(sign_distinct_sites["*118"]),
                "sigla_role": sigla_profiles.get("*118", {}).get("sigla_role", "unknown"),
                "grammar_profile": grammar_profiles.get("*118", {}),
                "top_unvetoed_joint_matches": matches_118_unvetoed[:8],
                "top_visual_matches": matches_118_visual[:5],
                "top_contextual_matches": matches_118_context[:5],
            }
        )

    candidates = list(mystery_sign_identifications)
    sig_candidates = [c for c in mystery_sign_identifications if c["p_value"] < 0.05 and c["joint_score"] >= 0.20]
    strict_sig_candidates = [c for c in mystery_sign_identifications if c["p_value"] < 0.01 and c["joint_score"] >= 0.25]

    # --- Linear A Kober Morphological Paradigm Discovery ---
    la_kober = detect_kober_triplets(words_list)
    kober_bridges = [
        {
            "sign_a": item["pair"][0],
            "sign_b": item["pair"][1],
            "shared_stems": item["shared_stems"],
            "pmi": item["pmi"],
            "score": item["score"],
            "example_stems": ["-".join(st) for st in item["example_stems"]],
        }
        for item in la_kober["direct_alternations"][:25]
    ]

    # --- Fused Visual + Grammatical 3D UMAP Coordinates for Glyph Galaxy ---
    vis_dim = V_centered.shape[1] if len(vis_signs) > 0 else 1
    vis_lookup = {s: V_centered[idx] for idx, s in enumerate(vis_signs)}
    fused_rows = []
    for i, s in enumerate(vocab):
        c_vec = ctx_emb[i]
        v_vec = vis_lookup.get(s, np.zeros(vis_dim, dtype=np.float64))
        fused = np.concatenate([c_vec * 0.75, v_vec * 0.65])
        fused /= max(float(np.linalg.norm(fused)), 1e-8)
        fused_rows.append(fused)
    fused_mat = np.stack(fused_rows, axis=0)

    try:
        import umap

        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=min(12, max(4, len(vocab) // 6)),
            min_dist=0.15,
            metric="cosine",
            random_state=seed,
        )
        coords_3d = reducer.fit_transform(fused_mat)
        projection_method = "UMAP-3D (cosine)"
    except Exception:
        svd3 = TruncatedSVD(n_components=3, random_state=seed)
        coords_3d = svd3.fit_transform(fused_mat)
        projection_method = "SVD-3D (fallback)"

    coords_3d = coords_3d - coords_3d.mean(axis=0, keepdims=True)
    max_rad = float(np.max(np.abs(coords_3d))) or 1.0
    coords_3d = (coords_3d / max_rad) * 10.0

    galaxy_nodes = []
    for i, s in enumerate(vocab):
        gp = grammar_profiles[s]
        sp = sigla_profiles.get(s.upper(), {})
        sig_role = sp.get("sigla_role", "unknown")
        if sig_role == "logogram" or (gp["standalone_rate"] >= 0.45 and gp["before_numeral_rate"] >= 0.20):
            role = "logogram_or_commodity"
        elif gp["initial_rate"] >= 0.45:
            role = "onset_or_vowel_candidate"
        elif gp["final_rate"] >= 0.40:
            role = "suffix_or_ending"
        else:
            role = "core_syllabogram"
        galaxy_nodes.append(
            {
                "sign": s,
                "x": round(float(coords_3d[i, 0]), 4),
                "y": round(float(coords_3d[i, 1]), 4),
                "z": round(float(coords_3d[i, 2]), 4),
                "frequency": gp["frequency"],
                "crops": int(crop_counts.get(s, 0)),
                "distinct_scribes": len(sign_distinct_scribes.get(s, set())),
                "sigla_role": sig_role,
                "sigla_certainty_rate": sp.get("sigla_certainty_rate", 1.0),
                "role": role,
                "grammar": gp,
            }
        )

    obs_top10 = float(np.partition(obs_joint_vec, -10)[-10:].mean()) if len(obs_joint_vec) >= 10 else 0.0
    p_top10 = float((1 + int(np.sum(null_top10_mean >= obs_top10 - 1e-12))) / (n_permutations + 1))
    p_mantel = float((1 + int(np.sum(null_mantel >= obs_mantel_r - 1e-12))) / (n_permutations + 1))

    result = {
        "summary": {
            "signs_analyzed": len(vocab),
            "signs_with_visual_crops": len(vis_signs),
            "total_glyph_crops_extracted": int(sum(crop_counts.values())),
            "visual_backbone": backbone_name,
            "scribe_hand_controlled": True,
            "same_scribe_minimal_pair_veto": True,
            "vetoed_contrast_pairs": int(contrast["vetoed"][triu_i, triu_j].sum()),
            "mystery_sign_candidates_unvetoed": len(mystery_sign_identifications),
            "structural_confusability_pairs_count": len(structural_confusability_pairs),
            "sigla_stats": sigla_index["stats"],
            "sigla_uncertain_tokens_masked": sigla_filtered,
            "projection_method": projection_method,
            "n_permutations": n_permutations,
            "significant_candidates": len(strict_sig_candidates),
            "significant_candidates_p05": len(sig_candidates),
            "mantel_vis_ctx_r": round(obs_mantel_r, 4),
            "mantel_p_value": round(p_mantel, 6),
            "top10_allograph_p_value": round(p_top10, 6),
            "linear_a_stem_suffix_mi_bits": round(float(la_kober["stem_suffix_mi_types"]), 4),
            "linear_a_kober_bridges": len(kober_bridges),
        },
        "mystery_sign_identifications": mystery_sign_identifications[:40],
        "structural_confusability_pairs": structural_confusability_pairs[:30],
        "ht13_mystery_sign_118_report": ht13_118_report,
        "top_allograph_candidates": candidates[:40],
        "significant_allographs": sig_candidates[:25],
        "kober_inflectional_bridges": kober_bridges,
        "galaxy_nodes": galaxy_nodes,
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "linear_a_allographs.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
