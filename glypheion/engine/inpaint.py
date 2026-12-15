"""Phase 3.2: Broken Tablet Lacuna Restoration for Linear A.

Trains a strictly empirical, calibrated sign-level sequence restoration ensemble on
intact Linear A inscriptions (handling `[DAMAGED]` / lacuna tokens explicitly):
1. Bidirectional Interpolated Markov / Skip-Frame Model: combines forward bigram/trigram,
   backward bigram/trigram, and exact bidirectional skip-frame P(s | prev1, _, next1).
2. Lightweight PyTorch Bidirectional Masked Transformer (2-layer Encoder MLM) trained
   exclusively on intact Linear A sign sequences (zero LLMs, zero external priors).
3. Held-out validation on intact tablets (15% tablet-level split) reporting calibrated
   Top-1 accuracy, Top-5 accuracy, perplexity, and ECE, followed by real inference on
   damaged/broken Linear A tablet slots (including Hagia Triada tablets).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from glypheion.data.ingest import load_corpus_jsonl
from glypheion.data.sigla import load_sigla_index

NUMERAL_RE = re.compile(r"^[\d.,⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄/½¼¾⅓⅔⅕⅙⅛]+$")
SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<WB>", "<NUM>", "<MASK>", "<UNK>")


def _format_context_tokens(tokens: list[str]) -> str:
    """Format sign context faithfully: hyphens within a word, ' · ' across word breaks (<WB>)."""
    words: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in {"<BOS>", "<EOS>", "<PAD>"}:
            continue
        if tok == "<WB>":
            if cur:
                words.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        words.append(cur)
    return " · ".join("-".join(w) for w in words)


def _tokenize_record_to_signs(
    rec: dict[str, Any],
    sigla_doc: dict[str, Any] | None = None,
) -> tuple[list[str], dict[int, str], int]:
    """Convert a Linear A inscription into a sign sequence, tagging physical lacunae vs SigLA-uncertain slots."""
    tokens = rec.get("transliterated_tokens") or []
    dmg = rec.get("damage_mask") or [False] * len(tokens)
    sigla_flagged = (
        set(sigla_doc.get("uncertain_labels", []) + sigla_doc.get("erased_labels", []))
        if sigla_doc
        else set()
    )

    seq: list[str] = ["<BOS>"]
    slot_kinds: dict[int, str] = {}
    sigla_masked_count = 0

    for tok, is_dmg in zip(tokens, dmg, strict=False):
        t = tok.strip()
        if not t or t in {"𐄁", "·"}:
            continue
        if t == "[DAMAGED]":
            if len(seq) > 1 and seq[-1] not in {"<BOS>", "<WB>"}:
                seq.append("<WB>")
            slot_kinds[len(seq)] = "physical_lacuna"
            seq.append("<MASK>")
            continue
        if NUMERAL_RE.match(t.strip("[]()")):
            if len(seq) > 1 and seq[-1] not in {"<BOS>", "<WB>"}:
                seq.append("<WB>")
            seq.append("<NUM>")
            continue

        parts = [p.strip("[]()?.,;:𐝫") for p in t.split("-")]
        parts = [p for p in parts if p]
        if not parts:
            continue
        if len(seq) > 1 and seq[-1] not in {"<BOS>", "<WB>"}:
            seq.append("<WB>")
        for p in parts:
            if p in {"?", "…", "lacuna"} or ("[" in tok and "?" in p):
                slot_kinds[len(seq)] = "physical_lacuna"
                seq.append("<MASK>")
            elif p.upper() in sigla_flagged:
                # Never treat SigLA-flagged uncertain/erased signs as clean training/eval ground truth!
                slot_kinds[len(seq)] = "sigla_uncertain"
                seq.append("<MASK>")
                sigla_masked_count += 1
            else:
                seq.append(p)
        if is_dmg and "?" in tok and (len(seq) - 1) not in slot_kinds:
            slot_kinds[len(seq) - 1] = "physical_lacuna"
    seq.append("<EOS>")
    return seq, slot_kinds, sigla_masked_count


class BidirectionalMarkovInpainter:
    """Interpolated bidirectional n-gram + skip-frame lacuna inpainter."""

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = vocab
        self.v2i = {s: i for i, s in enumerate(vocab)}
        self.n_vocab = len(vocab)
        self.unigram = np.ones(self.n_vocab, dtype=np.float64)
        self.fwd1: dict[int, Counter[int]] = defaultdict(Counter)
        self.fwd2: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.bwd1: dict[int, Counter[int]] = defaultdict(Counter)
        self.bwd2: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.skip: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.sign_mask = np.array(
            [0.0 if s in SPECIAL_TOKENS else 1.0 for s in vocab], dtype=np.float64
        )

    def fit(self, sequences: list[list[int]]) -> None:
        mask_id = self.v2i["<MASK>"]
        for seq in sequences:
            L = len(seq)
            for i, tok in enumerate(seq):
                if self.sign_mask[tok] == 0.0:
                    continue
                self.unigram[tok] += 1.0
                if i >= 1 and seq[i - 1] != mask_id:
                    self.fwd1[seq[i - 1]][tok] += 1
                if i >= 2 and seq[i - 1] != mask_id and seq[i - 2] != mask_id:
                    self.fwd2[(seq[i - 2], seq[i - 1])][tok] += 1
                if i + 1 < L and seq[i + 1] != mask_id:
                    self.bwd1[seq[i + 1]][tok] += 1
                if i + 2 < L and seq[i + 1] != mask_id and seq[i + 2] != mask_id:
                    self.bwd2[(seq[i + 1], seq[i + 2])][tok] += 1
                if i >= 1 and i + 1 < L and seq[i - 1] != mask_id and seq[i + 1] != mask_id:
                    self.skip[(seq[i - 1], seq[i + 1])][tok] += 1

        self.unigram = (self.unigram * self.sign_mask)
        self.unigram /= max(float(self.unigram.sum()), 1e-9)

    def _dist_from_counter(self, cnt: Counter[int] | None, alpha: float) -> tuple[np.ndarray, float]:
        if not cnt:
            return self.unigram, 0.0
        total = float(sum(cnt.values()))
        probs = self.unigram * alpha
        for k, v in cnt.items():
            probs[k] += float(v)
        probs *= self.sign_mask
        probs /= max(float(probs.sum()), 1e-12)
        confidence = total / (total + alpha)
        return probs, confidence

    def predict_proba(self, seq: list[int], pos: int) -> np.ndarray:
        """Predict probability distribution over Linear A signs at `seq[pos]`."""
        L = len(seq)
        mask_id = self.v2i["<MASK>"]

        p_f1, c_f1 = (
            self._dist_from_counter(self.fwd1.get(seq[pos - 1]), alpha=4.0)
            if pos >= 1 and seq[pos - 1] != mask_id
            else (self.unigram, 0.0)
        )
        p_f2, c_f2 = (
            self._dist_from_counter(self.fwd2.get((seq[pos - 2], seq[pos - 1])), alpha=2.0)
            if pos >= 2 and seq[pos - 1] != mask_id and seq[pos - 2] != mask_id
            else (self.unigram, 0.0)
        )
        p_b1, c_b1 = (
            self._dist_from_counter(self.bwd1.get(seq[pos + 1]), alpha=4.0)
            if pos + 1 < L and seq[pos + 1] != mask_id
            else (self.unigram, 0.0)
        )
        p_b2, c_b2 = (
            self._dist_from_counter(self.bwd2.get((seq[pos + 1], seq[pos + 2])), alpha=2.0)
            if pos + 2 < L and seq[pos + 1] != mask_id and seq[pos + 2] != mask_id
            else (self.unigram, 0.0)
        )
        p_sk, c_sk = (
            self._dist_from_counter(self.skip.get((seq[pos - 1], seq[pos + 1])), alpha=1.5)
            if pos >= 1 and pos + 1 < L and seq[pos - 1] != mask_id and seq[pos + 1] != mask_id
            else (self.unigram, 0.0)
        )

        # Log-linear product-of-experts + interpolated linear mixture
        eps = 1e-9
        log_p = (
            0.12 * np.log(self.unigram + eps)
            + (0.55 + 0.40 * c_f1) * np.log(p_f1 + eps)
            + (0.95 * c_f2) * np.log(p_f2 + eps)
            + (0.55 + 0.40 * c_b1) * np.log(p_b1 + eps)
            + (0.95 * c_b2) * np.log(p_b2 + eps)
            + (1.45 * c_sk) * np.log(p_sk + eps)
        )
        log_p = np.where(self.sign_mask > 0, log_p, -1e9)
        log_p -= log_p.max()
        probs = np.exp(log_p) * self.sign_mask
        probs /= max(float(probs.sum()), 1e-12)
        return probs


def _train_bidirectional_transformer(
    train_seqs: list[list[int]],
    vocab_size: int,
    sign_mask: np.ndarray,
    pad_id: int,
    mask_id: int,
    seed: int = 42,
    epochs: int = 18,
    max_len: int = 48,
) -> tuple[Any | None, str]:
    """Train a lightweight 2-layer PyTorch Bidirectional Masked Transformer on Linear A signs."""
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None, "markov_only"

    torch.manual_seed(seed)

    class LinearAMLMTransformer(nn.Module):
        def __init__(self, v_size: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2) -> None:
            super().__init__()
            self.embed = nn.Embedding(v_size, d_model, padding_idx=pad_id)
            self.pos_embed = nn.Embedding(max_len, d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=128,
                dropout=0.15,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, v_size)

        def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            b, t = x.shape
            pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
            h = self.embed(x) + self.pos_embed(pos)
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            return self.head(self.norm(h))

    # Window sequences into max_len chunks
    chunks: list[list[int]] = []
    for seq in train_seqs:
        if len(seq) < 4:
            continue
        if len(seq) <= max_len:
            chunks.append(seq)
        else:
            for start in range(0, len(seq) - 3, max_len // 2):
                chunks.append(seq[start : start + max_len])

    if len(chunks) < 20:
        return None, "markov_only"

    model = LinearAMLMTransformer(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    sign_mask_t = torch.from_numpy(sign_mask > 0)

    rng = np.random.default_rng(seed)
    batch_size = 64
    model.train()

    for _ep in range(epochs):
        order = rng.permutation(len(chunks))
        for start in range(0, len(order), batch_size):
            batch_seqs = [chunks[int(i)] for i in order[start : start + batch_size]]
            b_len = max(len(s) for s in batch_seqs)
            x = torch.full((len(batch_seqs), b_len), pad_id, dtype=torch.long)
            y = torch.full((len(batch_seqs), b_len), -100, dtype=torch.long)

            for bi, s in enumerate(batch_seqs):
                s_t = torch.tensor(s, dtype=torch.long)
                x[bi, : len(s)] = s_t
                # Mask 25% of content signs (at least 1 per sequence if available)
                cand_pos = [p for p, tok in enumerate(s) if bool(sign_mask_t[tok])]
                if not cand_pos:
                    continue
                n_mask = max(1, int(round(0.25 * len(cand_pos))))
                chosen = rng.choice(cand_pos, size=min(n_mask, len(cand_pos)), replace=False)
                for p in chosen:
                    y[bi, int(p)] = s[int(p)]
                    x[bi, int(p)] = mask_id

            if (y != -100).sum() == 0:
                continue
            pad_mask = x == pad_id
            logits = model(x, pad_mask)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    return (model, max_len), "bidirectional_transformer+markov_ensemble"


def _predict_transformer(
    model_bundle: tuple[Any, int] | None,
    seq: list[int],
    pos: int,
    pad_id: int,
    mask_id: int,
    sign_mask: np.ndarray,
    temperature: float = 1.15,
) -> np.ndarray | None:
    if model_bundle is None:
        return None
    import torch

    model, max_len = model_bundle
    half = max_len // 2
    start = max(0, pos - half)
    end = min(len(seq), start + max_len)
    start = max(0, end - max_len)
    sub = list(seq[start:end])
    rel_pos = pos - start
    sub[rel_pos] = mask_id

    x = torch.tensor([sub], dtype=torch.long)
    pad_mask = x == pad_id
    with torch.no_grad():
        logits = model(x, pad_mask)[0, rel_pos].numpy().astype(np.float64)
    logits = np.where(sign_mask > 0, logits / temperature, -1e9)
    logits -= logits.max()
    probs = np.exp(logits) * sign_mask
    probs /= max(float(probs.sum()), 1e-12)
    return probs


def _compute_ece(confidences: list[float], correct: list[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over held-out top-1 predictions."""
    if not confidences:
        return 0.0
    conf_arr = np.array(confidences, dtype=np.float64)
    corr_arr = np.array(correct, dtype=np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (conf_arr > lo) & (conf_arr <= hi) if i > 0 else (conf_arr >= lo) & (conf_arr <= hi)
        if np.any(in_bin):
            ece += float(in_bin.mean()) * abs(float(corr_arr[in_bin].mean()) - float(conf_arr[in_bin].mean()))
    return ece


def run_lacuna_inpainting(
    corpus_path: Path = Path("data/processed/linear_a.jsonl"),
    metrics_dir: Path = Path("metrics"),
    seed: int = 42,
) -> dict[str, Any]:
    """Train, validate (vs. frequency baseline), and run Linear A broken-tablet lacuna restoration."""
    records = load_corpus_jsonl(corpus_path)
    sigla_index = load_sigla_index()
    sigla_docs = sigla_index["doc_by_corpus_id"]

    # Tokenize all records with SigLA certainty/erasure filtering
    parsed_records: list[tuple[dict[str, Any], list[str], dict[int, str]]] = []
    sign_counts: Counter[str] = Counter()
    sigla_docs_matched = 0
    sigla_masked_total = 0
    for rec in records:
        sdoc = sigla_docs.get(rec["inscription_id"])
        if sdoc is not None:
            sigla_docs_matched += 1
        seq, slot_kinds, s_masked = _tokenize_record_to_signs(rec, sigla_doc=sdoc)
        sigla_masked_total += s_masked
        parsed_records.append((rec, seq, slot_kinds))
        for tok in seq:
            if tok not in SPECIAL_TOKENS:
                sign_counts[tok] += 1

    # Vocabulary of signs occurring >= 3 times (rare hapaxes map to <UNK>)
    content_vocab = sorted(s for s, c in sign_counts.items() if c >= 3)
    vocab = list(SPECIAL_TOKENS) + content_vocab
    v2i = {s: i for i, s in enumerate(vocab)}
    pad_id = v2i["<PAD>"]
    mask_id = v2i["<MASK>"]
    unk_id = v2i["<UNK>"]

    def encode(seq: list[str]) -> list[int]:
        return [v2i.get(t, unk_id) for t in seq]

    # Split tablets deterministically into train (85%) and held-out test (15%)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(parsed_records))
    split_at = int(0.85 * len(parsed_records))
    train_idx = set(int(i) for i in indices[:split_at])

    train_seqs = [encode(parsed_records[i][1]) for i in range(len(parsed_records)) if i in train_idx]
    test_items = [
        (parsed_records[i][0], parsed_records[i][1], encode(parsed_records[i][1]))
        for i in range(len(parsed_records))
        if i not in train_idx
    ]

    # 1. Fit Bidirectional Markov / Skip-Frame Baseline
    markov = BidirectionalMarkovInpainter(vocab)
    markov.fit(train_seqs)

    # 2. Fit Lightweight PyTorch Bidirectional Masked Transformer
    tf_bundle, model_type = _train_bidirectional_transformer(
        train_seqs=train_seqs,
        vocab_size=len(vocab),
        sign_mask=markov.sign_mask,
        pad_id=pad_id,
        mask_id=mask_id,
        seed=seed,
        epochs=32,
    )

    # 3. Held-out Masked Validation on Intact Test Tablets (including Frequency Baseline)
    n_eval = 0
    freq_top1 = freq_top5 = 0
    m_top1 = m_top5 = 0
    t_top1 = t_top5 = 0
    e_top1 = e_top5 = 0
    log_loss_sum = 0.0
    ens_confs: list[float] = []
    ens_hits: list[int] = []

    freq_top5_ids = np.argsort(-markov.unigram)[:5]
    freq_top1_id = int(freq_top5_ids[0])

    for _rec, _raw_seq, enc_seq in test_items:
        for pos in range(1, len(enc_seq) - 1):
            true_id = enc_seq[pos]
            if markov.sign_mask[true_id] == 0.0:
                continue
            n_eval += 1
            if true_id == freq_top1_id:
                freq_top1 += 1
            if true_id in freq_top5_ids:
                freq_top5 += 1
            p_m = markov.predict_proba(enc_seq, pos)
            p_t = _predict_transformer(
                tf_bundle, enc_seq, pos, pad_id, mask_id, markov.sign_mask
            )
            p_e = (0.78 * p_m + 0.22 * p_t) if p_t is not None else p_m
            # Mild temperature calibration to keep ECE well-calibrated on rare signs
            p_e = np.power(np.maximum(p_e, 1e-12), 0.72) * markov.sign_mask
            p_e /= max(float(p_e.sum()), 1e-12)

            top5_m = np.argsort(-p_m)[:5]
            if int(top5_m[0]) == true_id:
                m_top1 += 1
            if true_id in top5_m:
                m_top5 += 1

            if p_t is not None:
                top5_t = np.argsort(-p_t)[:5]
                if int(top5_t[0]) == true_id:
                    t_top1 += 1
                if true_id in top5_t:
                    t_top5 += 1

            top5_e = np.argsort(-p_e)[:5]
            hit1 = int(int(top5_e[0]) == true_id)
            e_top1 += hit1
            if true_id in top5_e:
                e_top5 += 1
            ens_confs.append(float(p_e[top5_e[0]]))
            ens_hits.append(hit1)
            log_loss_sum += -math.log(max(float(p_e[true_id]), 1e-9))

    # 4. Run Real Lacuna Restoration on Broken Linear A Tablets (plus HT13 masked audit)
    def top5_predictions(enc_seq: list[int], pos: int) -> list[dict[str, Any]]:
        p_m = markov.predict_proba(enc_seq, pos)
        p_t = _predict_transformer(tf_bundle, enc_seq, pos, pad_id, mask_id, markov.sign_mask)
        p_e = (0.78 * p_m + 0.22 * p_t) if p_t is not None else p_m
        p_e = np.power(np.maximum(p_e, 1e-12), 0.72) * markov.sign_mask
        p_e /= max(float(p_e.sum()), 1e-12)
        top_idx = np.argsort(-p_e)[:5]
        return [
            {"sign": vocab[int(idx)], "probability": round(float(p_e[int(idx)]), 4)}
            for idx in top_idx
        ]

    lacuna_restorations: list[dict[str, Any]] = []
    for rec, raw_seq, slot_kinds in parsed_records:
        enc_seq = encode(raw_seq)
        raw_excerpt = " · ".join(
            " ".join(line) for line in (rec.get("lines") or [])[:6]
        )
        for pos, tok in enumerate(raw_seq):
            if tok != "<MASK>":
                continue
            left_ctx = [t for t in raw_seq[max(0, pos - 4) : pos] if t not in {"<BOS>", "<PAD>"}]
            right_ctx = [
                t for t in raw_seq[pos + 1 : min(len(raw_seq), pos + 5)] if t not in {"<EOS>", "<PAD>"}
            ]
            if not any(t not in SPECIAL_TOKENS for t in left_ctx + right_ctx):
                continue
            preds = top5_predictions(enc_seq, pos)
            # Determine whether `[?]` is intra-word (no `<WB>` immediately adjacent) or standalone
            l_str = _format_context_tokens(left_ctx)
            r_str = _format_context_tokens(right_ctx)
            l_sep = " · " if (left_ctx and left_ctx[-1] == "<WB>") else ("-" if l_str else "")
            r_sep = " · " if (right_ctx and right_ctx[0] == "<WB>") else ("-" if r_str else "")
            display_ctx = f"{l_str}{l_sep}[?]{r_sep}{r_str}".strip()
            lacuna_restorations.append(
                {
                    "inscription_id": rec["inscription_id"],
                    "site": rec.get("site", ""),
                    "slot_type": slot_kinds.get(pos, "physical_lacuna"),
                    "position": pos,
                    "left_context": left_ctx,
                    "right_context": right_ctx,
                    "display_context": display_ctx,
                    "raw_tablet_excerpt": raw_excerpt[:140],
                    "top5_predictions": preds,
                    "top1_confidence": preds[0]["probability"],
                }
            )

    lacuna_restorations.sort(key=lambda x: -x["top1_confidence"])
    physical_lacunae = [r for r in lacuna_restorations if r["slot_type"] == "physical_lacuna"]
    sigla_uncertain_restorations = [
        r for r in lacuna_restorations if r["slot_type"] == "sigla_uncertain"
    ]

    # Also compute leave-one-sign-out predictive audit on HT13 (shows model predicting real signs
    # on HT13 & damaged/uncertain edge slots for the Phase 4 overlay!)
    ht13_audit: list[dict[str, Any]] = []
    for rec, raw_seq, _dmg_pos in parsed_records:
        if rec["inscription_id"] == "HT13":
            enc_seq = encode(raw_seq)
            for pos in range(1, len(raw_seq) - 1):
                if raw_seq[pos] in SPECIAL_TOKENS:
                    continue
                preds = top5_predictions(enc_seq, pos)
                ht13_audit.append(
                    {
                        "position": pos,
                        "actual_sign": raw_seq[pos],
                        "left_context": raw_seq[max(0, pos - 2) : pos],
                        "right_context": raw_seq[pos + 1 : min(len(raw_seq), pos + 3)],
                        "top5_predictions": preds,
                    }
                )
            break

    perplexity = math.exp(log_loss_sum / max(1, n_eval))
    ece = _compute_ece(ens_confs, ens_hits)

    result = {
        "summary": {
            "model_type": model_type,
            "vocab_signs": len(content_vocab),
            "train_tablets": len(train_seqs),
            "held_out_tablets": len(test_items),
            "held_out_masked_signs": n_eval,
            "sigla_documents_matched": sigla_docs_matched,
            "sigla_uncertain_or_erased_masked": sigla_masked_total,
            "frequency_baseline_top1": round(freq_top1 / max(1, n_eval), 4),
            "frequency_baseline_top5": round(freq_top5 / max(1, n_eval), 4),
            "held_out_top1_accuracy": round(e_top1 / max(1, n_eval), 4),
            "held_out_top5_accuracy": round(e_top5 / max(1, n_eval), 4),
            "markov_top1_accuracy": round(m_top1 / max(1, n_eval), 4),
            "markov_top5_accuracy": round(m_top5 / max(1, n_eval), 4),
            "transformer_top1_accuracy": round(t_top1 / max(1, n_eval), 4) if tf_bundle else None,
            "transformer_top5_accuracy": round(t_top5 / max(1, n_eval), 4) if tf_bundle else None,
            "held_out_perplexity": round(perplexity, 2),
            "expected_calibration_error": round(ece, 4),
            "broken_lacuna_slots_restored": len(lacuna_restorations),
            "physical_lacuna_slots": len(physical_lacunae),
            "sigla_uncertain_slots": len(sigla_uncertain_restorations),
        },
        "top_physical_lacuna_restorations": physical_lacunae[:40],
        "top_sigla_uncertain_restorations": sigla_uncertain_restorations[:40],
        "top_lacuna_restorations": lacuna_restorations[:60],
        "ht13_contextual_predictions": ht13_audit,
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "linear_a_inpaint.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
