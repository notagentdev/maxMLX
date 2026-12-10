"""Keep the accepted part of a verify window on Qwen4 without running it again.

A speculative round runs the committed tokens and the drafts through the
model in one window. When the target rejects a draft, the caches have taken
in rows that never happened. The attention caches give them back by trimming.
The gated delta nets cannot: each keeps one state that has absorbed the whole
window. Without a way back the round restores every cache to where the window
started and the next window computes the accepted rows a second time, in
place of drafts.

So while a window runs under `capture`, every layer that cannot trim records
what its state is made from:

    gated delta net   the convolution's input rows, the recurrence's inputs
                      (q, k, v and the gates, after the convolution) and the
                      state the window started from; a layer that ran as one
                      kernel (qwen4_gdn.py) records that kernel's inputs
    n-gram layer      the token history its hashes read and the input rows of
                      its short convolution

`commit_prefix` then binds the caches to the window's first `keep` rows: the
convolution and history states are slices of what was recorded, the delta
state is the recurrence alone over the kept rows (one kernel call per layer,
only in a round that rejected a draft), the attention caches trim. Nothing in
front of the recurrence runs again: no projection, no MoE (the one-kernel
layer runs its kernel on the kept rows, which is its convolution too).

The kept rows are the window's own rows, as they are in a round that accepts
every draft.

This is `maxmlx.mlx_backend.gdn_capture` for Qwen4's layers (its delta net
normalizes with another eps and its n-gram layer keeps two more states); the
idea of committing a captured prefix is MTPLX's (Apache-2.0).

MAXMLX_QWEN4_PREFIX_COMMIT=0 turns it off: a rejected round then restores the
caches and carries its tokens, as before.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import mlx.core as mx

# The running capture's records, by the id of the recording module.
_SINK: Optional[Dict[int, Any]] = None


def enabled() -> bool:
    return os.environ.get("MAXMLX_QWEN4_PREFIX_COMMIT", "1").strip() != "0"


def sink() -> Optional[Dict[int, Any]]:
    """Where a layer records during a capture; None outside one."""
    return _SINK


def _layers(model) -> list:
    text = getattr(model, "language_model", model)
    return list(text.model.layers)


def supported(model) -> bool:
    """Whether a rejected window of this model can keep its accepted rows."""
    return enabled() and all(
        hasattr(layer, "linear_attn") or hasattr(layer, "self_attn") for layer in _layers(model)
    )


@contextmanager
def capture(model) -> Iterator[Dict[int, Any]]:
    """Run a forward with the delta nets and the n-gram layer recording.
    Yields the records; empty when this model is not captured."""
    global _SINK
    if model is None or not supported(model):
        yield {}
        return
    records: Dict[int, Any] = {}
    _SINK = records
    try:
        yield records
    finally:
        _SINK = None


def commit_prefix(model, cache, records: Dict[int, Any], keep: int, verified: int) -> bool:
    """Bind `cache` to the first `keep` rows of the window of `verified` rows
    that `records` come from. False, with nothing changed, when the records do
    not cover every layer of that window."""
    layers = _layers(model)
    if not records or not 0 < keep <= verified or len(layers) != len(cache):
        return False
    # Every layer is checked before one cache changes: a half-committed set of
    # caches has no way back.
    plan = []
    for layer, entry in zip(layers, cache):
        if not hasattr(layer, "linear_attn"):
            if not hasattr(entry, "trim"):
                return False
            plan.append((entry, None, None, None))
            continue
        gdn = layer.linear_attn
        rec = records.get(id(gdn))
        if rec is None or gdn.recorded_rows(rec) != verified:
            return False
        ple = None
        if layer.ple is not None:
            ple = (records.get(id(layer.ple)), records.get(id(layer.ple.ple_embedding)))
            if ple[0] is None or ple[1] is None:
                return False
        plan.append((entry, layer, rec, ple))

    trim = verified - keep
    if not trim:
        return True  # the window is kept whole: the caches hold it
    for entry, layer, rec, ple in plan:
        if layer is None:
            entry.trim(trim)
            continue
        # The conv state after row keep - 1 is the convolution's last inputs
        # up to it; the delta state is the recurrence over the kept rows.
        entry[0], entry[1] = layer.linear_attn.kept(rec, keep)
        if ple is not None:
            conv_rows, history = ple
            embedding = layer.ple.ple_embedding
            entry[2] = mx.contiguous(conv_rows[:, keep : keep + layer.ple.short_conv_state_len])
            entry[3] = mx.contiguous(history[:, keep : keep + embedding.ngram_size - 1]) ^ embedding.eos_token_id
    return True
