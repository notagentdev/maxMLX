"""Qwen4's own MTP head as maxMLX's speculative drafter.

The head predicts the token after the one just committed, from that token's
embedding and the trunk's state at the position before it. It is one Qwen
Sparse Attention block of the trunk's kind with its own final mixer, and it
shares the trunk's embedding and output head. Layout (mlx-vlm
``qwen4_exp_mtp``, the ``mtp/model.safetensors`` of a pack)::

    pre_fc_norm_embedding    RMSNorm over the token embedding            [d]
    pre_fc_norm_hidden       ONE RMSNorm over all streams of the trunk   [hc * d]
    fc_embedding, fc_hidden  Linear d -> d; the embedding goes to every stream
    layers.0                 a full-attention decoder block
    hyper_connection_mixer   the head's own final mix, [hc * d] -> [d]

Two things differ from the Qwen3.5 head ``mtp_draft.MtpDrafter`` builds, and
both are handled here and in the arch, not in the shared loop:

* The head reads the trunk's hyper-connection streams BEFORE the trunk's final
  mix. ``qwen4_moe.streams_output`` makes ``text.model(...)`` return them and
  ``text.lm_head`` take them, which is what the loop reads and scores.
* A draft chain continues on the head's own streams (before its mixer), and
  the logits come from the head's mixer, then the trunk's head.

The round protocol (history from the prefill, absorb, trim, lazy chains) is
``MtpDrafter``'s, unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache

from ..mtp_draft import MtpDrafter, find_mtp_weights
from . import qwen4_moe as arch

logger = logging.getLogger(__name__)

# Every norm scale of the head is stored as `w` for `1 + w`, as the trunk's.
_FOLD_ONE = arch._FOLD_ONE + ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")
# Names of the head in a full checkpoint; a head file of its own has none.
_PREFIXES = ("language_model.mtp.", "model.mtp.")


class MtpHead(nn.Module):
    """The module tree of the head file."""

    def __init__(self, args: arch.TextArgs):
        super().__init__()
        self.hc, self.d = args.hc_count, args.hidden_size
        self.pre_fc_norm_embedding = arch.RMSNorm(self.d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = arch.RMSNorm(self.hc * self.d, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        block = dataclasses.replace(
            args, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[]
        )
        self.layers = [arch.DecoderLayer(block, layer_idx=0)]
        self.hyper_connection_mixer = arch.GatedResidual(args, use_combine=False)

    def fuse(self, embedding: mx.array, streams: mx.array) -> mx.array:
        """The block's input streams from a token embedding [B, T, d] and the
        state [B, T, hc * d] of the position before it."""
        e = self.fc_embedding(self.pre_fc_norm_embedding(embedding))
        h = self.pre_fc_norm_hidden(streams)
        h = self.fc_hidden(h.reshape(*h.shape[:-1], self.hc, self.d))
        return (e[..., None, :] + h).reshape(streams.shape)

    def __call__(
        self, embedding: mx.array, streams: mx.array, cache: Optional[Any] = None
    ) -> mx.array:
        """The head's streams [B, T, hc * d]. ``cache`` is the block's: the
        attention keys and values, then the indexer keys."""
        x = self.fuse(embedding, streams)
        mask = create_attention_mask(x, cache=cache[0] if cache is not None else None)
        return self.layers[0](x, mask=mask, conv_mask=None, cache=cache, ids=None)


class Qwen4MtpDrafter(MtpDrafter):
    """``MtpDrafter`` over Qwen4's head. ``hidden`` is the trunk's streams
    everywhere (see the module text)."""

    def make_cache(self) -> List[Any]:
        return [CacheList(KVCache(), KVCache())]

    def _step(self, hidden, token):
        streams = self.head(self.trunk.model.embed_tokens(token), hidden, self.cache[0])
        logits = self.trunk.lm_head(self.head.hyper_connection_mixer(streams))
        return logits, streams

    def _append(self, hidden, token_ids: List[int]) -> None:
        tokens = mx.array([[int(t) for t in token_ids]])
        # Only the cache update is ever evaluated: the rest of the block stays a graph.
        self.head(self.trunk.model.embed_tokens(tokens), hidden, self.cache[0])

    def _trim_to(self, offset: int) -> None:
        entry = self.cache[0]
        current = int(entry[0].offset)
        if current > offset:
            entry.trim(current - offset)


def find_head(model_dir: str) -> Optional[str]:
    """The head file of the checkpoint in ``model_dir``, or None."""
    path = os.path.join(model_dir, "mtp", "model.safetensors")
    return path if os.path.isfile(path) else find_mtp_weights(model_dir)


def sanitize(weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
    """Head tensors under the names and conventions of ``MtpHead``."""
    out: Dict[str, mx.array] = {}
    for k, v in weights.items():
        for prefix in _PREFIXES:
            if k.startswith(prefix):
                k = k[len(prefix) :]
                break
        else:
            if k.startswith("mtp."):
                # MTPLX packs the head under `mtp.` and stores some of its norm
                # scales with the 1 already added, in bf16 (measured on
                # Qwen4-35B-A3B-MTPLX: seven of nine). Not read here.
                raise ValueError(
                    "a head with `mtp.` names (MTPLX layout) is not supported: its "
                    "norm scales are not in the checkpoint's convention"
                )
        if k.endswith((".scales", ".biases")):
            raise ValueError(f"{k}: a quantized MTP head is not supported")
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            out[k[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = v
            continue
        if k.endswith(_FOLD_ONE):
            # In float32: bf16 cannot hold `1 + w` (see qwen4_moe.RMSNorm).
            v = 1.0 + v.astype(mx.float32)
        out[k] = v
    for k in [k for k in out if k.endswith("input_mix_weight_down.weight")]:
        p = k[: -len("input_mix_weight_down.weight")]
        parts = [p + "input_mix_weight_down"]
        if p + "block_inject_weight.weight" in out:
            parts.append(p + "block_inject_weight")
        arch._merge_linears(out, parts, target=p + "mix_down")
    return out


def _head_args(args: arch.TextArgs, weights_path: str) -> arch.TextArgs:
    """The trunk's arguments, checked against the head's own config when it
    has one beside the weights."""
    path = os.path.join(os.path.dirname(weights_path), "config.json")
    if os.path.basename(os.path.dirname(weights_path)) != "mtp" or not os.path.isfile(path):
        return args
    with open(path) as f:
        text = json.load(f).get("text_config") or {}
    for name in ("hidden_size", "hc_count", "hc_lowrank", "vocab_size", "head_dim",
                 "num_attention_heads", "num_key_value_heads", "num_experts"):
        if name in text and text[name] != getattr(args, name):
            raise ValueError(
                f"the MTP head is for another model: {name} is {text[name]}, "
                f"the trunk has {getattr(args, name)}"
            )
    theta = (text.get("mtp") or {}).get("rope_theta")
    if theta is not None and float(theta) != args.rope_theta:
        rope = dict(args.rope_parameters, rope_theta=float(theta))
        return dataclasses.replace(args, rope_parameters=rope)
    return args


def load(model, model_dir: str, k: int, weights_path: Optional[str] = None) -> Qwen4MtpDrafter:
    """The drafter for ``model`` from its checkpoint's head (or ``weights_path``).
    Switches the trunk to the streams output."""
    text = getattr(model, "language_model", model)
    path = weights_path or find_head(model_dir)
    if path is None:
        raise ValueError(f"{model_dir} ships no MTP head (looked for mtp/model.safetensors)")
    weights = sanitize(mx.load(path))
    head = MtpHead(_head_args(text.args, path))
    head.load_weights(list(weights.items()), strict=True)
    head.eval()
    mx.eval(head.parameters())
    arch.streams_output(text)
    size = sum(v.nbytes for v in weights.values())
    logger.info(
        "Qwen4 MTP drafter: %d tensors (%.2f GiB) from %s, k=%d; the trunk returns its streams",
        len(weights), size / 2**30, path, k,
    )
    return Qwen4MtpDrafter(head, text, k)
