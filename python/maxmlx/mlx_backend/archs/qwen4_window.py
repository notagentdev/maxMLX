"""Projections of a wide verify window (5 to 8 rows) for Qwen4-35B-A3B.

The small-M kernel (verify_qmm.py) is generated per row count, up to 8 rows.
Its process-wide patch of ``QuantizedLinear`` sends windows of 2 to
``verify_qmm.MROWS`` rows through it, 4 by default, for every model the
process serves. A window of 5 to 8 rows fell to MLX's matrix kernel in every
projection of every layer.

This module gives the quantized projections of ONE model a class of their
own. That class sends 5 to 8 rows through the same kernel generator and
leaves every other shape to the class it derives from, the process-wide patch
included. The process-wide row limit stays as it is, so no other model's
windows change.

Measured 2026-12-07 on Qwen4-35B-A3B (M1 Max, a whole verify window with the
hyper-connection kernels at 8 rows, medians of 10, two passes alike), ms:

    rows                      4      5      6      7      8
    projections on stock    26.9   40.6   50.2   55.5   59.0
    projections here        26.9   32.4   36.0   41.1   44.7

A row of a wide window has the bits the kernel gives it in a window of 2
(tested): the kernel has no term across rows.

A wider window alone does NOT raise the decode rate. With the DFlash2 drafter
(sampled 1.0 / 0.95 / 20, 400 tokens, one run each, plain 81-82 tok/s), 3 / 4 /
5 / 7 drafts a round: code 78.8 / 65.9 / 63.3 / 61.5 tok/s, AIME problems with
thinking 106.0 / 90.4 / 91.4 / 100.3, 87.8 / 84.2 / 76.5 / 67.0 and 92.4 / 102.2
/ 100.3 / 105.1. A round costs about 36 / 43 / 47 / 56 ms and gives, on code,
2.89 / 2.91 / 3.05 / 3.52 tokens. The round before it says little about a
round: after a round that took all 7 drafts the next gives 4.8-6.2 tokens,
against 3.7-5.5 over all rounds. So the drafter's depth stays 3; what a wide
window needs is a row count per round from the draft's own confidence (not
built).

MAXMLX_QWEN4_WINDOW_ROWS sets the widest window that takes the kernel (4 or
less: off, at most 8).
"""

from __future__ import annotations

import functools
import os

import mlx.nn as nn

from .. import verify_qmm

MAX_ROWS = 8  # the kernel generator's ceiling (verify_qmm.py: 4 lanes a row, 32 lanes)


@functools.lru_cache(maxsize=1)
def max_rows() -> int:
    """The widest window whose projections take the kernel (MAXMLX_QWEN4_WINDOW_ROWS)."""
    try:
        return max(1, min(MAX_ROWS, int(os.environ.get("MAXMLX_QWEN4_WINDOW_ROWS", str(MAX_ROWS)).strip())))
    except ValueError:
        return MAX_ROWS


class WindowLinear(nn.QuantizedLinear):
    """A quantized projection that takes the small-M kernel for the rows the
    process-wide patch leaves to the stock path."""

    def __call__(self, x):
        rows = x.shape[-2] if x.ndim >= 2 else 0
        if verify_qmm.MROWS < rows <= max_rows() and x.size == x.shape[-1] * rows and verify_qmm._PATCHED:
            bits = int(self.bits)
            inputs = int(self.weight.shape[1]) * 32 // bits
            outputs = int(self.weight.shape[0])
            if (
                x.shape[-1] == inputs
                and getattr(self, "biases", None) is not None
                and str(getattr(self, "mode", "affine")) == "affine"
                # 2 rows: every condition of the kernel but the row count.
                and verify_qmm.eligible(2, inputs, outputs, bits, int(self.group_size), x.dtype)
            ):
                y = verify_qmm.verify_qmm(
                    x.reshape(rows, inputs), self.weight, self.scales, self.biases,
                    group_size=int(self.group_size), bits=bits,
                )
                y = y.reshape(*x.shape[:-1], outputs)
                return y + self["bias"] if "bias" in self else y
        return super().__call__(x)


def widen(model) -> int:
    """Give every plain ``QuantizedLinear`` of `model` the class above; the
    number of projections changed. A second call changes nothing."""
    changed = 0
    for _, module in model.named_modules():
        if type(module) is nn.QuantizedLinear:
            module.__class__ = WindowLinear
            changed += 1
    return changed
