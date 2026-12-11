"""Losses and verifier from p059_bg_reuse, p059_sfpo, and p013_risk_math_v2."""

import math
import re

from decimal import Decimal, InvalidOperation

def clipped_grpo_loss(logp, old, mask, advantages, total_responses):
    import torch

    if logp.shape != old.shape or logp.shape != mask.shape:
        raise ValueError('Likelihood/mask shape mismatch')
    lengths = mask.sum(1)
    if len(advantages) != len(logp) or bool((lengths <= 0).any()):
        raise ValueError('Invalid response/advantage shape')
    a = torch.as_tensor(advantages, device=logp.device, dtype=logp.dtype)[:, None]
    ratio = (logp - old.detach()).exp()
    token_scores = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a) * mask
    # Ordinary GRPO: average tokens within response, then all B*G responses.
    return -(token_scores.sum(1) / lengths).sum() / total_responses

def independent_coefficients(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (len(rewards) - 1))
    return [(r - mean) / (std + 1e-8) for r in rewards]

_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_EXPLICIT = re.compile(r"(?im)^\s*(?:####|Final answer\s*:)\s*\$?\s*("+_NUMBER+r")\s*[.!]?\s*$")

_BOXED = re.compile(r"\\boxed\s*\{\s*\$?\s*("+_NUMBER+r")\s*\}")

_ANY = re.compile(r"(?<![\w.])"+_NUMBER+r"(?!\w)")

def _decimal(value):
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None

def parse_final(text):
    for pattern in (_EXPLICIT, _BOXED):
        matches=pattern.findall(text)
        if matches:
            return _decimal(matches[0]) if len(matches)==1 else None
    numbers=_ANY.findall(text)
    return _decimal(numbers[-1]) if numbers else None

def verify(text,gold,truncated=False):
    return not truncated and parse_final(text)==gold
