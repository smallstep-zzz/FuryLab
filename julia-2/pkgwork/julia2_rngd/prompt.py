# SPDX-License-Identifier: Apache-2.0
# Derived from the Julia-2 runtime (SupersonicLabs/Julia-2, Apache-2.0) julia2/prompt.py, unchanged.
"""Julia-2 prompt: one causal sequence per question, answer read at the final token.

    ### State
    <state text / JSON>            (images: <|vision_start|><|image_pad|>*n<|vision_end|> before the text)

    ### Question (<type>)
    <instructions>

    ### Options
    A. key: description
    B. ...

    ### Answer:

The readout maps the last hidden state to 255 option codes (A..Z, AA..). Nothing is generated.
"""
import json
import string

MAX_OPTIONS = 255
TYPES = ("choice", "noul", "score")
IMAGE_TOKEN, VISION_START, VISION_END = "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"


def _codes():
    c = list(string.ascii_uppercase)
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            c.append(a + b)
    return c[:MAX_OPTIONS]


CODES = _codes()


def as_text(x):
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return "\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" for k, v in x.items())
    return json.dumps(x, ensure_ascii=False)


def options_for(q):
    """System One question -> [(key, description)] in presented order."""
    t, crit = q.get("type"), q.get("criteria") or {}
    if t == "noul":
        c = crit if isinstance(crit, dict) else {}
        return [("true", c.get("true") or "Yes"), ("false", c.get("false") or "No")]
    if t == "score":
        levels = crit if isinstance(crit, list) else [crit[k] for k in sorted(crit, key=float)]
        return [(str(i), str(d)) for i, d in enumerate(levels)]
    if t != "choice" or not isinstance(crit, dict) or not crit:
        raise ValueError(f"bad question: type={t!r}")
    return [(k, v if isinstance(v, str) and v else (k if v in (None, "") else json.dumps(v, ensure_ascii=False))) for k, v in crit.items()]


def render(state, qtype, instructions, options, image_tokens=None):
    """options: [(key, desc)] -> prompt text. Codes are assigned by position."""
    if len(options) > MAX_OPTIONS:
        raise ValueError(f"options exceed {MAX_OPTIONS}")
    st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    if image_tokens:
        st = "".join(VISION_START + IMAGE_TOKEN * int(n) + VISION_END for n in image_tokens) + "\n" + st
    lines = [f"{c}. {k}" if (d == k or not d) else f"{c}. {k}: {d}" for c, (k, d) in zip(CODES, options)]
    return (f"### State\n{st}\n\n### Question ({qtype})\n{as_text(instructions)}\n\n### Options\n" + "\n".join(lines) + "\n\n### Answer:")
