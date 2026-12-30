"""Target complete rendered reads, including the model-specific template."""

import random
import re
from urllib.error import HTTPError

from scripts.bench_nvfp4_serving import PROMPT_ADJUSTMENT_LIMIT, WORDS

from .core import Case

POSITIONS = ("begin", "middle", "end")
COLORS = ("red", "blue", "green", "yellow")
CALIBRATION_WORDS = 8
LIMIT_PATTERNS = (
    r"Decision read needs (\d+) tokens and \d+ options\. Limits are (\d+) tokens",
    r"Decision prompt has (\d+) tokens, exceeding model context length (\d+)",
)


def retrieval(target, position, words, seed, *, anchor=None, evidence_position=None):
    # Anchor both the random word stream and color pair while changing length or placement.
    rng = random.Random(f"{seed}/{target if anchor is None else anchor}")
    answer = COLORS[
        (rng.randrange(len(COLORS)) + POSITIONS.index(evidence_position or position))
        % len(COLORS)
    ]
    distractor = COLORS[(COLORS.index(answer) + 1) % len(COLORS)]
    filler = rng.choices(WORDS, k=max(0, words - CALIBRATION_WORDS)) + ["river"] * min(
        words, CALIBRATION_WORDS
    )
    split = {"begin": 0, "middle": words // 2, "end": words}[position]
    text = " ".join(
        filler[:split]
        + [f"Case Orion has color {answer}. Case Vega has color {distractor}."]
        + filler[split:]
    )
    q = {
        "type": "choice",
        "instructions": "Which color belongs to case Orion?",
        "criteria": dict.fromkeys(COLORS),
    }
    return Case(
        f"retrieve-{target}-{position}",
        {"records": text},
        {"color": q},
        {"color": answer},
    )


def limits(exc):
    with exc:
        body = exc.read().decode(errors="replace")
    if exc.code == 400:
        for pattern in LIMIT_PATTERNS:
            match = re.search(pattern, body)
            if match:
                return tuple(map(int, match.groups()))
    raise exc


def measure(client, target, position, seed, limit=None):
    words = CALIBRATION_WORDS
    seen = set()
    for _ in range(PROMPT_ADJUSTMENT_LIMIT):
        if words < 0 or words in seen:
            break
        seen.add(words)
        case = retrieval(target, position, words, seed)
        try:
            row = client.run(case, 1)
            tokens = row["tokens"]
        except HTTPError as exc:
            tokens, capacity = limits(exc)
            if tokens <= target or (limit and limit != capacity):
                raise
        else:
            if tokens == target:
                row.update(
                    target=target,
                    position=position,
                    words=words,
                    correct=row["answers"]["color"]["choice"] == case.labels["color"],
                )
                if target == limit:
                    overflow = retrieval(target, position, words + 1, seed)
                    try:
                        client.run(overflow, 1)
                    except HTTPError as exc:
                        if limits(exc) != (target + 1, target):
                            raise ValueError(
                                "Expected an exact one-token overflow"
                            ) from exc
                        row["overflow_rejected"] = True
                    else:
                        raise ValueError("Server accepted over-limit input")
                return row
        words += target - tokens
    raise ValueError(f"Could not render exactly {target} tokens at {position}")


def sweep(client, lengths, seed, limit, repeat):
    for target in lengths:
        for position in POSITIONS:
            for trial in range(repeat):
                yield dict(measure(client, target, position, seed, limit), trial=trial)
