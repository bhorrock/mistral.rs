"""Compare matching, labelled decision reads across precisions and devices."""

import math
from collections import defaultdict
from statistics import fmean

from scripts.bench_nvfp4_serving import percentile


def index(rows):
    by_id = {(r["id"], r["set_size"]): r for r in rows}
    if not by_id or len(by_id) != len(rows):
        raise ValueError("Empty or duplicate reference observations")
    return by_id


def compare(reference, candidate):
    expected = index(reference)
    actual = index(candidate)
    if actual.keys() != expected.keys():
        raise ValueError("Different case IDs or layouts")
    groups = defaultdict(lambda: defaultdict(list))
    for key, ref in expected.items():
        row = actual[key]
        if (
            any(row[k] != ref[k] for k in ("request_hash", "tokens", "labels"))
            or row["answers"].keys() != ref["answers"].keys()
        ):
            raise ValueError(f"Different inputs or token usage for {key}")
        metrics = groups[str(key[1])]
        for name, a in ref["answers"].items():
            b = row["answers"][name]
            if "noul" in a:
                metrics["probability"].append(abs(a["noul"] - b["noul"]))
                metrics["noul_agreement"].append(
                    (a["noul"] >= 0.5) == (b["noul"] >= 0.5)
                )
                continue
            if a["probabilities"].keys() != b["probabilities"].keys():
                raise ValueError(f"Candidate mismatch for {key}/{name}")
            for option, p in a["probabilities"].items():
                metrics["probability"].append(abs(p - b["probabilities"][option]))
            metrics["confidence"].append(abs(a["confidence"] - b["confidence"]))
            if "choice" in a:
                metrics["choice_agreement"].append(a["choice"] == b["choice"])
            else:
                if a["legend"] != b["legend"]:
                    raise ValueError(f"Different score scales for {key}")
                metrics["score"].append(abs(a["score"] - b["score"]))
    summary = {}
    for size, values in groups.items():
        stats = {}
        for metric, x in values.items():
            if not all(math.isfinite(v) for v in x):
                raise ValueError("Nonfinite difference")
            if metric.endswith("_agreement"):
                stats[metric] = fmean(x)
            else:
                stats[metric + "_mae"] = fmean(x)
                stats[metric + "_max"] = max(x)
                stats[metric + "_p95"] = percentile(x, 0.95)
        summary[size] = stats
    return summary


def violations(summary, max_error, min_agreement):
    failures = []
    for size, metrics in summary.items():
        if metrics["probability_max"] > max_error:
            failures.append(f"set_size={size} probability error exceeds {max_error}")
        for key, v in metrics.items():
            if key.endswith("_agreement") and v < min_agreement:
                failures.append(f"set_size={size} {key} below {min_agreement}")
    return failures
