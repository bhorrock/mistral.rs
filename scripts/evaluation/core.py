"""Labelled SystemOne requests and validated observations."""

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from urllib.request import Request, urlopen

from scripts.bench_nvfp4_serving import digest

Z_95 = 1.959963984540054
SUM_TOLERANCE = 1e-5
DEFAULT_TIMEOUT = 1200


@dataclass(frozen=True)
class Case:
    id: str
    state: object
    questions: dict
    labels: dict

    def __post_init__(self):
        if (
            not self.id
            or not self.questions
            or self.labels.keys() != self.questions.keys()
        ):
            raise ValueError(f"Missing questions or labels in {self.id}")
        for name, q in self.questions.items():
            label = self.labels[name]
            kind = q["type"]
            if kind == "noul" and type(label) is bool:
                continue
            if kind == "choice" and label in q["criteria"]:
                continue
            if (
                kind == "score"
                and type(label) is int
                and 0 <= label < len(q["criteria"])
            ):
                continue
            raise ValueError(f"Invalid label or question type for {self.id}/{name}")

    def payload(self, size):
        return {"state": self.state, "questions": self.questions, "set_size": size}

    def fingerprint(self, size):
        # Candidate ordering changes token assignment.
        return digest(
            json.dumps(
                [self.payload(size), self.labels], separators=(",", ":")
            ).encode()
        )


def corpus(path):
    cases = [
        Case(**json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Empty corpus or duplicate case IDs")
    return cases


def probability(x):
    if type(x) not in (int, float) or not 0 <= x <= 1:
        raise ValueError(f"Invalid probability {x}")
    return x


def validate(question, answer):
    kind = question["type"]
    if answer.get("type", kind) != kind:
        raise ValueError("Wrong answer type")
    if kind == "noul":
        probability(answer["noul"])
        return
    probability(answer["confidence"])
    p = answer["probabilities"]
    criteria = question["criteria"]
    if kind == "score":
        legend = {str(i): name for i, name in enumerate(criteria)}
        if answer["legend"] != legend:
            raise ValueError("Wrong score legend")
        criteria = legend
    if (
        set(p) != set(criteria)
        or abs(sum(map(probability, p.values())) - 1) > SUM_TOLERANCE
    ):
        raise ValueError("Incomplete or unnormalized probabilities")
    if kind == "choice":
        if p[answer["choice"]] != max(p.values()):
            raise ValueError("Choice disagrees with probabilities")
    else:
        expected = sum(int(k) * v for k, v in p.items())
        if not math.isclose(answer["score"], expected, abs_tol=SUM_TOLERANCE):
            raise ValueError("Score disagrees with probabilities")


@dataclass(frozen=True)
class Client:
    base: str
    model: str = "default"
    timeout: float = DEFAULT_TIMEOUT

    def run(self, case, size):
        body = dict(case.payload(size), model=self.model)
        request = Request(
            self.base.rstrip("/") + "/v1/systemone",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        elapsed = time.perf_counter() - start
        answers = result["answers"]
        if answers.keys() != case.questions.keys():
            raise ValueError(f"Wrong answer IDs for {case.id}")
        for key, q in case.questions.items():
            validate(q, answers[key])
        usage = result["usage"]
        if (
            usage["output_tokens"] != 0
            or type(usage["input_tokens"]) is not int
            or usage["input_tokens"] <= 0
        ):
            raise ValueError("Unexpected decision token usage")
        return {
            "id": case.id,
            "set_size": size,
            "request_hash": case.fingerprint(size),
            "model": result["model"],
            "labels": case.labels,
            "answers": answers,
            "tokens": usage["input_tokens"],
            "seconds": elapsed,
        }


def quality(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        metrics = groups[str(row["set_size"])]
        for key, answer in row["answers"].items():
            label = row["labels"][key]
            if "noul" in answer:
                p = answer["noul"]
                metrics["noul_accuracy"].append((p >= 0.5) == label)
                metrics["noul_brier"].append((p - label) ** 2)
            elif "choice" in answer:
                metrics["choice_accuracy"].append(answer["choice"] == label)
                metrics["choice_brier"].append(
                    sum(
                        (p - (k == label)) ** 2
                        for k, p in answer["probabilities"].items()
                    )
                )
            else:
                metrics["score_mae"].append(abs(answer["score"] - label))
    return {s: {k: estimate(k, v) for k, v in m.items()} for s, m in groups.items()}


def estimate(metric, values):
    estimate = fmean(values)
    n = len(values)
    result = {"mean": estimate, "n": n}
    if metric.endswith("_accuracy"):
        scale = 1 + Z_95**2 / n
        center = (estimate + Z_95**2 / (2 * n)) / scale
        radius = (
            Z_95
            * math.sqrt(estimate * (1 - estimate) / n + Z_95**2 / (4 * n * n))
            / scale
        )
        result["wilson95"] = [max(0, center - radius), min(1, center + radius)]
    return result
