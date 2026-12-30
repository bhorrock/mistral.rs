"""LFM3 d1 and d1-Omni text decision checks."""

import math

from .core import Case

BILLING = Case(
    "duplicate",
    {"customer": "Sam", "message": "My card was charged twice. Please help today."},
    {
        "urgent": {
            "type": "noul",
            "instructions": "Does the customer need urgent help?",
        },
        "department": {
            "type": "choice",
            "instructions": "Which department should handle this request?",
            "criteria": {
                "billing": "Payments and invoices",
                "support": "Technical problems",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate urgency.",
            "criteria": ["low", "medium", "high"],
        },
    },
    {"urgent": True, "department": "billing", "urgency": 1},
)


def check(row):
    for key, answer in row["answers"].items():
        if "probabilities" in answer and not math.isclose(
            answer["confidence"], max(answer["probabilities"].values()), abs_tol=1e-6
        ):
            raise ValueError(f"d1 peak confidence mismatch for {key}")
