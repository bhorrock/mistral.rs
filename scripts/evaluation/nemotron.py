from examples.server.nemotron_decision import QUESTIONS

from .core import Case

REVISION = "cb83b363e8cbef0b2345a5f656eee0c5fc820146"
# Dense PyTorch FP32, with separate expectations for each attention layout.
REFERENCE = {
    1: (430, 0.99890, 0.0018, [0.5845, 0.4021, 0.0133]),
    3: (302, 0.99848, 0.0027, [0.5392, 0.4393, 0.0215]),
}
PROBABILITY_TOLERANCE = 0.015
ORDER_TOLERANCE = 0.001
REFUND = Case(
    "refund",
    {"message": "Please refund my last payment."},
    QUESTIONS,
    {"intent": "refund", "cancel": False, "urgency": 0},
)


def check(row):
    tokens, refund, cancel, urgency = REFERENCE[row["set_size"]]
    a = row["answers"]
    errors = [
        abs(a["intent"]["probabilities"]["refund"] - refund),
        abs(a["cancel"]["noul"] - cancel),
    ]
    errors.extend(
        abs(a["urgency"]["probabilities"][str(i)] - p) for i, p in enumerate(urgency)
    )
    if (
        row["tokens"] != tokens
        or a["intent"]["choice"] != "refund"
        or max(errors) > PROBABILITY_TOLERANCE
    ):
        raise ValueError(
            f"FP32 reference mismatch for layout {row['set_size']}, max error {max(errors)}"
        )


def isolation(client, original):
    changed = dict(reversed(QUESTIONS.items()))
    changed["cancel"] = {"type": "noul", "instructions": "Is the message a question?"}
    case = Case("changed", REFUND.state, changed, REFUND.labels)
    score = client.run(case, 3)["answers"]["urgency"]["score"]
    if abs(score - original["answers"]["urgency"]["score"]) > ORDER_TOLERANCE:
        raise ValueError("Packed question isolation failed")
