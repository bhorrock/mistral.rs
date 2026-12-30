from .core import Case
from .nemotron import REFUND

MESSAGES = [
    ("Why did my total increase? I need an invoice breakdown.", "billing", False, 0),
    ("Cancel my subscription immediately. This is urgent.", "other", True, 2),
    ("Please reverse this charge today. Keep my plan active.", "refund", False, 1),
    ("This is urgent! Explain this unexpected invoice now.", "billing", False, 2),
    ("End my plan at renewal. No rush.", "other", True, 0),
    ("I was charged twice. Refund me and cancel my plan today.", "refund", True, 1),
    (
        "I thought about cancelling but only need an invoice explanation.",
        "billing",
        False,
        0,
    ),
    ("How do I change my account photo?", "other", False, 0),
    ("My account was compromised. Freeze access immediately.", "other", False, 2),
]


def examples():
    return [REFUND] + [
        Case(
            f"message-{i}",
            {"message": msg},
            REFUND.questions,
            {"intent": intent, "cancel": cancel, "urgency": urgency},
        )
        for i, (msg, intent, cancel, urgency) in enumerate(MESSAGES)
    ]
