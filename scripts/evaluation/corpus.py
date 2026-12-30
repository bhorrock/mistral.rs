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


def regression():
    intents = [
        ("Please return the full payment to my card.", "refund"),
        ("Reverse the last transaction.", "refund"),
        ("I need a copy of the itemized invoice.", "billing"),
        ("Explain the tax on my bill.", "billing"),
        ("Change my display name.", "other"),
        ("I want to update my profile picture.", "other"),
    ]
    timing = [
        "No hurry.",
        "Please handle this today.",
        "This is an emergency. Act immediately!",
    ]
    plans = [
        "Keep my subscription active.",
        "Also cancel my subscription.",
        "I considered cancelling but changed my mind.",
    ]
    cases = []
    for index, (message, intent) in enumerate(intents):
        for level, when in enumerate(timing):
            for plan, action in enumerate(plans):
                cases.append(
                    Case(
                        f"routing-{index}-{level}-{plan}",
                        {"message": f"{message} {action} {when}"},
                        REFUND.questions,
                        {"intent": intent, "cancel": plan == 1, "urgency": level},
                    )
                )
    return cases
