"""The requests that only vllm-sr's MOBIUS models take, beside the standard set: python3 make_mobius.py > mobius.json

Deterministic. It covers what MOBIUS adds to the core types: `set` questions (with and without instructions,
descriptions and a threshold), a set beside the other types, require_full_input, the list of the questions in front
of the state (64 questions are listed, 65 are not, and a set's options count one by one), an empty state, an array
state, and what the creator's code refuses: a score of 11 levels and a request with no state.
"""

from __future__ import annotations

import json

from make_standard import TICKET

TEAMS = {
    "billing": "Charges, refunds and invoices",
    "shipping": "Deliveries and returns",
    "accounts": "Logins and passwords",
    "legal": None,
}


def requests() -> list[dict]:
    many = {f"q{i}": {"type": "noul", "instructions": f"Does the ticket mention the number {i}?"} for i in range(65)}
    return [
        {
            "name": "set",
            "request": {
                "state": TICKET,
                "questions": {
                    "teams": {
                        "type": "set",
                        "instructions": "Which teams must act on this ticket?",
                        "criteria": TEAMS,
                        "threshold": 0.4,
                    }
                },
            },
        },
        {
            "name": "set-undescribed",
            "request": {
                "state": TICKET,
                "questions": {"topics": {"type": "set", "criteria": {"refund": None, "delivery": None, "fraud": None}}},
            },
        },
        {
            "name": "set-beside-the-core",
            "request": {
                "state": TICKET,
                "questions": {
                    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
                    "teams": {"type": "set", "instructions": "Which teams must act?", "criteria": TEAMS},
                    "team": {
                        "type": "choice",
                        "instructions": "Which team leads?",
                        "criteria": TEAMS,
                        "require_full_input": True,
                    },
                    "mood": {
                        "type": "score",
                        "instructions": "How upset is the customer?",
                        "criteria": ["calm", "annoyed", "angry"],
                        "require_full_input": True,
                    },
                },
            },
        },
        {"name": "64-questions", "request": {"state": TICKET, "questions": dict(list(many.items())[:64])}},
        {"name": "65-questions", "request": {"state": TICKET, "questions": many}},
        {
            "name": "set-past-the-list",
            "request": {
                "state": TICKET,
                "questions": {
                    "words": {
                        "type": "set",
                        "instructions": "Which words does the ticket use?",
                        "criteria": {f"word {i}": None for i in range(60)},
                    },
                    **dict(list(many.items())[:5]),
                },
            },
        },
        {
            "name": "empty-state",
            "request": {"state": "", "questions": {"any": {"type": "noul", "instructions": "Is there a question?"}}},
        },
        {
            "name": "array-state",
            "request": {
                "state": [{"from": "customer", "text": TICKET}, {"from": "agent", "text": "We are on it."}],
                "questions": {"answered": {"type": "noul", "instructions": "Has the agent replied?"}},
            },
        },
        {
            "name": "score-11",
            "request": {
                "state": TICKET,
                "questions": {
                    "level": {"type": "score", "instructions": "How urgent?", "criteria": [str(i) for i in range(11)]}
                },
            },
        },
        {
            "name": "no-state",
            "request": {"state": None, "questions": {"any": {"type": "noul", "instructions": "Is there a question?"}}},
        },
    ]


if __name__ == "__main__":
    print(json.dumps(requests(), ensure_ascii=False, indent=1))
