"""What the language model reads about a step, and how it can answer.

Every quantity has a letter, drawn anew for every question, and the model answers with the letter. With its name in the answer it
only ever names what has paid in a lesson before: a small model learned in our trials to say "its trend" and never said "Monday",
whatever the notes showed. In the lessons many quantities carry a name that was made up, so that a name it has never met is
nothing unusual. The letter comes last in the answer. Then all answers together are a tree of 25 words and not of 280, and a
lesson takes two thirds of the time.

The notes are a rough look at half of the laws, in steps of one digit, and what is missed most comes first.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np

from reflexive.research.laws import NAMES
from reflexive.research.steps import LINES, NONE, OF, SHOWN, Step

SYSTEM = (
    "You study a market. You describe how large the next hour's move of a coin will be, one law at a time. "
    "A law names a span, a use and the letter of a quantity. A good law explains what the known laws still miss, "
    "and it stays true in the months to come. When nothing is left to find, the answer is none."
)
SAYS_NONE = "none"
# No word of the columns that arrive later is in here: trades, number, eager, buyers
_WHAT = ("rise in", "share of", "age of", "cost of", "spread of", "balance of", "speed of", "change in", "value of", "count of", "wait for", "interest in", "risk of", "depth of", "use of")
_WHOSE = ("old", "new", "large", "small", "foreign", "local", "open", "closed", "early", "late", "private", "public", "cheap", "idle", "locked", "fresh", "secret", "daily")
_THING = (
    "orders", "wallets", "holders", "fees", "bets", "loans", "news", "searches", "miners", "deposits", "withdrawals", "bids", "offers", "options", "futures",
    "votes", "posts", "followers", "blocks", "transfers", "contracts", "premiums", "queues", "accounts", "developers", "tokens", "rewards", "stakes", "swaps",
    "pools", "bridges", "listings", "rumours", "visits", "downloads", "debts", "rates", "margins", "hedges", "auctions", "burns", "grants", "taxes", "servers",
    "funds", "banks", "brokers", "games", "artists", "stores", "shops", "bonds", "ships", "farms", "mines", "storms", "songs", "maps", "keys", "doors",
)
_WHERE = ("", "", "", "in Seoul", "in Europe", "of funds", "on other exchanges", "at night", "on its chain", "among friends", "abroad", "of its rivals", "on paper", "since spring")


@dataclass(frozen=True)
class Notes:
    text: str
    replies: dict[int, str]  # what to answer for every law that can be named, and for none


def made_up(rng: np.random.Generator) -> str:
    words = (rng.choice(_WHAT) if rng.random() < 0.5 else "", rng.choice(_WHOSE) if rng.random() < 0.6 else "", rng.choice(_THING), rng.choice(_WHERE))
    return " ".join(word for word in words if word)


def write(step: Step, rng: np.random.Generator, invented: float = 0.0) -> Notes:
    """`invented` is the share of the quantities whose name is made up."""
    there = rng.permutation(np.flatnonzero(step.there))
    there = there[np.argsort(-np.abs(step.plots[there]).max(axis=1), kind="stable")]  # what is missed most comes first
    letters = dict(zip(there.tolist(), rng.choice(list(string.ascii_uppercase), len(there), replace=False).tolist(), strict=True))
    called = {line: made_up(rng) if rng.random() < invented else LINES[line] for line in letters}
    plots, lines = step.plots, []
    show = lambda level: f"{level:+d}" if level else "0"  # noqa: E731
    for line, letter in letters.items():
        levels = [show(level) for level in plots[line]]
        if LINES[line].startswith("the clock"):
            says = levels[0]
        else:
            plain, either = (" ".join(map(" ".join, zip(SHOWN, some, strict=True))) for some in (levels[: len(SHOWN)], levels[len(SHOWN) :]))
            says = f"{plain}, either {either}"
        lines.append(f"{letter}. {called[line]}: {says}")
    known = "\n".join(f"- {' '.join([*_how(k), called[OF[k]]])}" for k in step.known if step.there[OF[k]]) or "- none yet"
    text = (
        f"Laws that are known:\n{known}\n\n"
        "What can be read, and what the known laws still miss when it is high (+ larger moves, - smaller moves, from 0 to 9), "
        "the most first:\n"
        + "\n".join(lines) + "\n\nName the next law: span, use, letter. Or none."
    )
    replies = {int(k): " ".join([*_how(k), letters[OF[k]]]) for k in np.flatnonzero(step.open[:-1])}
    return Notes(text, replies | {NONE: SAYS_NONE})


def _how(k: int) -> tuple[str, ...]:
    """The span and the use. A clock has neither."""
    return tuple(part.removesuffix(" way") for part in NAMES[k].split(", ")[1:]) if LINES[OF[k]] != NAMES[k] else ()


def spellings() -> list[str]:
    """Every answer there can be, whatever the letters are."""
    ways = dict.fromkeys(_how(k) for k in range(NONE))
    return [" ".join([*way, letter]) for way in ways for letter in string.ascii_uppercase] + [SAYS_NONE]
