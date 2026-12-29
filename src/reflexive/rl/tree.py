"""Every reply a policy could give, as one tree of tokens.

Replies that decide different things still share most of their words. In a tree every word is read once,
so a single pass tells how likely each reply is. Where the tree splits, the policy decides. Everywhere
else it only has to keep the format.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Choice:
    """Replies to one context that are compared with each other. What all of them have in common counts as
    given: two replies that differ in one word are a question about that word."""

    replies: Sequence[Sequence[int]]
    rewards: np.ndarray
    prior: np.ndarray  # how likely an undecided policy is to give each of them


@dataclass(frozen=True)
class Aim:
    """What the policy should make of a choice; see `choice_loss`."""

    charge: float  # reward that one nat of distance from the prior costs
    cover: float  # the same for the part that keeps every good reply in play
    detail: float = 1.0  # share of both that decisions after the first one of a reply cost


@dataclass(frozen=True)
class Split:
    node: int
    options: list[int]  # the tokens to choose from
    weight: float  # how often an undecided policy comes here


class Tree:
    """Node 0 is the context, every other node is one token that follows its parent.

    `formats` are pairs (node, token): nothing but this token may follow this node. `routes` name, for every
    choice and reply, the pairs (split, option) that set the reply apart from the others of its choice.
    """

    def __init__(self, choices: Sequence[Choice], spelled: Sequence[tuple[Sequence[int], Sequence[bool]]]):
        """`spelled` are replies whose format is trained as well, each with the tokens that count as format.
        Spelling out all replies would make the tree several times larger and teach the same thing."""
        self.choices = choices
        self._nodes, self._next = [(-1, -1, 0)], [{}]  # token, parent, depth; and the children by token
        self.splits: list[Split] = []
        self.routes: list[list[list[tuple[int, int]]]] = []
        for choice in choices:
            self._add_choice(choice)
        decided = {split.node for split in self.splits}
        formats = {
            (node, token)
            for reply, counts in spelled
            for node, token, mine in zip(self._path(reply), reply, counts, strict=True)
            if mine and node not in decided
        }
        self.formats = sorted(formats)
        self._prune()

    def __len__(self) -> int:
        return len(self.tokens)

    def _path(self, reply: Sequence[int]) -> list[int]:
        """The node before each token of a reply, which is added where it is new."""
        node, path = 0, []
        for token in reply:
            path.append(node)
            if token not in self._next[node]:
                self._next[node][token] = len(self._nodes)
                self._nodes.append((token, node, self._nodes[node][2] + 1))
                self._next.append({})
            node = self._next[node][token]
        return path

    def _add_choice(self, choice: Choice) -> None:
        steps = [list(zip(self._path(reply), reply, strict=True)) for reply in choice.replies]
        options: dict[int, dict[int, float]] = {}
        for path, prior in zip(steps, choice.prior, strict=True):
            for node, token in path:
                tokens = options.setdefault(node, {})
                tokens[token] = tokens.get(token, 0.0) + prior
        number = {}
        for node, tokens in options.items():
            if len(tokens) > 1:
                number[node] = len(self.splits)
                self.splits.append(Split(node, list(tokens), sum(tokens.values()) / sum(choice.prior)))
        self.routes.append(
            [[(number[n], self.splits[number[n]].options.index(t)) for n, t in path if n in number] for path in steps]
        )

    def _prune(self) -> None:
        """Keeps what is needed to predict something. The last token of a reply is predicted but never read."""
        needed = np.zeros(len(self._nodes), bool)
        for node in {0, *(split.node for split in self.splits), *(node for node, _ in self.formats)}:
            while node >= 0 and not needed[node]:
                needed[node] = True
                node = self._nodes[node][1]
        kept = np.flatnonzero(needed)
        new = {int(old): i for i, old in enumerate(kept)}
        self.tokens = np.array([self._nodes[i][0] for i in kept])
        self.parent = np.array([new.get(self._nodes[i][1], -1) for i in kept])
        self.depth = np.array([self._nodes[i][2] for i in kept])
        self.splits = [Split(new[s.node], s.options, s.weight) for s in self.splits]
        self.formats = [(new[node], token) for node, token in self.formats]
        del self._nodes, self._next

    def sees(self) -> np.ndarray:
        """[nodes, nodes]: every node sees itself and what leads to it, never another branch."""
        seen = np.eye(len(self), dtype=bool)
        for node in range(1, len(self)):  # parents come first
            seen[node] |= seen[self.parent[node]]
        return seen


@dataclass(frozen=True)
class Lesson:
    """A context and all replies to it."""

    context: Any
    tree: Tree

    @property
    def tokens(self) -> np.ndarray:
        """What has to be read after the context."""
        return self.tree.tokens[1:]


def _by_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """log(sum(exp)) over the replies that begin with the same decision, one number per reply."""
    return np.array([np.logaddexp.reduce(values[groups == g]) for g in groups])


def targets(choice: Choice, groups: np.ndarray, charge: float, detail: float) -> tuple[np.ndarray, np.ndarray]:
    """The best policy for this context alone, as log-probabilities of the first decision of every reply and of
    the rest of it. `groups` numbers the first decisions.

    With one charge for everything that is p* ~ prior * exp(reward / charge). It judges a first decision by
    a soft average over all replies that begin with it. Where many of them are bad, that hides a good one, and a
    policy that decides word by word never gets there. With a lower charge for the rest, a first decision is
    worth nearly as much as the best reply behind it.
    """
    before = _by_group(np.log(choice.prior), groups)
    rest = np.log(choice.prior) - before + choice.rewards / (charge * detail)
    worth = _by_group(rest, groups)
    first = before + detail * worth
    size = np.array([(groups == g).sum() for g in groups])
    return first - np.logaddexp.reduce(first - np.log(size)), rest - worth


def choice_loss(logp: np.ndarray, choice: Choice, groups: np.ndarray, aim: Aim) -> tuple[float, np.ndarray]:
    """Loss of one choice, and its gradient with respect to `logp`, the log-probability of every reply.

    Two questions are asked at the same time, each with half the weight:

    KL(p || p*)  What earns most on average? Its gradient is the one of the expected reward. This is what
                 counts in the end, but alone it drops a reply that loses on average before the policy has
                 learned to see when it pays.
    KL(p* || p)  What would have been right here? With its own, higher charge `cover`. It never lets go of a
                 reply that is right somewhere, but alone it follows every accident of the future.
    """
    first, rest = targets(choice, groups, aim.charge, aim.detail)
    cover = sum(targets(choice, groups, aim.cover, aim.detail))
    p, right, begins = np.exp(logp), np.exp(cover), _by_group(logp, groups)
    away = begins - first + aim.detail * (logp - begins - rest)
    loss = 0.5 * (p * away).sum() + 0.5 * (right * (cover - logp)).sum()
    return float(loss), 0.5 * (p * (away + 1) - right)


def first_decisions(routes: Sequence[Sequence[tuple[int, int]]]) -> np.ndarray:
    """Which option every reply takes where the replies part for the first time."""
    return np.array([route[0][1] for route in routes])


@dataclass
class Learned:
    """What one lesson gives: numbers for the page, and gradients where the policy wants them."""

    loss: float
    lost: float  # nats that went to words outside the format
    logp: list[np.ndarray]  # per choice, the log-probability of every reply
    gradients: dict[int, np.ndarray]  # per node, of the loss with respect to the logits there


def lesson_loss(tree: Tree, logits: Callable[[int], np.ndarray], aim: Aim) -> Learned:
    """The whole lesson for a policy that hands out its logits node by node. Reference implementation: the
    language model computes the same in one pass and is tested against it."""
    gradients: dict[int, np.ndarray] = {}
    loss = lost = 0.0

    def add(node: int, gradient: np.ndarray) -> None:
        gradients[node] = gradients.get(node, 0.0) + gradient

    for node, token in tree.formats:
        z = logits(node)
        lost += np.logaddexp.reduce(z) - z[token]
        add(node, _softmax(z) - np.eye(len(z))[token])
    among = []
    for split in tree.splits:
        z = logits(split.node)
        allowed = np.full(len(z), -np.inf)
        allowed[split.options] = z[split.options]
        among.append(z[split.options] - np.logaddexp.reduce(z[split.options]))
        lost += split.weight * (np.logaddexp.reduce(z) - np.logaddexp.reduce(allowed))
        add(split.node, split.weight * (_softmax(z) - _softmax(allowed)))
    logp = [np.array([sum(among[s][o] for s, o in route) for route in routes]) for routes in tree.routes]
    for choice, routes, seen in zip(tree.choices, tree.routes, logp, strict=True):
        part, pull = choice_loss(seen, choice, first_decisions(routes), aim)
        loss += part
        for route, g in zip(routes, pull, strict=True):
            for s, o in route:
                split = tree.splits[s]
                towards = np.zeros(len(logits(split.node)))
                towards[split.options] = -np.exp(among[s])
                towards[split.options[o]] += 1
                add(split.node, g * towards)
    return Learned(loss + lost, lost, logp, gradients)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()
