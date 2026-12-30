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

    charge: float  # reward that one nat of distance from the prior costs; 0 leaves this half of the lesson out
    cover: float  # the same for the part that keeps every good reply in play

    @property
    def first(self) -> float:
        """Weight of the first half, the one with `charge`."""
        return 0.5 if self.charge else 0.0


@dataclass(frozen=True)
class Split:
    """A place where different words may follow. Those that no route leads through belong to no choice."""

    node: int
    options: list[int]  # the tokens to choose from
    weight: float  # how often an undecided policy comes here


class Tree:
    """Node 0 is the context, every other node is one token that follows its parent.

    `formats` are pairs (node, token): nothing but this token may follow this node. `routes` name, for every
    choice and reply, the pairs (split, option) that set the reply apart from the others of its choice.
    """

    def __init__(
        self, choices: Sequence[Choice], spelled: Sequence[Sequence[int]], free: Sequence[Sequence[int]] = ()
    ):
        """`spelled` are replies whose format is trained as well: after each of their words only that may follow what
        a reply of the tree goes on with. Spelling out all replies would make the tree several times larger and teach
        the same thing. `free` are more replies, as good as the spelled ones, so where they differ any of their words
        will do. But some rule is needed there, too. A word that nobody trains drifts along with the others."""
        self.choices = choices
        replies = [*(reply for choice in choices for reply in choice.replies), *free, *spelled]
        self.tokens, self.parent, self.depth, nodes = _grow(replies)
        rows = iter(nodes)  # per reply: the context and then the node of every token
        self.splits: list[Split] = []
        self.routes: list[list[list[tuple[int, int]]]] = []
        for choice in choices:
            self._add_choice(choice, np.array([next(rows) for _ in choice.replies]))
        self.formats: list[tuple[int, int]] = []
        path = np.unique(nodes[len(replies) - len(spelled) :])
        for node in sorted(set(self.parent[path[path > 0]].tolist()) - {split.node for split in self.splits}):
            words = self.tokens[self.parent == node].tolist()
            if len(words) == 1:
                self.formats.append((node, words[0]))
            else:
                self.splits.append(Split(node, words, 1.0))
        self._prune()

    def __len__(self) -> int:
        return len(self.tokens)

    def _add_choice(self, choice: Choice, nodes: np.ndarray) -> None:
        """A node where the replies of this choice go on in different ways is a decision."""
        used, prior = np.zeros(len(self), bool), np.asarray(choice.prior, float)
        used[nodes[nodes > 0]] = True
        ways = np.bincount(self.parent[used], minlength=len(self))
        option = np.full(len(self), -1)  # of the nodes that follow a decision: which of its options they are
        number = np.full(len(self), -1)
        visits = np.bincount(nodes[:, 1:].ravel().clip(0), np.repeat(prior, nodes.shape[1] - 1), len(self))
        for node in np.flatnonzero(ways > 1):
            after = np.flatnonzero(used & (self.parent == node))
            option[after], number[after] = np.arange(len(after)), len(self.splits)
            self.splits.append(Split(int(node), self.tokens[after].tolist(), visits[after].sum() / prior.sum()))
        decided = (nodes > 0) & (option[nodes] >= 0)
        self.routes.append(
            [list(zip(number[row[at]].tolist(), option[row[at]].tolist())) for row, at in zip(nodes, decided)]
        )

    def _prune(self) -> None:
        """Keeps what is needed to predict something. The last token of a reply is predicted but never read."""
        needed = np.zeros(len(self), bool)
        for node in {0, *(split.node for split in self.splits), *(node for node, _ in self.formats)}:
            while node >= 0 and not needed[node]:
                needed[node] = True
                node = self.parent[node]
        new = np.cumsum(needed) - 1
        self.parent = np.where(self.parent[needed] < 0, -1, new[self.parent[needed]])
        self.tokens, self.depth = self.tokens[needed], self.depth[needed]
        self.splits = [Split(int(new[s.node]), s.options, s.weight) for s in self.splits]
        self.formats = [(int(new[node]), token) for node, token in self.formats]

    def sees(self) -> np.ndarray:
        """[nodes, nodes]: every node sees itself and what leads to it, never another branch."""
        seen = np.eye(len(self), dtype=bool)
        for node in range(1, len(self)):  # parents come first
            seen[node] |= seen[self.parent[node]]
        return seen


def _grow(replies: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One node for every beginning that a reply has, numbered in the order in which they come up. Returns the token,
    the parent and the depth of every node, and per reply its nodes from the context on, filled up with zeros."""
    longest = max(map(len, replies))
    words = np.array([[*reply, *[-1] * (longest - len(reply))] for reply in replies])
    nodes = np.zeros((len(words), longest + 1), int)
    many, count = words.max() + 1, 1
    for place in range(longest):
        going = np.flatnonzero(words[:, place] >= 0)
        same = np.unique(nodes[going, place] * many + words[going, place], return_inverse=True)[1]
        nodes[going, place + 1] = count + same
        count += same.max() + 1
    first = np.unique(nodes[:, 1:], return_index=True)
    order = np.argsort(first[1][first[0] > 0])
    rank = np.zeros(count, int)
    rank[1 + order] = 1 + np.arange(count - 1)
    nodes = rank[nodes]
    tokens, parent, depth = np.full((3, count), -1)
    tokens[nodes[:, 1:]], parent[nodes[:, 1:]], depth[nodes[:, 1:]] = words, nodes[:, :-1], np.arange(1, longest + 1)
    tokens[0], parent[0], depth[0] = -1, -1, 0
    return tokens, parent, depth, nodes


@dataclass(frozen=True)
class Lesson:
    """A context and all replies to it."""

    context: Any
    tree: Tree

    @property
    def tokens(self) -> np.ndarray:
        """What has to be read after the context."""
        return self.tree.tokens[1:]


def targets(choice: Choice, aim: Aim) -> tuple[np.ndarray, np.ndarray]:
    """Log-probabilities of the best policy for this context alone, p* ~ prior * exp(reward / charge), with
    either charge. A half that is left out has the target of the other one."""

    def best(charge: float) -> np.ndarray:
        value = np.log(choice.prior) + choice.rewards / charge
        return value - np.logaddexp.reduce(value)

    return best(aim.charge or aim.cover), best(aim.cover)


def choice_loss(logp: np.ndarray, choice: Choice, aim: Aim) -> tuple[float, np.ndarray]:
    """Loss of one choice, and its gradient with respect to `logp`, the log-probability of every reply.

    Two questions are asked at the same time, each with half the weight:

    KL(p || p*)  What earns most on average? Its gradient is the one of the expected reward. This is what
                 counts in the end, but alone it drops a reply that loses on average before the policy has
                 learned to see when it pays.
    KL(p* || p)  What would have been right here? With its own, higher charge `cover`. It never lets go of a
                 reply that is right somewhere, but alone it follows every accident of the future.

    With a teacher there are no accidents in the rewards, and the second question is enough. The first one would even
    be in the way: its gradient fades where p is small, so a policy that is sure of itself hardly changes its mind.
    """
    average, cover = targets(choice, aim)
    p, right, first = np.exp(logp), np.exp(cover), aim.first
    loss = first * (p * (logp - average)).sum() + (1 - first) * (right * (cover - logp)).sum()
    return float(loss), first * p * (logp - average + 1) - (1 - first) * right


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
    pulls = [np.zeros(len(split.options)) for split in tree.splits]
    for choice, routes, seen in zip(tree.choices, tree.routes, logp, strict=True):
        part, pull = choice_loss(seen, choice, aim)
        loss += part
        for route, g in zip(routes, pull, strict=True):
            for s, o in route:
                pulls[s][o] += g
    for split, own, pull in zip(tree.splits, among, pulls, strict=True):
        towards = np.zeros(len(logits(split.node)))
        towards[split.options] = pull - pull.sum() * np.exp(own)
        add(split.node, towards)
    return Learned(loss + lost, lost, logp, gradients)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()
