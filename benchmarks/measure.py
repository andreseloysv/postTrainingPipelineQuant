"""The measurements behind docs/design.md. No GPU, at most about a minute each. Only `reader` and `flatters` need two
or three minutes, `ways` five, `large` seven, `sizes` eleven and `lessons` twenty-five.

uv run python benchmarks/measure.py words     how few words a decision needs
uv run python benchmarks/measure.py baseline  how much of a reward is luck
uv run python benchmarks/measure.py looks     what trying often does to a naive test
uv run python benchmarks/measure.py coins     why five coins are not five observations
uv run python benchmarks/measure.py exam      how many windows an exam needs
uv run python benchmarks/measure.py leak      whether the test for looking ahead raises false alarms
uv run python benchmarks/measure.py credit    which strategies survive until windows can be told apart
uv run python benchmarks/measure.py guests    whether a strategy that died out comes back
uv run python benchmarks/measure.py signal    how clearly the answers of the language model say what is better
uv run python benchmarks/measure.py drift     what the charge for drifting does
uv run python benchmarks/measure.py ways      what it brings to grade every order instead of a few answers
uv run python benchmarks/measure.py fills     how many real orders show what the replay misses
uv run python benchmarks/measure.py large     what it costs to trust the replay when orders are large
uv run python benchmarks/measure.py flatters  how much a replay flatters in an exam, also after a correction
uv run python benchmarks/measure.py sizes     what a list with more sizes brings
uv run python benchmarks/measure.py lessons   what changes when a teacher has averaged before the lesson
uv run python benchmarks/measure.py reader    how much of what its words allow the language model earns
uv run python benchmarks/measure.py regrade   whether the current gate would decide the recorded exams differently
uv run python benchmarks/measure.py byhand    how long a rule written by hand keeps up with the language model
uv run python benchmarks/measure.py traps     whether the language model learned to see the traps
uv run python benchmarks/measure.py rule      whether its first order is complete, with and without the rule in context
"""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import reflexive.pipeline
from reader import Reader
from reflexive import configs
from reflexive.config import RL, Config, Eval, Market, load
from reflexive.env.harness import BadCall, Episode, Order, describe, parse
from reflexive.env.tasks import ArenaForge, Task
from reflexive.evals.evaluate import evaluate, grade, placebo, yardsticks
from reflexive.evals.gate import decide
from reflexive.evals.stats import deflated_sharpe, paired_gain, per_moment, sharpe
from reflexive.market.arena import REGIMES, MarketParams
from reflexive.market.execution import STRATEGIES
from reflexive.market.features import FEATURES, WORDS
from reflexive.market.real import RealForge
from reflexive.pipeline import Pipeline
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.gap import Gap
from reflexive.rl.grpo import advantages, drawn, luck_share, softmax
from reflexive.rl.orders import BOARD, order_list
from reflexive.rl.rollout import judge, run_episodes
from reflexive.rl.warmup import LOOKBACKS
from reflexive.server import PAGE
from reflexive.store import Store


def words() -> None:
    """Best order per cell, when each number is rounded to a few steps. Chosen on 6000 windows,
    scored on 3000 others."""
    config = Config(market=Market(futures=16))
    forge = ArenaForge(config, MarketParams())
    choose, test = forge.train(1, 6000), forge.train(2, 3000)
    grid = [Order(s, lb, size) for s, lb, size in product(range(3), LOOKBACKS, (0.5, 1.0))] + [Order(3, 24, 0.0)]
    chosen, scored = (grade(tasks, grid, config).rewards for tasks in (choose, test))
    print(f"one order for everything      {scored[chosen.mean(axis=1).argmax()].mean():+.3f}")

    columns = [FEATURES.index(name) for name in ("trend_96", "variance_ratio", "vol_ratio")]
    seen, asked = (np.abs(np.array([task.snapshot for task in tasks])[:, columns]) for tasks in (choose, test))
    for steps in (3, 5, 8):
        borders = np.quantile(seen, np.linspace(0, 1, steps + 1)[1:-1], axis=0)
        weights = steps ** np.arange(len(columns))
        cells, cell = ((x[:, None] > borders[None]).sum(axis=1) @ weights for x in (seen, asked))
        total = 0.0
        for c in np.unique(cell):
            known = cells == c
            best = chosen[:, known].mean(axis=1).argmax() if known.sum() >= 5 else chosen.mean(axis=1).argmax()
            total += scored[best, cell == c].sum()
        print(f"three numbers in {steps} steps      {total / len(test):+.3f}")

    state, asked_state = (np.array([task.regime for task in tasks]) for tasks in (choose, test))
    told = [scored[chosen[:, state == k].mean(axis=1).argmax(), asked_state == k].mean() for k in range(len(REGIMES))]
    print(f"told the hidden state         {np.mean(told):+.3f}")


def baseline() -> None:
    """Share of reward variance that comes with the window. Subtracting the group's mean removes it."""
    policy = LinearPolicy(0)
    cases = {
        "arena, one future per answer": (Config(market=Market(futures=1)), ArenaForge),
        "arena, 64 futures averaged": (Config(market=Market(futures=64)), ArenaForge),
        "real prices": (Config(market=Market(source="real", futures=1)), RealForge),
    }
    for name, (config, forge) in cases.items():
        tasks = forge(config, MarketParams() if forge is ArenaForge else 0).train(1, 400)
        groups = run_episodes(policy, tasks, 16, config, 1.0)
        # Only finished orders: a failure costs a fixed amount and has nothing to do with luck.
        rows = [[judge(e, config).reward for e in group if e.order is not None and e.order.strategy != 3] for group in groups]
        rewards = np.array([row[:4] for row in rows if len(row) >= 4])
        print(f"{name:32} {luck_share(rewards):.0%} of the variance is the window ({len(rewards)} windows)")


@cache
def _windows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """6000 windows of the arena, one of each state in every four. What the right order earns in each,
    what the three wrong strategies earn, and what the best fixed rule earns."""
    config = Config(market=Market(futures=16))
    forge = ArenaForge(config, MarketParams())
    test = forge.train(2, 6000)
    marks = yardsticks(forge.train(1, 3000), test, BOARD, config)
    earns = grade(test, [Order(s, 48, 0.5) for s in range(4)], config).rewards
    right = np.array([task.regime for task in test])
    wrong = np.stack([earns[(right + k) % 4, np.arange(len(test))] for k in (1, 2, 3)])
    return marks.best_rewards, wrong, marks.fixed_rewards


def _an_exam(rng: np.random.Generator, n: int) -> np.ndarray:
    """`n` different windows with equally many of each state, as in the real exam."""
    return (4 * rng.choice(1500, n // 4, replace=False)[:, None] + np.arange(4)).ravel()


def _policy(rng: np.random.Generator, windows: np.ndarray, right: float) -> np.ndarray:
    """What a policy earns that picks the right order in this share of the windows."""
    best, wrong, _ = _windows()
    n = len(windows)
    return np.where(rng.random(n) < right, best[windows], wrong[rng.integers(0, 3, n), windows])


def _no_better(job: tuple[float, int], runs: int = 50, n: int = 192) -> np.ndarray:
    """Runs with 12 looks at one exam, for policies exactly as good as the fixed rule. In how many is one
    promoted, without and with a charge for every look? `kept` decisions stay the same between looks."""
    kept, seed = job
    best, wrong, fixed = _windows()
    right = (fixed.mean() - wrong.mean()) / (best.mean() - wrong.mean())
    rng, promoted = np.random.default_rng(seed), np.zeros(2)
    for _ in range(runs):
        exam = _an_exam(rng, n)
        rewards, passed = _policy(rng, exam, right), np.zeros(2, bool)
        for look in range(1, 13):
            rewards = np.where(rng.random(n) < kept, rewards, _policy(rng, exam, right))
            if deflated_sharpe(rewards, look) >= 0.95:
                passed |= [paired_gain(rewards, fixed[exam], np.arange(n), charge)[1] > 0 for charge in (1, look)]
        promoted += passed
    return promoted / runs


def looks(draws: int = 2000, length: int = 96) -> None:
    """Checkpoints without any skill: how often does the best of them look skilled? And how often is a
    policy promoted that is no better than the fixed rule?"""
    rng = np.random.default_rng(0)
    for tries in (1, 5, 20, 50):
        best = [max((rng.standard_t(5, length) for _ in range(tries)), key=sharpe) for _ in range(draws)]
        naive = np.mean([deflated_sharpe(x, 1) > 0.95 for x in best])
        counted = np.mean([deflated_sharpe(x, tries) > 0.95 for x in best])
        print(f"best of {tries:2} looks: called skilled {naive:.0%} naively, {counted:.1%} with every look counted")
    changes = (0.0, 0.9)
    with Pool(4) as pool:
        rows = pool.map(_no_better, list(product(changes, range(8))), chunksize=1)
    for i, kept in enumerate(changes):
        naive, charged = np.mean(rows[8 * i : 8 * (i + 1)], axis=0)
        print(
            f"no better than the fixed rule, 12 looks, {1 - kept:.0%} of the decisions change in between: "
            f"promoted in {naive:.0%} of the runs naively, {charged:.0%} with every look charged"
        )


def coins(draws: int = 400) -> None:
    """One order on five coins at the same hours. Its results move together, also when it has no skill."""
    config = Config(market=Market(source="real", futures=1))
    forge = RealForge(config, 0)
    tasks = forge.held_out(450)
    hours = np.array([task.cluster for task in tasks])
    rewards = grade(tasks, [Order(0, 48, 1.0)], config).rewards[0]
    table = rewards.reshape(-1, len(forge.history.symbols)).T  # the coins of one hour are neighbours
    pairs = np.corrcoef(table)[np.triu_indices(len(table), 1)]
    print(f"momentum on five coins at the same hour: average correlation {pairs.mean():.2f}")

    # The same dependence without any skill: whole hours get a random sign.
    rng = np.random.default_rng(0)
    order = np.unique(hours, return_inverse=True)[1]
    alone = grouped = 0
    for _ in range(draws):
        x = (rewards - rewards.mean()) * rng.choice([-1.0, 1.0], order.max() + 1)[order]
        alone += deflated_sharpe(x, 1) > 0.95
        grouped += deflated_sharpe(per_moment(x, hours), 1) > 0.95
    print(f"no skill, called skilled: {alone / draws:.0%} if every coin counts, {grouped / draws:.0%} if every hour counts once")


def exam(draws: int = 500) -> None:
    """A policy that picks the right order in some windows and a wrong strategy in the others. If it is
    better than the fixed rule on average, how often do the statistical checks of the gate see that at
    their third look?"""
    *_, fixed = _windows()
    rng, everything, sizes = np.random.default_rng(0), np.arange(len(fixed)), (48, 96, 192, 384)
    print("right strategy in      true gain" + "".join(f"{n:>5} windows" for n in sizes))
    for right in (0.6, 0.7, 0.8):
        rewards = _policy(rng, everything, right)
        seen = []
        for n in sizes:
            passed = 0
            for _ in range(draws):
                i = _an_exam(rng, n)
                _, lower = paired_gain(rewards[i], fixed[i], i, 3)
                passed += lower > 0 and deflated_sharpe(rewards[i], 3) >= 0.95
            seen.append(passed / draws)
        print(f"{right:.0%} of the windows{(rewards - fixed).mean():>+14.3f}" + "".join(f"{x:>13.0%}" for x in seen))


def _placebo(job: tuple[int, int]) -> tuple[int, list[float]]:
    strategy, seed = job
    tasks = ArenaForge(Config(seed=seed, market=Market(futures=16)), MarketParams()).held_out(192)
    episodes = [Episode(task, 0, 1, order=Order(strategy, 24, 1.0)) for task in tasks]
    return strategy, [placebo(episodes, draw) for draw in range(12)]


def leak() -> None:
    """The placebo score of rules that cannot see the future. It should have mean 0 and spread 1."""
    with Pool(4) as pool:
        rows = pool.map(_placebo, list(product(range(3), range(40))), chunksize=4)
    for strategy in range(3):
        z = np.concatenate([scores for s, scores in rows if s == strategy])
        print(f"{STRATEGIES[strategy]:10} mean {z.mean():+.2f}  spread {z.std():.2f}  beyond 3: {np.mean(np.abs(z) > 3):.1%} of {len(z)}")


@cache
def _earned() -> tuple[np.ndarray, list[Task]]:
    """[strategies, their settings, windows]: what every order earns in 800 windows of the arena."""
    config = Config(market=Market(futures=64))
    tasks = ArenaForge(config, MarketParams()).train(1, 800)
    grid = [Order(s, lb, size) for s, lb, size in product(range(4), LOOKBACKS, BOARD.sizes)]
    return grade(tasks, grid, config).rewards.reshape(4, -1, len(tasks)), tasks


def credit(weight: float = 0.1) -> None:
    """Where a policy settles that cannot tell windows apart yet. A language model starts out like that."""
    each, tasks = _earned()
    earns = each.mean(axis=1)

    def settled(value: np.ndarray) -> np.ndarray:
        p = np.exp((value - value.max(axis=0)) / weight)
        return p / p.sum(axis=0)

    rows = {
        "earns on average": (earns.mean(axis=1), "+.2f"),
        "share, credit by average": (settled(earns.mean(axis=1)), ".1%"),
        "share, credit by softmax": (settled(earns).mean(axis=1), ".1%"),
    }
    print(" " * 26 + "".join(f"{name:>11}" for name in STRATEGIES))
    for name, (values, style) in rows.items():
        print(f"{name:26}" + "".join(f"{format(v, style):>11}" for v in values))
    for k, state in enumerate(REGIMES):
        best = each[:, :, [task.regime == k for task in tasks]].mean(axis=2).max(axis=1)
        print(f"{'its best order, ' + state:26}" + "".join(f"{v:>+11.2f}" for v in best))


def _blind(job: tuple[int, bool, int], steps: int = 1500, weight: float = 0.1, answers: int = 6) -> np.ndarray:
    """A policy that cannot tell windows apart learns to pick a strategy, from 12 windows per step like the
    language model. `guests` answers to each window come from the warm start, which picks at random. In the
    end the shares of the four strategies, averaged over the last 500 steps."""
    guests, extinct, seed = job
    rng, rewards = np.random.default_rng(seed), _earned()[0].mean(axis=1)
    z = np.log([1e-6, 1e-6, 0.5, 0.5]) if extinct else np.zeros(4)
    shares = np.zeros((steps, 4))
    for step in range(steps):
        p = shares[step] = softmax(z[None])[0]
        windows = rng.integers(0, rewards.shape[1], (12, 1))
        picks = np.hstack([rng.choice(4, (12, answers - guests), p=p), rng.integers(0, 4, (12, guests))])
        drift = np.log(p[picks] / 0.25)
        mixed = drawn(drift, guests)
        credit = advantages(rewards[picks, windows] - weight * mixed, "softmax", weight, drift - mixed)
        z += 0.3 * np.array([(credit * ((picks == k) - p[k])).mean() for k in range(4)])
    return shares[-500:].mean(axis=0)


def guests(seeds: int = 8) -> None:
    """Momentum and reversion have died out. Do they come back, and does the policy settle where it does from
    an even start?"""
    jobs = [(*case, seed) for case in ((0, False), (0, True), (1, False), (1, True)) for seed in range(seeds)]
    with Pool(4) as pool:
        rows = np.array(pool.map(_blind, jobs)).reshape(4, seeds, 4).mean(axis=1)
    print(" " * 58 + "".join(f"{name:>11}" for name in STRATEGIES))
    names = ("policy writes all 6 answers, even start", "policy writes all 6 answers, two died out",
             "warm start writes 1 of the 6, even start", "warm start writes 1 of the 6, two died out")  # fmt: skip
    for name, shares in zip(names, rows, strict=True):
        print(f"{name:58}" + "".join(f"{share:>11.1%}" for share in shares))


def _recorded(names: str) -> Iterator[tuple[str, list[dict]]]:
    for file in sorted((PAGE / "recorded").glob(f"{names}.json.gz")):
        yield file.name.removesuffix(".json.gz"), json.loads(gzip.decompress(file.read_bytes()))["events"]


def signal() -> None:
    """Every answer of the recorded language model, credited in two ways. How many standard errors lie
    between the right strategy and the others, and between the best and the worst lookback for it? Which
    lookback is the best comes from the market itself, not from these answers."""
    rows = []
    for _, events in _recorded("qwen*"):
        for event in events:
            if event["type"] == "tasks":
                states = [REGIMES.index(task["regime"]) for task in event["tasks"]]
            if event["type"] == "episodes":
                groups = [[answer for answer in group["samples"] if not answer.get("guest")] for group in event["groups"]]
                value = np.array([[answer["reward"] - answer["penalty"] for answer in group] for group in groups])
                usual, softmax = advantages(value, "centered"), advantages(value, "softmax", 0.1)
                rows += [
                    (states[i], STRATEGIES.index(order["strategy"]), order["lookback"], usual[i, j], softmax[i, j])
                    for i, group in enumerate(groups)
                    for j, answer in enumerate(group)
                    if (order := answer["order"])
                ]
    state, strategy, lookback, *credits = np.array(rows).T

    def compare(name: str, good: np.ndarray, bad: np.ndarray) -> None:
        errors = [np.sqrt(c[good].var() / good.sum() + c[bad].var() / bad.sum()) for c in credits]
        apart = [(c[good].mean() - c[bad].mean()) / error for c, error in zip(credits, errors, strict=True)]
        print(f"{name:44}" + "".join(f"{z:>9.1f}" for z in apart) + f"{good.sum() + bad.sum():>10}")

    config = Config(market=Market(futures=16))
    tasks = ArenaForge(config, MarketParams()).train(1, 2000)
    print(f"{'standard errors apart':44}{'usual':>9}{'softmax':>9}{'answers':>10}")
    for k, right in enumerate(STRATEGIES):  # the regimes are in the order of their right strategies
        here, mine = state == k, (state == k) & (strategy == k)
        compare(f"{REGIMES[k]}: {right}, not another strategy", mine, here & ~mine)
        if right != "flat":
            earns = grade([t for t in tasks if t.regime == k], [Order(k, lb, 0.5) for lb in LOOKBACKS], config).rewards
            best, worst = (LOOKBACKS[pick(earns.mean(axis=1))] for pick in (np.argmax, np.argmin))
            compare(f"{REGIMES[k]}: {right} over {best} bars, not {worst}", mine & (lookback == best), mine & (lookback == worst))


def _league(job: tuple[float, int]) -> tuple[float, int, float, float, float]:
    weight, seed = job
    config = Config(
        seed=seed, steps=300, rl=RL(lr=0.04, tasks=8, kl_weight=weight), eval=Eval(every=20)
    )
    store = Store(":memory:")
    pipeline = Pipeline(config, store, Path(tempfile.mkdtemp()))
    pipeline.run()
    events = store.events(pipeline.run_id)
    league = [event for event in events if event["type"] == "league"]
    entropy = [event["entropy"] for event in events if event["type"] == "train"][-1]
    last = league[-1] if league else {"current": float("nan"), "frozen": float("nan")}
    return weight, len(league), last["current"], last["frozen"], entropy


def drift(seeds: int = 3) -> None:
    """The fast policy, 300 steps, by the size of the charge for drifting from the warm start."""
    weights = (0.0, 0.02, 0.05, 0.1)
    with Pool(4) as pool:
        rows = pool.map(_league, list(product(weights, range(1, seeds + 1))), chunksize=1)
    print("charge  promotions  learning  frozen  entropy   (means over seeds, last generation)")
    for weight in weights:
        _, promoted, current, frozen, entropy = np.nanmean([row for row in rows if row[0] == weight], axis=0)
        print(f"{weight:<6}  {promoted:<10.1f}  {current:+.3f}    {frozen:+.3f}  {entropy:.2f}")


WAYS = {
    "six answers": ("laptop", {}),
    "every order, fixed charges": ("orders", {"relative": False, "kl_weight": 0.1, "cover": 0.3}),
    "every order, charges follow the market": ("orders", {}),
}


def _way(job: tuple[str, int]) -> tuple[str, float, float, float, float, float]:
    """The whole loop with the settings of the language model, but with the fast policy and its learning rate."""
    way, seed = job
    name, changes = WAYS[way]
    settings = load(configs.find(name))
    settings = replace(settings, backend="linear", seed=seed, rl=replace(settings.rl, lr=0.04, settle=1.0, **changes))
    store = Store(":memory:")
    pipeline = Pipeline(settings, store, Path(tempfile.mkdtemp()))
    pipeline.run()
    events = store.events(pipeline.run_id)
    markets = {event["generation"]: event for event in events if event["type"] == "market"}
    exams = [event for event in events if event["type"] == "eval" and event["step"] and event["generation"] in markets]
    earned = [exam["score"] / markets[exam["generation"]]["oracle"] for exam in exams if exam["label"] == "checkpoint"]
    windows = markets[exams[-1]["generation"]]["windows"]
    out, trap = np.array(exams[-1]["choices"]) == STRATEGIES.index("flat"), np.array(windows["trap"])
    real = (np.array(windows["regime"]) != REGIMES.index("noise")) & ~trap
    return way, max(markets), np.mean(earned), np.mean(earned[-3:]), out[trap].mean(), 1 - out[real].mean()


def ways(seeds: int = 8) -> None:
    """The fast policy, 360 steps, taught in three ways: with six answers per window that it writes itself, and with
    the rewards of every order on the list."""
    with Pool(4) as pool:
        rows = pool.map(_way, list(product(WAYS, range(1, seeds + 1))), chunksize=1)
    print(f"{'':40}{'promotions':>10}{'share of the best possible':>28}{'last three exams':>18}{'out of traps':>14}{'trades setups':>15}")
    for way in WAYS:
        own = np.array([row[1:] for row in rows if row[0] == way], float)
        (promoted, share, late, traps, trades), error = np.nanmean(own, axis=0), own[:, 1].std(ddof=1) / seeds**0.5
        print(f"{way:40}{promoted:>10.1f}{share:>21.2f} ± {error:.2f}{late:>18.2f}{traps:>14.0%}{trades:>15.0%}")


def fills(draws: int = 40, most: int = 6000) -> None:
    """Orders of an undecided policy are really placed, one per window. How far is the missing cost that they teach from
    the true one? The average over all orders of the board, in shares of what is missing."""
    settings, listed, rng = load(configs.find("fills")), order_list(0.05), np.random.default_rng(0)
    forge = ArenaForge(replace(settings, market=replace(settings.market, futures=16)), MarketParams())
    sample = forge.train(0, 320)
    shown, real = (grade(sample, BOARD.orders, settings, costs) for costs in (None, forge.costs))
    missing = (shown.rewards - real.rewards).mean(axis=1)
    tasks = forge.train(1, most)
    orders = [listed.orders[k] for k in rng.choice(len(listed), most, p=listed.prior)]
    earned = forge.place(tasks, orders, rng)
    market = settings.market
    print(f"missing on average {missing.mean():.3f}, impact {market.impact}, noise of a fill {market.fill_noise}")
    for n in (18, 36, 90, 180, 360, 720, 1440):
        wrong = []
        for _ in range(draws):
            gap, some = Gap(), rng.choice(most, n, replace=False)
            gap.learn([tasks[i] for i in some], [orders[i] for i in some], earned[some])
            wrong.append(np.abs(gap.missing(BOARD.orders, shown.trades).mean(axis=1) - missing).mean())
        print(f"after {n:5d} real orders wrong by {np.mean(wrong) / missing.mean():.0%}")


class _Informed(ArenaForge):
    """Its replay knows the real costs."""

    def train(self, step: int, n: int, futures: int | None = None) -> list[Task]:
        return [replace(task, costs=self.costs) for task in super().train(step, n, futures)]


TRUST, LEARN, KNOW = "trusts the replay", "learns the gap", "knows the real costs"
# As after two promotions: weaker edges, and a quarter of the setups are traps.
HARDER = MarketParams(edges=(0.21, 0.24, 0.78), traps=(0.25, 0.25, 0.25), generation=50)


def _one_market(
    way: str, impact: float, step: float, params: MarketParams, seed: int, windows: int = 1600
) -> tuple[Pipeline, list[Task]]:
    """The fast policy, ready to learn in a market that never changes, and an exam with the real costs."""
    settings = load(configs.find("fills"))
    rl = replace(settings.rl, lr=0.04, settle=1.0, size_step=step, learn_gap=way == LEARN)
    market, small = replace(settings.market, impact=impact), replace(settings.eval, tasks=48, futures=4)
    settings = replace(settings, backend="linear", seed=seed, market=market, rl=rl, eval=small)
    forge, pipeline = ArenaForge, Pipeline(settings, Store(":memory:"), Path(tempfile.mkdtemp()))
    pipeline.base = pipeline.params = params
    reflexive.pipeline.ArenaForge = _Informed if way == KNOW else forge
    pipeline._prepare()
    reflexive.pipeline.ArenaForge = forge
    return pipeline, forge(replace(settings, eval=replace(small, futures=16)), params).held_out(windows)


def _learning(job: tuple, steps: int = 120) -> list[float]:
    """What it earns after a third of the steps, after two thirds and at the end."""
    (pipeline, exam), earned = _one_market(*job), []
    for pipeline.step in range(1, steps + 1):
        pipeline._train_step()
        if pipeline.step % (steps // 3) == 0:
            with pipeline._acting_as(pipeline._average):
                earned.append(evaluate(pipeline.policy, exam, pipeline.config).score)
    return earned


def _show_markets(jobs: list[tuple], names: list[str], seeds: int) -> None:
    every = [(*job, seed) for job in jobs for seed in range(1, seeds + 1)]
    with Pool(4) as pool:
        earned = np.array(pool.map(_learning, every, chunksize=1))
    for name, own in zip(names, earned.reshape(len(jobs), seeds, 3), strict=True):
        error = own.std(axis=0, ddof=1) / seeds**0.5
        print(f"{name:54}" + "".join(f"{a:>+10.3f} ± {e:.3f}" for a, e in zip(own.mean(axis=0), error, strict=True)))


def large(seeds: int = 8) -> None:
    """The larger an order is next to the market, the more is missing in the replay."""
    print(f"{'impact, share of the volume of a bar':54}{'40 steps':>18}{'80 steps':>18}{'120 steps':>18}")
    cases = list(product((0.3, 0.6, 1.0), (TRUST, LEARN, KNOW)))
    names = [f"{impact}, {impact**2:.0%}: {way}" for impact, way in cases]
    _show_markets([(way, impact, 0.25, MarketParams()) for impact, way in cases], names, seeds)


def sizes(seeds: int = 8) -> None:
    """49 orders against 241 with sizes in steps of 0.05. Both learn the gap."""
    print(f"{'market, impact, orders':54}{'40 steps':>18}{'80 steps':>18}{'120 steps':>18}")
    markets = {"first": MarketParams(), "harder": HARDER}
    cases = list(product(markets, (0.3, 0.6), (0.25, 0.05)))
    names = [f"{market}, {impact}, {len(order_list(step))} orders" for market, impact, step in cases]
    _show_markets([(LEARN, impact, step, markets[market]) for market, impact, step in cases], names, seeds)


def _judged(job: tuple, steps: int = 80) -> tuple[float, float, float]:
    """The same answers in three exams: with the real costs, in a replay, and in a replay with the learned gap."""
    pipeline, exam = _one_market(*job)
    for pipeline.step in range(1, steps + 1):
        pipeline._train_step()
    with pipeline._acting_as(pipeline._average):
        report = evaluate(pipeline.policy, exam, pipeline.config)
    out, listed = len(BOARD) - 1, {order: k for k, order in enumerate(BOARD.orders)}
    answers = [listed.get(episode.order, out) for episode in report.episodes], np.arange(len(exam))
    real, replay = (grade(exam, BOARD.orders, pipeline.config, costs) for costs in (None, exam[0].costs.replayed()))
    corrected = replay.rewards - pipeline.gap.missing(BOARD.orders, replay.trades)
    return tuple(rewards[answers].mean() for rewards in (real.rewards, replay.rewards, corrected))


def flatters(seeds: int = 8) -> None:
    """At an exchange an exam is a replay, too. How much does it promise, and what is left after the learned gap?"""
    impacts = (0.3, 0.6, 1.0)
    jobs = [(LEARN, impact, 0.25, MarketParams(), seed) for impact in impacts for seed in range(1, seeds + 1)]
    with Pool(4) as pool:
        exams = np.array(pool.map(_judged, jobs, chunksize=1)).reshape(len(impacts), seeds, 3)
    print(f"{'impact':10}{'real costs':>14}{'replay':>14}{'corrected':>14}{'corrected - real, largest of the seeds':>42}")
    for impact, exam in zip(impacts, exams, strict=True):
        off = np.abs(exam[:, 2] - exam[:, 0]).max()
        print(f"{impact:<10}" + "".join(f"{x:>+14.3f}" for x in exam.mean(axis=0)) + f"{off:>42.3f}")


LESSONS = {
    "the results of every window": ("fills", {}),
    "a teacher, charges as before": ("fills", {"teacher": 48_000}),
    "a teacher, copied": ("teacher", {}),
    "a teacher, copied, starting again": ("restart", {}),
    "the same, every batch learned twice": ("twice", {}),
}


def _lesson(job: tuple[str, str, int], stay: int = 40, windows: int = 1600) -> list[tuple[float, ...]]:
    """A stand-in as slow as the language model learns for 40 steps in every market of a recorded run, always at the same
    rate. At the end of each: what it earns, what the best orders of its teacher earn, and in which share of the traps
    and of the real setups it stays out."""
    lesson, run, seed = job
    name, changes = LESSONS[lesson]
    settings = load(configs.find(name))
    settings = replace(
        settings,
        backend="linear",
        seed=seed,
        rl=replace(settings.rl, lr=0.02, settle=1.0, **changes),
        eval=replace(settings.eval, tasks=windows),
    )
    markets = [event for _, events in _recorded(run) for event in events if event["type"] == "market"]
    reflexive.pipeline.make_policy = lambda config: Reader(config.seed, config.rl.size_step)
    pipeline = Pipeline(settings, Store(":memory:"), Path(tempfile.mkdtemp()))
    pipeline._prepare()
    out = []
    for market in markets:
        if market["generation"]:
            pipeline.params = MarketParams(tuple(market["edges"]), tuple(market["traps"]), generation=market["generation"])
            pipeline._averaged = 0
            pipeline._open_market()
            if settings.rl.restart:
                pipeline._restart()
        for _ in range(stay):
            pipeline.step += 1
            pipeline._train_step()
        with pipeline._acting_as(pipeline._average):
            report = evaluate(pipeline.policy, pipeline.held_out, pipeline.config)
        flat = np.array(report.choices) == STRATEGIES.index("flat")
        trap = np.array([task.trap for task in pipeline.held_out])
        real = ~trap & np.array([task.regime != "noise" for task in pipeline.held_out])
        avoided = flat[trap].mean() if trap.any() else np.nan
        out.append((report.score, pipeline._taught().get("within_reach", np.nan), avoided, flat[real].mean()))
    return out


def lessons(seeds: int = 4) -> None:
    """The same stand-in, the same markets and exams, five ways to teach it. The shares are of what the best orders of
    the teacher earn in the exam at the end of each market. The last two columns belong to the last of them."""
    runs, copied = ("gap-seed-12", "gap-seed-11"), "a teacher, copied"
    jobs = list(product(LESSONS, runs, range(1, seeds + 1)))
    with Pool(4) as pool:
        exams = dict(zip(jobs, map(np.array, pool.imap(_lesson, jobs, chunksize=1)), strict=True))
    for run in runs:
        print(f"\n{f'40 steps in every market of {run}':44}{'share of the best orders':38}{'on average':>12}{'out of traps':>14}{'trades setups':>15}")
        for lesson in LESSONS:
            own, table = (np.array([exams[way, run, seed] for seed in range(1, seeds + 1)]) for way in (lesson, copied))
            share, (*_, avoided, left) = own[:, :, 0] / table[:, :, 1], own[:, -1].mean(axis=0)
            each, error = "".join(f"{x:<7.0%}" for x in share.mean(axis=0)), share.mean(axis=1).std(ddof=1) / seeds**0.5
            print(f"{lesson:44}{each:38}{f'{share.mean():.0%} ± {error:.1%}':>12}{avoided:>14.0%}{1 - left:>15.0%}")


def _reader(job: tuple[str, dict, dict], windows: int = 48_000, part: int = 2_000) -> float:
    """What a table earns in an exam that holds the best order for every combination of words. It learns from windows
    of its own, with every order graded."""
    _, settings, market = job
    size, futures = settings["eval"]["tasks"], settings["eval"]["futures"]
    hidden = Market(futures=4, impact=settings["market"].get("impact", 0.0))
    config = Config(seed=settings["seed"], market=hidden, eval=Eval(tasks=size, futures=futures))
    params = MarketParams(tuple(market["edges"]), tuple(market["traps"]), generation=market["generation"])
    forge, phrases = ArenaForge(config, params), tuple(WORDS.values())
    shape = [len(known) for known in phrases]

    def cells(tasks: list[Task]) -> np.ndarray:
        places = np.array([[known.index(word) for known, word in zip(phrases, task.words, strict=True)] for task in tasks])
        return np.ravel_multi_index(tuple(places.T), shape)

    total, count = np.zeros((np.prod(shape), len(BOARD))), np.zeros((np.prod(shape), 1))
    for k in range(windows // part):
        tasks = forge.train(k + 1, part)
        cell = cells(tasks)
        np.add.at(total, cell, grade(tasks, BOARD.orders, config, forge.costs).rewards.T)
        np.add.at(count, cell, 1)
    # Where few windows have the same words, the average over all of them counts, too.
    best = ((total + 8 * total.sum(axis=0) / count.sum()) / (count + 8)).argmax(axis=1)
    exam = forge.held_out(size)
    return float(grade(exam, BOARD.orders, config).rewards[best[cells(exam)], np.arange(size)].mean())


def reader() -> None:
    """The snapshot does not say everything, so nobody can earn the best possible. How close does the language model
    come to a table that knows the best order for all 625 combinations of words? Its last exam in every market."""
    jobs, model = [], {}
    for name, events in _recorded("qwen*"):
        settings = next(event["config"] for event in events if event["type"] == "started")
        jobs += [(name, settings, event) for event in events if event["type"] == "market"]
        model |= {(name, event["generation"]): event["score"] for event in events if event["type"] == "eval"}
    with Pool(4) as pool:
        tables = pool.map(_reader, jobs, chunksize=1)
    print(f"{'':24}{'market':>8}{'best possible':>15}{'table':>9}{'model':>9}{'share of the table':>20}")
    for (name, _, market), table in zip(jobs, tables, strict=True):
        earns = model[name, market["generation"]]
        print(f"{name:24}{market['generation']:>8}{market['oracle']:>+15.3f}{table:>+9.3f}{earns:>+9.3f}{earns / table:>20.0%}")


def regrade() -> None:
    """Some recordings are older than some rules of the gate. The rewards of every exam are recorded, so the
    current gate can judge them again. The drift is the one from the recording."""
    for name, events in _recorded("*"):
        passed = []
        for event in events:
            if event["type"] == "market":
                windows = event["windows"]
                # "BTC, 01 Jun 2025 00:00 UTC": coins of the same hour are one observation
                moments = np.array([label.partition(", ")[2] or str(i) for i, label in enumerate(windows["label"])])
            elif event["type"] == "eval" and event["label"] == "checkpoint":
                exam = event
            elif event["type"] == "eval":
                champion = np.array(event["rewards"])
            elif event["type"] == "gate":
                recorded = {check["name"]: check["value"] for check in event["checks"]}
                report = SimpleNamespace(
                    rewards=np.array(exam["rewards"]),
                    clusters=moments,
                    placebo_z=recorded["cannot see the future"],
                    finished=exam["finished"],
                    finished_compacted=exam["finished_compacted"],
                )
                drifted = recorded["still speaks the same language"]
                again = decide(report, champion, np.array(windows["fixed"]), exam["looks"], drifted, Eval())
                passed.append((event["passed"], again.passed))
        then, now = np.sum(passed, axis=0)
        changed = sum(a != b for a, b in passed)
        print(f"{name:20}{len(passed)} exams, {then} promoted then, {now} by the current gate, {changed} decisions differ")


def _by_hand(window: Task, updated: bool = False) -> Order:
    """Trade what the words of the snapshot point at: everything where they are strong, else a quarter.
    `updated` is what a person can add who has understood the traps: stay out at low volume, and bet half."""
    text = describe(window)
    if not (updated and "low volume" in text):
        for sign, strong, strategy, lookback in (
            ("quiet", "very quiet", "breakout", 48),
            ("moves revert", "moves revert strongly", "reversion", 96),
            ("strong trend", "very strong trend", "momentum", 96),
        ):
            if sign in text:
                size = 1.0 if strong in text else 0.25
                return Order(STRATEGIES.index(strategy), lookback, size / 2 if updated else size)
    return Order(STRATEGIES.index("flat"), 24, 0.0)


def by_hand(events: list[dict]) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """What both rules earn on the windows of a run's exams, for each of its markets."""
    settings = next(event["config"] for event in events if event["type"] == "started")
    size, futures = settings["eval"]["tasks"], settings["eval"]["futures"]
    hidden = Market(impact=settings["market"].get("impact", 0.0))
    config = Config(seed=settings["seed"], market=hidden, eval=Eval(tasks=size, futures=futures))
    markets = [MarketParams()] + [
        MarketParams(tuple(event["edges_after"]), tuple(event["traps_after"]), generation=event["generation"])
        for event in events
        if event["type"] == "promoted"
    ]
    for market in markets:
        windows = ArenaForge(config, market).held_out(size)
        plain, updated = (
            np.array([judge(Episode(w, 0, 1, order=_by_hand(w, more)), config).reward for w in windows])
            for more in (False, True)
        )
        yield market.generation, plain, updated


def byhand() -> None:
    """Rules that a person can write after reading the instructions, in every market that the recorded language
    model traded. The model is measured at its last exam there."""
    print(f"{'':20}{'market':>8}{'by hand':>10}{'error':>8}{'updated':>10}{'model':>9}{'fixed':>9}{'best':>9}")
    for name, events in _recorded("qwen*"):
        model = {event["generation"]: np.mean(event["rewards"]) for event in events if event["type"] == "eval"}
        markets = (event for event in events if event["type"] == "market")
        for (k, plain, updated), marks in zip(by_hand(events), markets, strict=True):
            print(f"{name:20}{k:>8}{plain.mean():>+10.3f}{plain.std() / len(plain)**0.5:>8.3f}{updated.mean():>+10.3f}"
                  f"{model[k]:>+9.3f}{marks['fixed']:>+9.3f}{marks['oracle']:>+9.3f}")  # fmt: skip


def traps() -> None:
    """After the first promotion some setups are traps, and only fading volume gives them away. Nothing tells the
    model so. In which share of the traps does it stay out, and in which share of the real setups?"""
    print(f"{'':20}{'step':>6}{'market':>8}{'traps':>8}{'stays out of traps':>21}{'of real setups':>17}")
    for name, events in _recorded("qwen*"):
        for event in events:
            if event["type"] == "market":
                windows = event["windows"]
                trap = np.array(windows["trap"], bool)
                real = ~trap & (np.array(windows["regime"]) < len(REGIMES) - 1)  # the last state has no setup
            elif event["type"] == "eval" and trap.any():
                out = np.array(event["choices"]) == STRATEGIES.index("flat")
                print(f"{name:20}{event['step']:>6}{event['generation']:>8}{trap.sum():>8}{out[trap].mean():>21.0%}"
                      f"{out[real].mean():>17.0%}  {event['label']}")  # fmt: skip


def _first_order_is_done(answer: dict) -> bool:
    for turn in answer["turns"]:
        try:
            call = parse(turn["text"])
        except BadCall:
            continue
        if call.tool == "order":
            return call.is_done
    return False


def rule() -> None:
    """An order without `is_done` is answered with "order staged, not finished", so a second turn can save it. This
    counts the first order alone, before anything can remind the model. Sampled answers of the training."""
    print(f"{'':20}{'steps':>10}{'rule in context':>17}{'rule lost':>11}   answers whose first order is complete")
    for name, events in _recorded("qwen*"):
        first = {}
        for event in events:
            if event["type"] == "tasks":
                lost = [task["compacted"] for task in event["tasks"]]
            if event["type"] == "episodes":
                for was_lost, group in zip(lost, event["groups"], strict=True):
                    own = [_first_order_is_done(answer) for answer in group["samples"] if not answer.get("guest")]
                    first.setdefault((event["step"] - 1) // 40, ([], []))[was_lost].extend(own)
        for block, (given, lost) in first.items():
            steps = f"{block * 40 + 1}-{block * 40 + 40}"
            print(f"{name:20}{steps:>10}{np.mean(given):>17.1%}{np.mean(lost):>11.1%}")


if __name__ == "__main__":
    learning = (credit, guests, signal, drift, ways, fills, large, flatters, sizes, lessons, reader)
    everything = (words, baseline, looks, coins, exam, leak, *learning, regrade, byhand, traps, rule)
    measurements = {f.__name__: f for f in everything}
    if len(sys.argv) != 2 or sys.argv[1] not in measurements:
        sys.exit(__doc__)
    measurements[sys.argv[1]]()
