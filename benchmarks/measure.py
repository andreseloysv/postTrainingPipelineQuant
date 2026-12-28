"""The measurements behind docs/design.md. No GPU, at most about a minute each.

uv run python benchmarks/measure.py words     how few words a decision needs
uv run python benchmarks/measure.py baseline  how much of a reward is luck
uv run python benchmarks/measure.py looks     what trying often does to a naive test
uv run python benchmarks/measure.py coins     why five coins are not five observations
uv run python benchmarks/measure.py exam      how many windows an exam needs
uv run python benchmarks/measure.py leak      whether the test for looking ahead raises false alarms
uv run python benchmarks/measure.py credit    which strategies survive until windows can be told apart
uv run python benchmarks/measure.py signal    how clearly the answers of the language model say what is better
uv run python benchmarks/measure.py drift     what the charge for drifting does
uv run python benchmarks/measure.py regrade   whether the current gate would decide the recorded exams differently
"""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
from collections.abc import Iterator
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reflexive.config import RL, Config, Eval, Market
from reflexive.env.harness import Episode, Order
from reflexive.env.tasks import ArenaForge
from reflexive.evals.evaluate import order_rewards, placebo, yardsticks
from reflexive.evals.gate import decide
from reflexive.evals.stats import deflated_sharpe, paired_gain, per_moment, sharpe
from reflexive.market.arena import REGIMES, MarketParams
from reflexive.market.execution import STRATEGIES
from reflexive.market.features import FEATURES
from reflexive.market.real import RealForge
from reflexive.pipeline import Pipeline
from reflexive.policy.linear import LinearPolicy
from reflexive.rl.grpo import advantages, luck_share
from reflexive.rl.rollout import judge, run_episodes
from reflexive.rl.warmup import LOOKBACKS, SIZES
from reflexive.server import PAGE
from reflexive.store import Store


def words() -> None:
    """Best order per cell, when each number is rounded to a few steps. Chosen on 6000 windows,
    scored on 3000 others."""
    config = Config(market=Market(futures=16))
    forge = ArenaForge(config, MarketParams())
    choose, test = forge.train(1, 6000), forge.train(2, 3000)
    grid = [Order(s, lb, size) for s, lb, size in product(range(3), LOOKBACKS, (0.5, 1.0))] + [Order(3, 24, 0.0)]
    chosen, scored = order_rewards(choose, grid, config), order_rewards(test, grid, config)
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
    marks = yardsticks(forge.train(1, 3000), test, config)
    earns = order_rewards(test, [Order(s, 48, 0.5) for s in range(4)], config)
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
    rewards = order_rewards(tasks, [Order(0, 48, 1.0)], config)[0]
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


def credit(weight: float = 0.1) -> None:
    """Where a policy settles that cannot tell windows apart yet. A language model starts out like that."""
    config = Config(market=Market(futures=64))
    tasks = ArenaForge(config, MarketParams()).train(1, 800)
    grid = [Order(s, lb, size) for s, lb, size in product(range(4), LOOKBACKS, SIZES)]
    each = order_rewards(tasks, grid, config).reshape(4, -1, len(tasks))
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
                groups = [group["samples"] for group in event["groups"]]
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
            earns = order_rewards([t for t in tasks if t.regime == k], [Order(k, lb, 0.5) for lb in LOOKBACKS], config)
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
        print(f"{name:16} {len(passed)} exams, {then} promoted then, {now} by the current gate, {changed} decisions differ")


if __name__ == "__main__":
    measurements = {f.__name__: f for f in (words, baseline, looks, coins, exam, leak, credit, signal, drift, regrade)}
    if len(sys.argv) != 2 or sys.argv[1] not in measurements:
        sys.exit(__doc__)
    measurements[sys.argv[1]]()
