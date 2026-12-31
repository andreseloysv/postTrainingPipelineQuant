"""The loop: forge tasks, roll out, verify, train, gate, promote, and let the market adapt."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from reflexive.config import Config
from reflexive.env.harness import COMPACTED, SYSTEM, Episode, Order, Turn, describe
from reflexive.env.tasks import ArenaForge, Forge, Task
from reflexive.evals.evaluate import Grades, Report, Yardsticks, evaluate, grade, yardsticks
from reflexive.evals.gate import decide
from reflexive.market.arena import REGIMES, MarketParams, adapt
from reflexive.market.execution import STRATEGIES
from reflexive.market.features import WORDS
from reflexive.market.real import EndOfHistory, RealForge
from reflexive.policy.base import Datum, Loss, Policy
from reflexive.rl.gap import Gap
from reflexive.rl.grpo import advantages, drawn, informative, luck_share, softmax
from reflexive.rl.orders import BOARD, lesson, order_list, placed, summary
from reflexive.rl.rollout import judge, run_episodes
from reflexive.rl.teacher import Teacher, places
from reflexive.rl.tree import Aim, Choice, Lesson, targets
from reflexive.rl.warmup import demonstrations
from reflexive.store import Store

_YARDSTICK_WINDOWS = 320
_LEAST_WORTH = 0.01  # a market in which nothing pays would make every decision free
_TEXT_EVERY = 0.12  # seconds between live text updates
# The page draws this much of a step. A batch for GPUs has far more, and storing all of it would
# take gigabytes per run. Training and all averages use everything.
_SHOWN_TASKS, _SHOWN_ANSWERS = 12, 8


def make_policy(config: Config) -> Policy:
    if config.backend == "linear":
        from reflexive.policy.linear import LinearPolicy

        return LinearPolicy(config.seed, config.rl.size_step)
    if config.backend == "mlx":
        from reflexive.policy.mlx_policy import MLXPolicy

        return MLXPolicy(config.model, config.seed)
    if config.backend == "tinker":
        from reflexive.policy.tinker_policy import TinkerPolicy

        return TinkerPolicy(config.model, seed=config.seed)
    raise ValueError(f"unknown backend {config.backend!r}; use linear, mlx or tinker")


def make_forge(config: Config, params: MarketParams) -> Forge:
    if config.market.source == "arena":
        return ArenaForge(config, params)
    if config.market.source == "real":
        return RealForge(config, fold=params.generation)
    raise ValueError(f"unknown market source {config.market.source!r}; use arena or real")


class Pipeline:
    """One run. Setting `stop` from another thread ends it after the current step."""

    def __init__(self, config: Config, store: Store, root: Path = Path("runs"), stop: threading.Event | None = None):
        self.config, self.store, self.root = config, store, root
        self.stop = stop or threading.Event()
        self.base = self.params = MarketParams(edges=config.market.edges)
        self.run_id = store.start_run(config.name, config.to_dict(), config.digest())
        self.step = 0
        self.listed = order_list(config.rl.size_step)
        self.gap = Gap() if config.rl.learn_gap else None
        self.teacher: Teacher | None = None  # a new one for every market, if the settings ask for one
        self._warm = None  # the undecided policy that drifting is measured from
        self._average = None  # the policy in training, averaged over its recent steps
        self._averaged = 0  # how many steps are in that average
        self._first_oracle: float | None = None
        self._frozen = None  # the first champion, never trained again
        self._routes = None  # the decisions that lead to each order of the list, one word after the other

    # plumbing -------------------------------------------------------------------------------

    def _emit(self, type_: str, keep: bool = True, **payload) -> None:
        self.store.emit(self.run_id, type_, {"step": self.step, **payload}, keep)

    @contextmanager
    def _stage(self, name: str):
        self._emit("stage", stage=name, on=True)
        began = time.perf_counter()
        yield
        self._emit("stage", stage=name, on=False, seconds=time.perf_counter() - began)

    @contextmanager
    def _acting_as(self, state):
        """Another policy takes over for a moment. The one in training is untouched."""
        current = self.policy.get_state()
        self.policy.set_state(state)
        try:
            yield
        finally:
            self.policy.set_state(current)

    # the run --------------------------------------------------------------------------------

    def run(self) -> str:
        status = "failed"
        try:
            self._prepare()
            status = "finished" if self._loop() else "stopped"
        except Exception as error:
            self._emit("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self.store.end_run(self.run_id, status)
        self._emit("finished", status=status)
        return status

    def _prepare(self) -> None:
        self._emit("loading", backend=self.config.backend, model=self.config.model.repo)
        self.policy = make_policy(self.config)
        self._emit(
            "started",
            name=self.config.name,
            backend=self.config.backend,
            model=self.policy.name,
            language_model=self.policy.is_language_model,
            config=self.config.to_dict(),
            digest=self.config.digest(),
            regimes=REGIMES if self.config.market.source == "arena" else None,
            strategies=STRATEGIES,
            prompts={"full": SYSTEM, "compacted": COMPACTED},
            orders=[_order(order) for order in BOARD.orders] if self.config.rl.learn_from == "orders" else None,
            graded=len(self.listed),
            words=list(WORDS.values()),
        )
        self._open_market()
        if self.policy.is_language_model:
            # The untouched model first: "before" needs a number, not an anecdote.
            self._report("base model", evaluate(self.policy, self.held_out, self.config))
            self._warm_start()
        self._warm = self._average = self.policy.get_state()
        # Sampled, not greedy: this policy is undecided on purpose, so its single most likely answer
        # is an accident. One run "finished" 92% of its orders that way, the next one 0%.
        report = evaluate(self.policy, self.held_out, self.config, temperature=self.config.rl.temperature)
        self.champion_rewards = report.rewards
        self._report("start", report)

    def _open_market(self) -> None:
        arena = self.config.market.source == "arena"
        with self._stage("market"):
            self.forge = make_forge(self.config, self.params)
            self.held_out = self.forge.held_out(self.config.eval.tasks)
            choose_on = self.forge.train(-1 % 2**31, _YARDSTICK_WINDOWS)
            self.marks: Yardsticks = yardsticks(choose_on, self.held_out, self.listed, self.config)
            if self.config.rl.relative:
                self._sample = grade(choose_on, self.listed.orders, self.config)
            if self.config.rl.teacher:
                self.teacher = Teacher(self.forge, self.listed, self.config)
            if self.gap:
                self._shown = grade(choose_on, BOARD.orders, self.config)
                real = grade(choose_on, BOARD.orders, self.config, self.forge.costs)
                self._really_missing = _by_size(self._shown.rewards - real.rewards)
            if self._first_oracle is None:
                self._first_oracle = self.marks.oracle
            self._emit(
                "market",
                generation=self.params.generation,
                source=self.config.market.source,
                edges=self.params.edges if arena else None,
                traps=self.params.traps if arena else None,
                fixed=self.marks.fixed,
                fixed_order=_order(self.marks.fixed_order),
                oracle=self.marks.oracle,
                efficiency=1 - self.marks.oracle / self._first_oracle,
                windows={
                    "regime": [task.regime for task in self.held_out],
                    "trap": [task.trap for task in self.held_out],
                    "label": [task.label for task in self.held_out],
                    "best": self.marks.best_rewards,
                    "fixed": self.marks.fixed_rewards,
                    "place": places(self.held_out) if self.teacher else None,
                },
                calendar=self.forge.calendar(),
            )

    def _warm_start(self) -> None:
        settings = self.config.warmup
        rng = np.random.default_rng([self.config.seed, 99])
        with self._stage("warmup"):
            tasks = self.forge.train(-2 % 2**31, settings.demos)
            data = demonstrations(self.policy, tasks, self.config, rng)
            size = settings.batch
            batches = [data[i : i + size] for i in range(0, len(data), size)] * settings.epochs
            for i, batch in enumerate(batches):
                if self.stop.is_set():
                    return
                metrics = self.policy.forward_backward(batch, Loss(kind="sft"))
                # The rate falls to zero. Otherwise the last few batches decide which strategy the
                # policy starts out preferring.
                self.policy.optim_step(settings.lr * (1 - i / len(batches)), self.config.rl.max_grad_norm)
                self._emit("warmup", done=i + 1, total=len(batches), loss=metrics["loss"])

    def _loop(self) -> bool:
        for self.step in range(1, self.config.steps + 1):
            if self.stop.is_set():
                return False
            self._train_step()
            if self.step % self.config.eval.every == 0:
                try:
                    with self._acting_as(self._average):
                        promoted = self._gate()
                except EndOfHistory as end:
                    self._emit("history_ends", says=str(end))
                    return True
                if promoted and self.config.rl.restart:
                    self._restart()
        return True

    def _restart(self) -> None:
        """The training goes on from the champion in its new market. It was heading for the market before, with weights
        that swing around their average and an optimizer that remembers the gradients of that market."""
        self.policy.restart(self._average)

    # one step -------------------------------------------------------------------------------

    def _train_step(self) -> None:
        with self._stage("forge"):
            tasks = self.forge.train(self.step, self.config.rl.tasks)
            self._emit("tasks", tasks=[_task(task) for task in tasks[:_SHOWN_TASKS]])
        if self.config.rl.learn_from == "orders":
            self._learn_from_orders(tasks)
        else:
            self._learn_from_answers(tasks)

    def _learn_from_orders(self, tasks: list[Task]) -> None:
        """Every order of the list is graded in every window, by its own future or by the teacher. Nothing has to be
        written."""
        rl = self.config.rl
        with self._stage("verify"):
            known = self.teacher.grades(tasks) if self.teacher else grade(tasks, self.listed.orders, self.config)
            rewards = self._corrected(known).T
        with self._stage("train"):
            began = time.perf_counter()
            rng = np.random.default_rng([self.config.seed, self.params.generation, self.step, 5])
            lessons = [lesson(self.policy, task, self.listed, row, rng) for task, row in zip(tasks, rewards, strict=True)]
            self._routes = lessons[0].tree.routes[0]
            aim = self._aim()
            for epoch in range(rl.epochs):
                metrics, now = self.policy.learn(lessons, aim)
                metrics |= self._update()
                learned = now if epoch == 0 else learned  # what the policy thought before it saw the rewards
            self._remember()
            does = [summary(logp, self.listed, row) for logp, row in zip(learned, rewards, strict=True)]
            self._emit(
                "orders",
                aim=asdict(aim),
                windows=[
                    {"task": task.id, "finished": do["finished"], **self._window(one, aim, row, np.exp(logp[0]))}
                    for task, one, row, logp, do in zip(tasks[:_SHOWN_TASKS], lessons, rewards, learned, does, strict=False)
                ],
            )
            if self.gap:
                self._place(tasks, [np.exp(logp[0]) for logp in learned])
            self._emit(
                "train",
                **metrics,
                **{key: np.mean([do[key] for do in does]) for key in does[0]},
                groups_used=len(tasks),
                layers=self.policy.layer_activity(),
                rollout_seconds=0.0,
                train_seconds=time.perf_counter() - began,
            )

    def _aim(self) -> Aim:
        """What the policy is charged for being decided, in units of reward."""
        rl = self.config.rl
        # What the best order of a window earns on average, chosen with hindsight.
        unit = max(self._corrected(self._sample).max(axis=0).mean(), _LEAST_WORTH) if rl.relative else 1.0
        return Aim(rl.kl_weight * unit, rl.cover * unit)

    def _corrected(self, grades: Grades) -> np.ndarray:
        """The replay's rewards, less what real orders have shown to be missing in them."""
        return grades.rewards - self.gap.missing(self.listed.orders, grades.trades) if self.gap else grades.rewards

    def _place(self, tasks: list[Task], policy: list[np.ndarray]) -> None:
        """One real order per window, drawn from what the policy would do there, and what it shows about the replay."""
        rng = np.random.default_rng([self.config.seed, self.params.generation, self.step, 6])
        orders = [self.listed.orders[rng.choice(len(p), p=p / p.sum())] for p in policy]
        earned = self.forge.place(tasks, orders, rng)
        promised = self.gap.learn(tasks, orders, earned)
        self._emit(
            "fills",
            placed=self.gap.placed,
            windows=[
                {"order": _order(order), "promised": p, "real": r}
                for order, p, r in zip(orders[:_SHOWN_TASKS], promised, earned, strict=False)
            ],
            learned=_by_size(self.gap.missing(BOARD.orders, self._shown.trades)),
            missing=self._really_missing,
        )

    def _window(self, one: Lesson, aim: Aim, rewards: np.ndarray, policy: np.ndarray) -> dict:
        """What the page shows of a window. A long list has thousands of numbers, the board has 49."""
        board = self.listed.on_board(rewards, policy)
        shown = {"rewards": board[0], "policy": board[1], "mean": (rewards * policy).sum()}
        for name, k in (("best", int(rewards.argmax())), ("own", placed(one.tree.routes[0], policy))):
            shown[name] = {"order": _order(self.listed.orders[k]), "reward": rewards[k]}
        strategies = np.array([order.strategy for order in self.listed.orders])
        for name, best in zip(("pays", "stays"), targets(one.tree.choices[0], aim), strict=True):
            shown[name] = np.bincount(strategies, np.exp(best))  # what the policy is pulled towards, per strategy
        return shown

    def _update(self) -> dict[str, float]:
        """The rate rises over the first steps and may fall towards the end."""
        rl = self.config.rl
        rising, falling = min(1.0, self.step / max(rl.ramp, 1)), 1 - (1 - rl.settle) * self.step / self.config.steps
        return self.policy.optim_step(rl.lr * rising * falling, rl.max_grad_norm)

    def _remember(self) -> None:
        """A young average looks back over a quarter of its steps. More would drag along the warm start or the
        market before the last promotion, less would not cover a swing of the policy."""
        self._averaged += 1
        past = min(self.config.rl.average, self._averaged / (3 + self._averaged))
        self._average = self.policy.average(self._average, past)

    def _learn_from_answers(self, tasks: list[Task]) -> None:
        rl = self.config.rl
        own = rl.samples - rl.warm_samples  # the policy writes these answers of a group, the warm start the rest
        with self._stage("rollout"):
            began = time.perf_counter()
            live = self._live_text(tasks)
            mine = run_episodes(self.policy, tasks, own, self.config, rl.temperature, live)
            groups = [[*a, *b] for a, b in zip(mine, self._guests(tasks, own, live), strict=True)]
            rollout_seconds = time.perf_counter() - began
        with self._stage("verify"):
            verdicts = [[judge(episode, self.config) for episode in group] for group in groups]
            rewards = np.array([[v.reward for v in row] for row in verdicts])
            drift = self._drift(groups)
            mixed = drawn(drift, rl.warm_samples)
            penalty = rl.kl_weight * mixed
            value = rewards - penalty
            credit = advantages(value, rl.advantage, rl.kl_weight, drift - mixed)
            share = softmax(value / rl.kl_weight) if rl.advantage == "softmax" else None
            finished = np.mean([episode.order is not None for group in mine for episode in group])
            self._emit(
                "episodes",
                finished=finished,
                groups=[
                    {
                        "task": task.id,
                        "mean": value[i].mean(),
                        "samples": [
                            _sample(groups[i][j], verdicts[i][j], penalty[i, j], credit[i, j])
                            | ({} if share is None else {"share": share[i, j]})
                            | ({"guest": True} if j >= own else {})
                            for j in range(min(rl.samples, _SHOWN_ANSWERS))
                        ],
                    }
                    for i, task in enumerate(tasks[:_SHOWN_TASKS])
                ],
            )
        with self._stage("train"):
            keep = informative(credit)
            data = [
                _datum(turn, credit[i, j])
                for i, group in enumerate(groups)
                if keep[i]
                for j, episode in enumerate(group)
                for turn in episode.turns
            ]
            began = time.perf_counter()
            metrics: dict[str, float] = {}
            if data:
                loss = Loss("ppo", rl.clip_low, rl.clip_high)
                for _ in range(rl.epochs):
                    metrics = self.policy.forward_backward(data, loss)
                    metrics |= self._update()
                if rl.warm_samples:
                    # How much the policy surprises itself is its entropy. Other people's words say nothing about it.
                    words = [turn.completion.logprobs for group in mine for episode in group for turn in episode.turns]
                    metrics["entropy"] = -np.concatenate(words).mean()
                self._remember()
            self._emit(
                "train",
                **metrics,
                reward=rewards[:, :own].mean(),
                finished=finished,
                backtests=np.mean([episode.backtests for group in mine for episode in group]),
                luck=luck_share(rewards[:, :own]),
                kl=_per_reply(drift[:, :own], mine),
                groups_used=int(keep.sum()),
                layers=self.policy.layer_activity(),
                rollout_seconds=rollout_seconds,
                train_seconds=time.perf_counter() - began,
            )

    def _guests(self, tasks: list[Task], first: int, on_turn) -> list[list[Episode]]:
        """Answers of the warm start to the same tasks. An update starts from the probabilities that the policy
        in training gives an answer. Its own answers come with them, for these they are looked up."""
        rl = self.config.rl
        if rl.warm_samples == 0:
            return [[] for _ in tasks]
        with self._acting_as(self._warm):
            groups = run_episodes(self.policy, tasks, rl.warm_samples, self.config, rl.temperature, on_turn, first)
        turns = [turn for group in groups for episode in group for turn in episode.turns]
        now = self.policy.logprobs([_datum(turn) for turn in turns])
        for turn, logprobs in zip(turns, now, strict=True):
            turn.completion = replace(turn.completion, logprobs=logprobs)
        return groups

    def _drift(self, groups: list[list[Episode]]) -> np.ndarray:
        """How many nats likelier the policy is to write each episode than the warm start."""
        turns = [(i, j, turn) for i, group in enumerate(groups) for j, e in enumerate(group) for turn in e.turns]
        with self._acting_as(self._warm):
            start = self.policy.logprobs([_datum(turn) for *_, turn in turns])
        drift = np.zeros((len(groups), len(groups[0])))
        for (i, j, turn), before in zip(turns, start, strict=True):
            drift[i, j] += sum(turn.completion.logprobs) - sum(before)
        return drift

    def _live_text(self, tasks: list[Task]):
        index = {task.id: i for i, task in enumerate(tasks)}
        last: dict[tuple[int, int], float] = {}

        def on_turn(episode: Episode, text: str, finished: bool) -> None:
            key, now = (index[episode.task.id], episode.sample), time.perf_counter()
            if key[0] >= _SHOWN_TASKS or key[1] >= _SHOWN_ANSWERS:
                return
            if finished or now - last.get(key, 0.0) >= _TEXT_EVERY:
                last[key] = now
                self._emit(
                    "text", keep=False, task=key[0], sample=key[1], turn=len(episode.turns), text=text, finished=finished
                )

        return on_turn

    # evaluation and promotion ---------------------------------------------------------------

    def _report(self, label: str, report: Report, **more) -> None:
        self._emit(
            "eval",
            label=label,
            generation=self.params.generation,
            score=report.score,
            sharpe=report.sharpe,
            finished=report.finished,
            finished_compacted=report.finished_compacted,
            matrix=report.matrix,
            backtests=report.backtests,
            rewards=report.rewards,
            choices=report.choices,
            **more,
        )

    def _gate(self) -> bool:
        """An exam and its six checks. Says whether the policy was promoted."""
        with self._stage("gate"):
            report = evaluate(self.policy, self.held_out, self.config, seed=self.step)
            # The exam's own answers: training batches come from newer weights than the average examined here.
            answers = [[episode] for episode in report.episodes]
            drift = _per_reply(self._drift(answers), answers)
            exam = self.forge.exam(self.held_out)
            looks = self.store.look(self.run_id, exam, self.step, report.score, report.sharpe)
            decision = decide(report, self.champion_rewards, self.marks.fixed_rewards, looks, drift, self.config.eval)
            self._report("checkpoint", report, looks=looks, **self._taught())
            self._emit("gate", **decision.to_dict())
        if decision.passed:
            self._promote(report)
        return decision.passed

    def _taught(self) -> dict:
        """How far a lesson can lead: the strategy that a perfect copy of it would trade in an exam for every combination of
        words, and what such a copy would earn in this one. It leaves out what hardly pays, because of the charge. So
        the best orders for all these words would earn a little more. Only the page shows this, no decision depends on it."""
        if self.teacher is None:
            return {}
        known, aim, here = self._corrected(self.teacher.everywhere()), self._aim(), places(self.held_out)
        rewards = grade(self.held_out, self.listed.orders, self.config).rewards
        earns = lambda orders: rewards[orders[here], np.arange(len(here))].mean()  # noqa: E731
        wanted = [np.exp(targets(Choice((), each, self.listed.prior), aim)[1]) for each in known.T]
        copied = np.array([placed(self._routes, policy) for policy in wanted])
        return {
            "taught": [self.listed.orders[k].strategy for k in copied],
            "teacher": earns(copied),
            "within_reach": earns(known.argmax(axis=0)),
        }

    def _promote(self, report: Report) -> None:
        with self._stage("league"):
            generation = self.params.generation + 1
            path = self.root / f"run-{self.run_id:04d}" / f"gen-{generation}"
            self.policy.save(path)
            self.store.checkpoint(self.run_id, generation, self.step, path, report.score)
            self._averaged = 0
            harvested = self._harvested(report)
            before, m = self.params, self.config.market
            if harvested is None:  # a real market moves on by itself: the next fold
                self.params = replace(before, generation=generation)
            else:
                self.params = adapt(before, self.base, harvested, m.decay, m.trap_gain, m.recovery)
            self._emit(
                "promoted",
                generation=generation,
                score=report.score,
                harvested=harvested,
                edges_before=before.edges if harvested is not None else None,
                edges_after=self.params.edges if harvested is not None else None,
                traps_after=self.params.traps if harvested is not None else None,
                checkpoint=str(path.relative_to(self.root)),  # recordings get published
            )
        self._open_market()
        after = evaluate(self.policy, self.held_out, self.config)
        self.champion_rewards = after.rewards
        self._report("after adaptation", after, before=report.score, **self._taught())
        self._compare_with_frozen(after)

    def _compare_with_frozen(self, current: Report) -> None:
        """The first champion, left as it was, against the one that kept learning, today."""
        if self._frozen is None:
            self._frozen = self.policy.get_state()
        with self._acting_as(self._frozen):
            frozen = evaluate(self.policy, self.held_out, self.config)
        self._emit("league", generation=self.params.generation, current=current.score, frozen=frozen.score)

    def _harvested(self, report: Report) -> np.ndarray | None:
        """Share of each regime's available reward that the new champion captures."""
        best = self.marks.best_rewards
        if best is None:
            return None
        regimes = np.array([task.regime for task in self.held_out])
        share = [report.rewards[regimes == k].mean() / max(best[regimes == k].mean(), 1e-6) for k in range(3)]
        return np.clip(share, 0, 1)


def _datum(turn: Turn, credit: float = 0.0) -> Datum:
    return Datum(turn.context, turn.completion.tokens, turn.completion.logprobs, float(credit))


def _per_reply(drift: np.ndarray, groups: list[list[Episode]]) -> float:
    return float(drift.sum() / sum(len(episode.turns) for group in groups for episode in group))


# what the interface needs to draw -----------------------------------------------------------


def _by_size(missing: np.ndarray) -> np.ndarray:
    """[orders of the board, windows] -> [strategies that trade, sizes], averaged over lookbacks and windows."""
    return missing[:-1].reshape(len(STRATEGIES) - 1, -1, len(BOARD.sizes), missing.shape[1]).mean(axis=(1, 3))


def _order(order: Order | None) -> dict | None:
    if order is None:
        return None
    return {"strategy": STRATEGIES[order.strategy], "lookback": order.lookback, "size": order.size}


def _task(task: Task) -> dict:
    """Prices in percent, one point per two bars: the last 96 bars and the 24 that follow."""
    price = np.concatenate([task.history[-96:], task.futures[0]]).cumsum() * 100
    price -= price[95]
    return {
        "id": task.id,
        "label": task.label,
        "regime": None if task.regime is None else REGIMES[task.regime],
        "trap": task.trap,
        "compacted": task.compacted,
        "prompt": describe(task),
        "path": np.round(price[1:96:2], 2),
        "ahead": np.round(price[97::2], 2),
    }


def _sample(episode: Episode, verdict, penalty: float, credit: float) -> dict:
    return {
        "turns": [{"text": turn.text, "reply": turn.reply} for turn in episode.turns],
        "order": _order(episode.order),
        "failure": episode.failure,
        "reward": verdict.reward,
        "penalty": penalty,
        "advantage": credit,
        "gross": verdict.gross,
        "cost": verdict.cost,
        "risk": verdict.risk,
        "research": verdict.research,
    }
