# Reflexive

A post-training pipeline that teaches a language model to trade, in a market that adapts each time the model gets
better. The whole loop runs on a laptop with a real model, and a page shows every part of it while it happens. For a
large model on GPUs, one object is swapped.

**[Website](https://andreseloysv.github.io/postTrainingPipelineQuant/)** with the results and a
[recorded run to play with](https://andreseloysv.github.io/postTrainingPipelineQuant/replay/)

![The overview: the loop, the reward on unseen windows and the strategy chosen in each market state](docs/overview.webp)

The name goes back to George Soros: prices react to the people who trade on them. A strategy that works changes the
market it works in. A benchmark of fixed prices is solved at some point and then measures nothing. This one gets
harder instead.

## Start

On a Mac with Apple Silicon and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra mlx
uv run reflexive
```

The page opens with a recorded run of the real model. *Guided tour* explains it in a few minutes. *New run* starts one:

| Run       | What learns                           | Prices                       | Takes                                    |
| --------- | ------------------------------------- | ---------------------------- | ---------------------------------------- |
| `fast`    | five softmax heads, no language model | synthetic                    | 10 seconds                               |
| `laptop`  | Qwen3 0.6B, 4-bit weights, LoRA       | synthetic                    | 3 to 4 hours, about 4 GB of memory       |
| `orders`  | the same, with every order graded     | synthetic                    | 40 to 55 minutes, about 4 GB of memory   |
| `fills`   | the same, corrected by real orders    | synthetic, with hidden costs | 1 to 2 hours, about 5 GB of memory       |
| `teacher` | the same, taught by averages          | synthetic, with hidden costs | half an hour, about 5 GB of memory       |
| `restart` | the same, restarted when promoted     | synthetic, with hidden costs | half an hour, about 5 GB of memory       |
| `twice`   | the same, every batch learned twice   | synthetic, with hidden costs | 40 minutes, about 5 GB of memory         |
| `real`    | five softmax heads                    | Binance, five coins, hourly  | 20 seconds, the first time a minute more |
| `gpu`     | Qwen3.5 4B on a training service      | Binance, five coins, hourly  | billed by the service                    |

The same in a terminal: `uv run reflexive run fast`. Every run is one small TOML file in
[configs](src/reflexive/configs), and your own file works too: `uv run reflexive run my.toml`.

To show a run to someone else, `uv run reflexive export 1 site` turns run 1 into a page that works on any web host.

## The loop

```mermaid
flowchart LR
    market[Market] -->|no ticker, no date| tasks[Tasks]
    tasks -->|several answers per window| answers[Answers]
    answers -->|traded on the hidden future| training[Training]
    training -->|better answers| answers
    training -->|every 20 or 40 steps| gate{Promotion gate}
    gate -->|refused| training
    gate -->|passed| league[New champion]
    league -->|its edges shrink, traps appear| market
```

1. **Market.** Synthetic prices with three planted edges, so the right answer is known. Or real hourly prices, always
   judged on days after the training data and after the release of the model.
2. **Tasks.** A window of prices becomes a few scale-free numbers with their meaning in words. The model cannot
   recognise what it is looking at.
3. **Answers.** The model may run backtests and has to finish with an order: a strategy, a lookback and a size. Some
   contexts are compacted and have lost the rule that an order needs `is_done`.
4. **Training.** Every order is traded on the hidden future, after fees, slippage and a charge for risk. Answers to the
   same window are compared with each other, so a lucky market teaches nothing. Three runs go further, each on top of
   the one before. In `orders` the model writes nothing in training: all orders of a list are traded, and it learns from
   the whole table at once. In `fills` one order per window is really placed, and it shows what such a replay misses. In
   `teacher` a processor first replays 48,000 windows and averages what every order earns, and the model copies that.
5. **Gate.** A checkpoint is promoted only if it beats the champion and the best fixed rule, has a deflated Sharpe ratio
   above 95%, cannot see the future, finishes its orders and still speaks the same language. Every look at the same
   exam raises the bar.
6. **League.** The promoted policy changes the market. The first champion is kept as it was, to show what happens to a
   strategy that stops learning.

The reasons and the measurements behind them are in [docs/design.md](docs/design.md).

## Results

Reward is the result per window in units of volatility, after costs and a charge for risk. Staying out earns 0, an order
that is never finished −1.

**A language model on a laptop.** Qwen3 0.6B, seed 12, 360 steps in four hours. It was promoted five times, and each
promotion made the market harder. Every number comes from 384 windows per market that it never trained on:

| Market   | Best possible | The model, still learning | Its first champion, frozen | Ten lines by hand, never updated |
| -------- | ------------- | ------------------------- | -------------------------- | -------------------------------- |
| original | +0.362        | **+0.147**                | +0.147                     | +0.185                           |
| 1        | +0.273        | **+0.116**                | +0.096                     | +0.066                           |
| 2        | +0.184        | **+0.037**                | +0.002                     | −0.051                           |
| 3        | +0.200        | **+0.073**                | +0.017                     | −0.085                           |
| 4        | +0.179        | **+0.086**                | −0.013                     | −0.123                           |
| 5        | +0.134        | **+0.037**                | −0.051                     | −0.177                           |

Before all this the untrained model finished 1% of its orders and earned −0.995. The warm start only teaches the format,
and with it the model earned −0.530.

**It learned to see the traps.** Every promotion plants setups that look right and turn against the trade. Only fading
volume gives them away, and nothing tells the model so. At step 120 it walked into every trap. At step 360 it stayed out
of 97% of them, and of 11% of the real setups. A person who has understood this can add a line about volume to the rules
and keep up with the model. [The design notes](docs/design.md#1-a-market-with-a-known-answer-comes-first) have those
numbers, too.

**A second seed ends in the same place.** The same training with seed 11 was promoted three times. On the way two exams
fell below zero, and the gate refused both. By step 360 it stayed out of 90% of the traps and of 2% of the real setups.
In the last market its newest champion earns +0.031, and its frozen first one loses 0.109.

**A flaw, found and fixed.** In an earlier run with seed 12, momentum died out at step 43. What no answer tries earns no
credit, so it could never come back. Now the warm start, which still tries everything, writes one of the six answers.
That run had two promotions, this one has five, and the new last champion beats the old one in the last markets of both.
With seed 11 momentum had never died out, and there the change brought no clear gain.
[What the change does, and what it does not](docs/design.md#4-learning).

**Every order graded, the same two seeds.** The model decides between 49 orders, and the market of a window can be
played again with each of them. So the run `orders` writes no answers in training and learns from all 49 rewards at
once. Both seeds pass their first exam after 3 minutes of training, instead of 42 and 47. The last champions of both
ways then traded the same windows:

| Last champions | Old way, trained for | New way, trained for | New minus old, old run's market | New minus old, new run's market |
| -------------- | -------------------- | -------------------- | ------------------------------- | ------------------------------- |
| seed 12        | 134 min              | 8 min                | −0.004 ± 0.007                  | +0.005 ± 0.008                  |
| seed 11        | 145 min              | 5 min                | +0.061 ± 0.016                  | +0.031 ± 0.013                  |

With seed 12 the new champion is as good as the old one, with seed 11 it is better.

After two promotions it stops getting better. By then it earns 83% and 88% of what a table earns that knows the best
order for every combination of words in the snapshot, and the gate cannot tell the rest from luck. It is also more
careful: it leaves out a quarter to a third of the real setups.
[How it works and what it cannot do](docs/design.md#4-learning).

**What a replay cannot see.** Prices that are played again never saw the order, so what a large order does to the price
is missing. In the run `fills` the market hides such a cost. One order per window is really placed there, and what it
earns less than its own replay teaches the missing cost, to within 8% after 18 orders. The model was trained with this
correction and without it. Then the last champions traded the same windows with the real costs:

| Hardest market of each seed | Learned the missing cost | Trusted the replay |
| --------------------------- | ------------------------ | ------------------ |
| seed 12                     | **+0.033** ± 0.005       | +0.004 ± 0.009     |
| seed 11                     | **+0.024** ± 0.004       | −0.003 ± 0.007     |

The replay kept telling the second model that it was getting better, while its results with the real costs got worse.
In the first, easy market it is ahead by 0.02 with both seeds, because the other one has become more careful by then.
[How it works and when it matters](docs/design.md#what-the-replay-misses).

**A teacher that averages first.** One window shows what paid there, not what pays, and until here the model had to
average that in its weights. In the run `teacher` a processor does it first. When a market opens it replays 48,000
windows and averages what every order earns where the prompt reads the same, in about ten seconds, and the model only
copies that. The same two seeds, with the same warm start and first market:

| First exam, the same windows | Single windows | A teacher  |
| ---------------------------- | -------------- | ---------- |
| seed 12                      | +0.077         | **+0.117** |
| seed 11                      | +0.066         | **+0.112** |

The model also trades the range setups now, which it left alone for 120 steps before. After 160 steps the last champions
are close on the same windows. The one with a teacher is ahead in the hardest market, by 0.019 ± 0.004 and
0.004 ± 0.002, and behind by 0.011 in the first one.

Its weak spot is the market right after the first promotion. The teacher knows the new traps after ten seconds, and the
model needs about 80 steps for them. Two ways out failed. A small layer on top of the model, solved against the teacher
instead of trained, closed most of the gap at once, but the gain was lost when the model trained on. Going on from the
champion with a new optimizer looked good in four short checks and brought nothing in two full runs, the runs `restart`.
[How it works, where reward is lost and what was tried](docs/design.md#a-teacher-that-averages-first).

**A second step on every batch.** What was missing was simpler. The model moved its weights once for every batch of
windows. In the run `twice` it reads the batch again and moves them a second time, and then it learns the new traps in
40 steps. Three seeds ran both ways:

| 40 steps after the first promotion  | One step | Two steps |
| ----------------------------------- | -------- | --------- |
| seed 12, stays out of the new traps | 28%      | **94%**   |
| seed 11, stays out of the new traps | 29%      | **92%**   |
| seed 13, stays out of the new traps | 64%      | **95%**   |
| all exams, earns of a perfect copy  | 83%      | **99%**   |

A perfect copy is a model that does exactly what its teacher would do. The second step takes 45% more time. A model
almost three times as large, Qwen3 1.7B, earns 93% with one step and 99% with two, so the small one is enough here.

The gain is time, not a better end. On the same windows the champions of step 80 earn +0.061 with two steps and +0.040
with one. After 160 steps both ways are even, because by then the model with one step has learned the traps as well.
[Why one step was too few and what else was tried](docs/design.md#a-teacher-that-averages-first).

The page has the older runs as well. Before the change, seed 11 was promoted at step 60 with +0.189, fell to −0.076 in
the new market and was back at +0.100 after 240 steps. The fast policy goes through the same loop in ten seconds. It is
promoted three times, and its frozen first champion falls from +0.155 to −0.057.

**Real prices.** The fast policy learned from hourly prices of five coins and took ten exams on the summer of 2025. The
gate refused all ten. By the end the policy had learned to stay out.

## A researcher on a real market

A second experiment uses the same model and the same way to learn on 540 real coins, hour by hour since 2020. The model
does not trade there. It reads which laws of the market are known and what they still miss, names the next law, and is
paid by what the law explains in the months after. A law that is known already pays nothing, so the lessons get harder by
themselves.

In three runs the model learned to say *none* when prices are shuffled (98%), and it tells laws that last from luck better than
the past itself does. That is not enough: a fixed list does it better, one ordinary regression explains more, and with the lines
of its notes in another order the model names the wrong one. A fourth run got its lines in an order by lot. It reads them, and is no
better on real coins. The gate let the model pass once in sixteen looks. The experiment is kept as a measuring stick.

The best result came from the boring side. On coins that it never saw the ordinary regression explains 56 nats per 1,000 hours of the
size of their moves. One that also reads the hour of the week, the days of big news and averages that fade explains 74.
[The results as a page](https://andreseloysv.github.io/postTrainingPipelineQuant/replay/research.html), and
[how it all works, what went wrong and what it does not show](docs/researcher.md).

**Forecasts for 2027.** An exam on the past leaves the doubt that its maker knew how the story went on. So both regressions, the
model and five simulated books of coins against coins stand in [one file](src/reflexive/ui/recorded/frozen.json) that was public
before the first hour that counts. [What is frozen, how it is judged and what to expect](docs/forward.md).

```bash
uv run python -m reflexive.market.archive              # the prices, once, half an hour
uv run reflexive research                              # 40 minutes with the language model
uv run python -m reflexive.research.forward 2027-01    # judges the forecasts once January is over and stored
```

## What is real and what is not

- The model, its training and every number in the recordings come from this code on a laptop.
- The arena is synthetic, and how fast its market adapts is a setting. Skill there shows that the pipeline works. It is
  no evidence of profit anywhere.
- On real prices only the fast policy has learned to trade. It found nothing that is worth trading after costs, and the
  gate refused every checkpoint. That is the answer a gate should give.
- The five books of coins against coins are a simulation with assumed costs. They did well from 2024 on and lost 12% in
  December 2026, the last month before their file. Nothing here is advice.
- The orders that are "really placed" in the run `fills` are placed in the arena, which hides a cost from the replay. No
  order was ever sent to an exchange.
- The path to GPUs is tested against a stand-in of the service's client, never against the service itself.

## To a large model on GPUs

The pipeline only calls `sample`, `forward_backward`, `optim_step` and `save`
([policy/base.py](src/reflexive/policy/base.py)). These are the primitives of the
[Tinker API](https://tinker-docs.thinkingmachines.ai/), so a hosted model needs a key and another config:

```bash
uv sync --extra tinker
export TINKER_API_KEY=...
uv run reflexive run gpu --steps 2    # a first small bill
uv run reflexive run gpu
```

At the [listed prices](https://tinker-docs.thinkingmachines.ai/tinker/models/) the full run should cost about $80 to
$100. That is an estimate from token counts, not a measurement. The same list has a free model, which is enough to try
the path. Another service or a cluster of your own needs one more class with the same methods.

## Limits and next steps

- Most runs exist with two seeds, the last comparison with three. All learned to see the traps, on different paths. That
  is no statistics.
- What the model does in a trend depends on the seed. With seed 12 its exams use breakouts, which earn a little less
  there than momentum. With seed 11 it found momentum.
- With every order graded the model learns only orders from a list. When a backtest pays it can only learn from answers
  that it writes itself.
- What a replay misses is learned from how much an order trades. A gap with another cause stays, for example fills that
  fail just when the price runs away.
- The teacher replays 48,000 windows for every market. The arena has as many as it takes, real prices do not. And it is
  a table of all that a prompt can say, which only works because these prompts say so little.
- The model now copies its teacher as well as the exams can tell, so the lesson is the limit. A perfect copy earns about
  three quarters of the best possible in the first market and half of it in the last. The rest takes a prompt that says
  more.
- An answer has two or three turns. A long trading day with many orders is the obvious next task.
- One order per window, without an order book or a portfolio.
- Sampling and training take turns. On many GPUs they should overlap. The loss is ready for that, because it corrects
  for answers that slightly older weights have written.
- A run that was stopped cannot be resumed. Its champions are kept as adapters in `runs/`.
- The environment works only with this pipeline. An adapter for
  [verifiers](https://github.com/PrimeIntellect-ai/verifiers) would open it to other trainers.

## Tests

```bash
uv run pytest               # everything, about a minute
uv run pytest -m "not gpu"  # without the language model
```

The website is built from the recordings and the notes, and published with every push:

```bash
uv run --only-group site python site/build.py _site
```

## Licences

The code is under the [GPL-3.0](LICENSE). The page ships [three.js](https://threejs.org) (MIT) and
[Inter](https://rsms.me/inter/) (OFL), with their licences in
[vendor](src/reflexive/ui/vendor). Downloaded on first use: [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
(Apache 2.0) and hourly prices from [Binance's public archive](https://data.binance.vision).
