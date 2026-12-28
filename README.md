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

| Run      | What learns                           | Prices                      | Takes                                    |
| -------- | ------------------------------------- | --------------------------- | ---------------------------------------- |
| `fast`   | five softmax heads, no language model | synthetic                   | 10 seconds                               |
| `laptop` | Qwen3 0.6B, 4-bit weights, LoRA       | synthetic                   | 2½ hours, about 4 GB of memory           |
| `real`   | five softmax heads                    | Binance, five coins, hourly | 20 seconds, the first time a minute more |
| `gpu`    | Qwen3.5 4B on a training service      | Binance, five coins, hourly | billed by the service                    |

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
   same window are compared with each other, so a lucky market teaches nothing.
5. **Gate.** A checkpoint is promoted only if it beats the champion and the best fixed rule, has a deflated Sharpe ratio
   above 95%, cannot see the future, finishes its orders and still speaks the same language. Every look at the same
   exam raises the bar.
6. **League.** The promoted policy changes the market. The first champion is kept as it was, to show what happens to a
   strategy that stops learning.

The reasons and the measurements behind them are in [docs/design.md](docs/design.md).

## Results

Reward is the result per window in units of volatility, after costs and a charge for risk. Staying out earns 0, an order
that is never finished −1.

**A language model on a laptop.** Qwen3 0.6B, trained twice with different seeds. This is seed 12, 360 steps in 140
minutes. Every number comes from 384 windows per market that it never trained on.

|                                                     | Reward     | One fixed rule | Best possible |
| --------------------------------------------------- | ---------- | -------------- | ------------- |
| untrained, finishes 1% of its orders                | −0.995     | +0.075         | +0.362        |
| after the warm start, which only teaches the format | −0.530     | +0.075         | +0.362        |
| step 240, promoted                                  | **+0.184** | +0.075         | +0.362        |
| the same policy after the market has adapted        | +0.082     | +0.037         | +0.251        |
| step 320, promoted again                            | **+0.118** | +0.037         | +0.251        |
| the same policy after the market has adapted again  | +0.045     | +0.010         | +0.188        |
| the first champion in that market, kept as it was   | −0.025     | +0.010         | +0.188        |

Seed 11 is a shorter run with smaller exams, 240 steps in 107 minutes. It was promoted at step 60 with +0.189, and the
new market took that down to −0.076. At step 240 it was back at +0.100, twice as much as the fixed rule. The gate still
refused it: after nine looks at the same exam, neither its lead nor its profit was certain enough.

Both runs earn the same in the first market, with different policies. Seed 11 picked the right strategy in 136 of 192
windows, although nobody ever tells it the state of a window. Seed 12 lost momentum at step 43, before it could tell
trends apart, and traded them with breakouts from then on. [Why that happens](docs/design.md#4-learning), and what would
prevent it, is in the design notes.

**The loop, several times.** The fast policy is promoted three times in 240 steps. Its first champion is kept as it was:

| Market   | Best possible | Keeps learning | First champion, frozen |
| -------- | ------------- | -------------- | ---------------------- |
| original | +0.326        | +0.155         | +0.155                 |
| 1        | +0.261        | +0.144         | +0.085                 |
| 2        | +0.176        | +0.071         | −0.008                 |
| 3        | +0.132        | +0.047         | −0.057                 |

**Real prices.** The fast policy learned from hourly prices of five coins and took ten exams on the summer of 2025. The
gate refused all ten. By the end the policy had learned to stay out.

## What is real and what is not

- The model, its training and every number in the recordings come from this code on a laptop.
- The arena is synthetic, and how fast its market adapts is a setting. Skill there shows that the pipeline works. It is
  no evidence of profit anywhere.
- On real prices only the fast policy has been trained. It found nothing that is worth trading after costs, and the
  gate refused every checkpoint. That is the answer a gate should give.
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

- A strategy that no answer tries any more cannot come back. One answer per window from the warm start would keep all of
  them in play. This is the next change to the training itself.
- An answer has two or three turns. A long trading day with many orders is the obvious next task.
- One order per window, without an order book or a portfolio.
- Sampling and training take turns. On many GPUs they should overlap. The loss is ready for that, because it corrects
  for answers that slightly older weights have written.
- A run that was stopped cannot be resumed. Its champions are kept as adapters in `runs/`.
- The environment is not yet packaged for other trainers. An adapter for
  [verifiers](https://github.com/PrimeIntellect-ai/verifiers) would make it usable outside this repository.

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
