# Forecasts for 2027

An exam on the past leaves a doubt: whoever made it may have known how the story went on. We have looked at the months of our
own exam more than once by now, see [A researcher instead of a trader](researcher.md). So this page is about months that
nobody had seen when its forecasts were made public.

## What is frozen

One file, [frozen.json](../src/reflexive/ui/recorded/frozen.json), made on January 1, 2027. Only what happens from January 2,
00:00 UTC on counts, for the books too, and
[the record of this repository](https://github.com/andreseloysv/postTrainingPipelineQuant/activity) says when the file was pushed.
It will not be changed. Its SHA-256 is `4e1bb2105bf5b470da373f496b455ef58a12bb7eea083c6cafe783244ff3d1d6`, and a test checks it.

It holds everything that could be chosen later:

- **Two regressions:** the strengths of the 209 laws of the house model and of the 422 readings of the wide one.
- **352 coins,** all that were traded all through September to December 2026 and busy enough. For each of them how large its
  moves usually are, and which laws everybody has named for it, with their strengths: the language model of run 2 (the one that
  the gate promoted) and of run 4 (which learned with the lines by lot), the small reader, the rule that only looks and the
  list that only remembers.
- **Five books** of coins against coins: what they look at, how long they hold, and what a trade costs.

## How it is judged

Once a month is over, two commands do it:

```bash
uv run python -m reflexive.market.archive 2027-01     # prices and funding of that month, about 20 MB
uv run python -m reflexive.research.forward 2027-01   # the sum, added to the page
```

Whoever starts from nothing downloads the archive first, `uv run python -m reflexive.market.archive`, and then December as well,
`2026-12 2027-01`.

Nothing is fitted again. The forecasts for the size of moves get what they explain in nats per 1,000 hours, every hour of every
coin alike, and every law that somebody has named costs 1, as in the exam. January to April 2027 count, and a later month leans
on an older past. A coin that is removed counts for as long as it is traded. The books are judged on what they earn day by day,
added up and not compounded. Coins that were listed after November 2026 are in neither.

## What to expect

The same sum for the 36 months before, January 2024 to December 2026, with the strengths as they are in the file:

| A month, in nats per 1,000 hours | Mean | Spread | Lowest | Highest |
| -------------------------------- | ---: | -----: | -----: | ------: |
| One regression, 209 laws         | 58.6 |   19.0 |   18.5 |    92.2 |
| One that reads more              | 77.0 |   19.3 |   38.3 |   112.9 |
| What it has more                 | 18.4 |    8.3 |    4.5 |    46.0 |

- **The one that reads more should win every month.** It did in all 36. If it loses one of the four, something has changed or we
  have fooled ourselves. Its four months should come to 56 to 98 on average, as any four in a row did before.
- **The language model should not win.** In the exam its laws explained a little less than those of a list that reads nothing, and
  both less than one regression. December says the same, and we expect it again.
- These 36 months are no proof by themselves. The regressions learned from 2021 to 2023, but what they read was chosen with the
  months up to May 2025 in sight, and the exam went up to November 2026.

**December 2026** is the first month that came after all choices. It was over when the file was made, so it is a rehearsal and not a
forecast. Everything was done as it will be done for 2027, with August to November as the past and 359 coins:

| December 2026, in nats per 1,000 hours    |     Explained | Coins that it helps |
| ----------------------------------------- | ------------: | ------------------: |
| The regression that reads more            |   94.3 ± 11.6 |                100% |
| One regression, 209 laws                  |   80.1 ± 13.3 |                 99% |
| A fixed list, which reads nothing         |   74.4 ± 13.7 |                 99% |
| The language model of run 4, lines by lot |   70.3 ± 13.9 |                 99% |
| The language model of run 2               |   69.1 ± 13.6 |                 99% |
| Small reader                              |   69.1 ± 14.1 |                 98% |
| Only looks: the clearest line or none     |   62.2 ± 12.8 |                 94% |

The errors are rough ones, over the five weeks of one month.

**The books** are another matter. Five of sixty are in the file, the best ones of 2021 to 2023:

| What the book looks at                 | Each day's picks are held |
| -------------------------------------- | ------------------------: |
| eager buyers, 3 days                   |                    7 days |
| eager buyers, 14 days                  |                   28 days |
| trend, 28 days, per risk               |                    7 days |
| eager buyers, 14 days                  |                    7 days |
| eager buyers, 3 days                   |                   28 days |

Every day at midnight UTC a book buys the tenth of the 150 most traded coins that its signal puts first and sells the tenth that it
puts last. "Eager buyers" is the share of the turnover in which somebody paid the asked price. A trade costs 0.10%, and funding is
in. In percent of the money on one side:

| A month        |  Mean | Spread | Months that lost |  Worst | December 2026 |
| -------------- | ----: | -----: | ---------------: | -----: | ------------: |
| The five books | +8.3% |   14.0 |          9 of 36 | −28.9% |        −12.1% |
| All 60 books   | +2.6% |    7.4 |         17 of 36 | −12.4% |         −3.2% |
| Bitcoin        | +1.4% |   14.3 |         17 of 36 | −25.4% |        −15.5% |

- **Four months cannot decide this.** If nothing had changed, four months would still lose money about once in eight times. It takes
  about a year before a mean like this one stands two errors above zero. So a good start proves nothing, and a bad one not much.
- **The past flatters them.** The five were chosen on 2021 to 2023 alone. But that we looked at books of this kind at all, and at these
  signals, we decided with the later years in sight.
- **They are fragile.** Without five markets that were no coins, three index futures and two names that belong to shares today, another
  book takes the fifth place, and the years after 2023 bring 87 ± 32% a year instead of 106 ± 29%.
- **Nobody traded them.** The costs are an assumption, and what a real order does to the price of a small coin is not in them. This is
  a simulation, and no advice.

## What has come out

Nothing yet. [The page with the results](https://andreseloysv.github.io/postTrainingPipelineQuant/replay/research.html#forward)
shows every month as soon as it has been judged, whatever it says.
