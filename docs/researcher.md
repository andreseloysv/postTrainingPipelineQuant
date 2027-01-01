# A researcher instead of a trader

The [loop of this project](design.md) teaches a model to trade. This is a second experiment on the same laptop, with the
same model and the same way to learn, on a real market: the model does not trade, it does research. It reads which laws of
the market are known and what they still miss, and names the next law. The months after decide what the law is worth.

**[The results as a page](https://andreseloysv.github.io/postTrainingPipelineQuant/replay/research.html)**, or open `research.html`
on the page that `reflexive` starts. The best forecasts that came out of it, and the model's own, wait for months that nobody had
seen: [Forecasts for 2027](forward.md).

## Why not a trader

**One trade says almost nothing.** On five large coins, hour by hour from 2022 to 2026, the best that we could learn about
the direction of the next 24 hours was worth +0.0005 ± 0.0008 nats, which is nothing. A model that is paid by its trades
there is paid for luck. What can be learned is how large the next moves will be: +0.0454 ± 0.0079 nats, measured in the
same way.

**A law is judged on thousands of hours.** It says what the size of the next hour's move depends on, such as "the
turnover of the last day" or "Monday". Its strength is fitted on four months of past, and then it has to explain the four
months that come after. That takes microseconds, so all 209 laws can be judged for every question, and the model learns
from all of them at once. Nothing has to be sampled.

**It gets harder by itself.** A law that is known explains nothing new, so naming it again pays nothing. The more is
known, the less is left, until the right answer is *none*.

## The market

Every perpetual future that Binance has listed against USDT, hour by hour since 2020, from its public archive: 540 coins
with 16 months of prices or more, 146 of them removed since. Whoever studies only what is still traded studies the
winners. One download of about 700 MB, no account. It ends in November 2026, so that everybody gets the same numbers.

A **world** is one coin, four months of past and the four months after them. Hours in which nobody traded do not count:
the archive goes on writing bars for most coins that were removed, all at the last price, and a dead coin looks like a
very calm one.

| Part    | Coins | Months to judge               | What for                                  |
| ------- | ----: | ----------------------------- | ----------------------------------------- |
| Lessons |   117 | January 2021 to December 2023 | to learn                                  |
| Gate    |    53 | January 2024 to May 2025      | to decide which state of the model counts |
| Exam    |    84 | June 2025 to November 2026    | taken once by every run                   |

No coin and no month is in two parts. Which part a coin belongs to follows from its name alone. The numbers count the coins
that were really traded for long enough within the months of their part. The exam begins after the language model was
published, so it cannot have read about those months. One more part of the exam is a market of another kind: 28 shares,
metals, energies and funds that the same exchange has traded around the clock since 2026. No lesson and no gate has one.

## A law and its pay

A law is a quantity, a span and a use: 17 quantities (the size of its moves, its turnover, the trend of all coins …) over
6 spans from three hours to two weeks, used plainly or as the distance from the usual on either side, and 5 clocks. That
makes 209. Every quantity is read in units of its own last month, so that a strength means the same for bitcoin and for
a coin that few people trade.

The size of a move is described by a Student t with three degrees of freedom, whose width depends on the known laws. What
a law pays is the log-likelihood that it adds in the later months, in nats per 1,000 hours, less 1 for every law.

## Where research starts

**From nothing.** What four months of a coin say has to be weighed against what usually pays on other coins. Four months
are little on purpose. This is what a next law pays at the gate, for a small reader that has learned to do both, a rule
that only looks (it names what stands out most in the notes) and a list that only remembers (what paid most in the lessons):

| Months of past | Small reader | Only looks | Only remembers | Tries all 209 | Best in hindsight | Reader over looking | Reader over remembering |
| -------------: | -----------: | ---------: | -------------: | ------------: | ----------------: | ------------------: | ----------------------: |
|              2 |   5.93, 6.08 | 4.23, 4.74 |     5.96, 6.17 |          3.55 |              8.30 |        +1.52 ± 0.61 |            -0.06 ± 0.19 |
|              3 |   6.25, 5.99 | 4.88, 5.33 |     6.14, 6.17 |          4.43 |              8.38 |        +1.01 ± 0.43 |            -0.04 ± 0.15 |
|          **4** |   6.44, 6.45 | 6.06, 6.04 |     6.06, 6.10 |          5.30 |              8.32 |        +0.40 ± 0.22 |            +0.37 ± 0.13 |
|              6 |   6.52, 6.48 | 6.20, 6.18 |     6.00, 5.98 |          5.41 |              8.35 |        +0.30 ± 0.25 |            +0.51 ± 0.14 |
|             12 |   7.35, 7.33 | 7.21, 7.20 |     6.31, 6.40 |          6.91 |              8.71 |        +0.14 ± 0.09 |            +0.99 ± 0.16 |

Two numbers are two runs with other lessons, on 160 worlds of the gate. With two or three months nobody needs to look, a good
list is enough. With a year nobody needs experience: who takes what stands out most does nearly as well.

**Where one regression ends.** The first thing that anybody in the field would try is one regression: all 209 laws at
once, fitted on the coins and months of the lessons and taken to a new coin as they are. It is hard to beat. At the gate it
explains 54 nats per 1,000 hours of a new coin. Nobody who looks for laws in four months of that coin gets as far, not even
with the later months in hand (53, and 46 after the price of the laws). Once it is known, nothing is left to find among these
laws on a coin.

It is not the last word either. A regression that reads more than laws explains 16 more at the gate, see
[below](#a-regression-that-reads-more). It came after the runs, which start from the smaller one.

So the regression is the **house model** here. In 40% of the lessons and in half of the exam it is known from the start, and
a law only counts for what it explains on top. That leaves three tests: a coin, where the right answer is *none*; a coin in whose
prices somebody has hidden a law; and markets for which the regression was never made.

## What the model reads and answers

```
Laws that are known:
- one regression for all coins
- day plain height of its bars

What can be read, and what the known laws still miss when it is high (+ larger moves, - smaller moves, from 0 to 9), the most first:
K. its turnover: hours +2 day +5 week +3, either hours +1 day 0 week -2
C. the clock, Monday: -4
W. size of bitcoin's moves: hours +3 day +2 week 0, either hours 0 day -1 week 0
...

Name the next law: span, use, letter. Or none.
```

- **No coin and no date.** It cannot remember what happened then.
- **Letters are drawn anew for every question.** With the names in the answers a small model only ever named what had paid
  before. In our first trial it never once said "Monday", however clearly the notes showed it.
- **Half of the names are made up.** In the lessons many quantities are called "speed of fresh bridges" or "large deposits
  in Seoul", so a name that it has never met is nothing unusual.
- **The notes are a rough look.** They show half of the laws, in steps of one digit, and the line with the clearest law
  comes first.

## Lessons

5,120 questions from 641 worlds, 16 in every step. What is known in a question was found by somebody who often takes the
best law on the past, sometimes one of the best twelve and sometimes any. Four things are mixed in:

- **The house model** is known in 40% of the worlds.
- **Invented laws.** In half of the worlds somebody has put one or two laws into the real moves. So every kind of law pays
  at times, and the model has to read the notes instead of repeating what usually pays.
- **Shuffled prices.** In 15% of the worlds the weeks are in another order. No law can be true there, and the right
  answer is *none*.
- **Missing lines.** Every question shows other quantities. Four of them, all about single trades, are in no lesson.

The model learns the probability of every answer in one pass, as in [the trading loop](design.md#4-learning), towards
p\* ~ prior × exp(pay / charge).

## The gate

Every 80 steps the average of the last states answers 400 questions about other coins and later months: two about each of
100 coins from nothing and 40 after the house model, 60 with a hidden law and 60 with shuffled prices. It replaces the
champion only if it earns more at a level of certainty that gets stricter with every look, names at least 40% of the hidden
laws, says *none* to at least 70% of the shuffled prices and keeps to the format. The first champion is no model. It is the
better one of two simple rules: the list that only remembers and the rule that only looks.

## Results

Three runs of 320 steps with other lessons, 36 to 40 minutes each with the exam. A fourth one has a
[part of its own](#the-lines-in-an-order-by-lot).

### The gate

|       |  Start | Step 80 |    160 |    240 |    320 |             The gate |
| ----- | -----: | ------: | -----: | -----: | -----: | -------------------: |
| Run 1 | −0.125 |  +0.237 | +0.302 | +0.300 | +0.317 |   refused four times |
| Run 2 | −0.125 |  +0.263 | +0.282 | +0.304 | +0.315 | promoted at step 320 |
| Run 3 | −0.125 |  +0.287 | +0.297 | +0.307 | +0.309 |   refused four times |

1 would be the best law every time. The rule that only looks gets +0.268, the list that only remembers +0.158, and whoever tries all
209 laws on the past +0.070. Every run ends about 0.05 above the better rule. That is so little that the gate could be sure of it
only once in twelve looks. Runs 1 and 3 took the exam with their last state, which no gate had let through.

### The exam

What the next law pays, in nats per 1,000 hours:

| Who names the next law                | From nothing | More than the model | After the regression | Says none to shuffled prices |
| ------------------------------------- | -----------: | ------------------: | -------------------: | ---------------------------: |
| The model                             |         7.89 |                     |         +0.10 ± 0.07 |                          98% |
| Small reader                          |         8.20 |        +0.31 ± 0.11 |         −0.09 ± 0.09 |                          86% |
| Only looks: the clearest line or none |         7.87 |        −0.02 ± 0.19 |         −0.08 ± 0.11 |                          82% |
| Only remembers: a fixed list          |         8.18 |        +0.29 ± 0.15 |          0.00 ± 0.00 |                          50% |
| Tries all 209 on the past             |         7.21 |        −0.68 ± 0.15 |         −1.81 ± 0.32 |                          26% |
| Best in hindsight                     |        10.43 |        +2.54 ± 0.25 |         +1.89 ± 0.31 |                         100% |

From nothing the model does as well as one number that somebody reads off the notes, and a little worse than the small reader and
the list. After the regression nobody finds anything. The model is the best at one thing: it says *none* when nothing is there.

Does it tell a law that lasts from luck? Take two laws that look true on the four months of past, of which one pays later and the
other does not. 50% is a coin that is tossed:

| Points at the law that lasts | From nothing | After the regression |
| ---------------------------- | -----------: | -------------------: |
| The past itself              |      61% ± 2 |              54% ± 5 |
| The model                    |      66% ± 1 |              57% ± 3 |
| Small reader                 |      70% ± 1 |              50% ± 2 |
| Only remembers: a fixed list |      70% ± 1 |              56% ± 4 |

So it has learned something about what lasts, 5.9 ± 1.3 points more than the past says. A list that reads nothing has learned more.

Now each of them works alone until it says none. What the laws explain counts, less 1 for each:

| Alone until it says none                |      Coins | after the regression | Shares, metals, funds | after the regression |
| --------------------------------------- | ---------: | -------------------: | --------------------: | -------------------: |
| The model                               | 45.7 ± 2.9 |           +0.1 ± 0.3 |           183.8 ± 8.0 |          +68.2 ± 4.6 |
| Small reader                            | 46.1 ± 3.3 |           −0.2 ± 0.4 |           185.6 ± 8.2 |          +65.5 ± 4.8 |
| Only looks: the clearest line or none   | 42.6 ± 2.8 |           −0.9 ± 0.9 |           184.0 ± 8.5 |          +64.2 ± 4.8 |
| Only remembers: a fixed list            | 47.4 ± 3.4 |            0.0 ± 0.0 |           182.7 ± 7.7 |            0.0 ± 0.0 |
| Tries all 209 on the past               | 34.7 ± 3.5 |          −16.2 ± 2.1 |           180.7 ± 8.3 |          +49.2 ± 6.1 |
| Best in hindsight                       | 54.6 ± 3.8 |           +5.3 ± 1.2 |           206.6 ± 8.7 |          +91.8 ± 5.5 |
| One regression for all coins            | 56.2 ± 2.6 |                      |           114.5 ± 4.1 |                      |
| A regression from their own four months |            |                      |           201.1 ± 8.0 |          +86.6 ± 4.6 |

On coins the regression wins, and on top of it there is nothing. Shares, metals and funds are another kind of market, and there
much is left on top of it. At first we took this for the place where a researcher is needed. Then we made the last row: a
regression from the four months of these 28 markets, which knows nothing of the months after. It explains more than anybody who
names laws. These markets all have the same months, so this is one observation, and its errors are too small.

### Hidden laws

How often the right quantity is named when somebody has hidden a law of strength 0.15, 0.3, 0.45 or 0.6:

| A law about                 |        The model |      Small reader |       Only looks |    Tries all 209 |
| --------------------------- | ---------------: | ----------------: | ---------------: | ---------------: |
| the clock                   | 42, 91, 98, 100% | 76, 97, 100, 100% | 22, 88, 98, 100% | 62, 88, 95, 100% |
| turnover                    |  19, 47, 48, 42% |   16, 44, 46, 47% |  22, 52, 52, 50% |  57, 85, 93, 90% |
| a column that no lesson had |  13, 44, 42, 43% |   21, 54, 45, 47% |  26, 55, 50, 52% |  52, 88, 90, 90% |

The notes show half of the laws, so whoever tries all of them finds more. And the right quantity is not yet the right law: with a strong
law about turnover or a new column, what the model names pays 64% of the best law, what stands out most in the notes 86%.

### What it reads

The last control came after the three runs, on run 2, the only one whose state had been saved. The questions and the model are the
same, only the notes are changed:

| Notes                                | Real coins | Strong hidden laws | Names the first line | Says none to shuffled prices | Small reader, real coins | Small reader, hidden laws |
| ------------------------------------ | ---------: | -----------------: | -------------------: | ---------------------------: | -----------------------: | ------------------------: |
| As they are, the clearest line first |        8.0 |               63.6 |                  94% |                          99% |                      8.2 |                      72.7 |
| Lines in an order by lot             |        1.6 |                9.4 |                  79% |                          98% |                      7.3 |                      54.8 |
| The least clear line first           |       −0.2 |               −1.0 |                  86% |                          99% |                      7.7 |                      58.2 |
| All digits 0, same order             |        0.0 |                0.0 |           names none |                         100% |                      7.9 |                       0.0 |

**The digits tell it whether there is something, and the place tells it what.** With all digits at 0 it never names a law. With the
lines in another order it still tells shuffled prices from real ones, and then it names the line that happens to stand first. The
notes promise the clearest line first, and the model takes their word for it. The small reader loses far less. So we had put a good
part of the answer into the notes, and the model had found the short way. From now on every exam has this control, and the state
that takes the exam is always saved.

### The lines in an order by lot

So a fourth run got the lessons of run 1 with the lines of every question in an order by lot, in lessons, gate and exam. Its notes
do not promise any order. Others who let a model put a list in order do the same, for example
[RankVicuna](https://arxiv.org/abs/2309.15088).

|                                                 | Runs 1 to 3, the clearest line first |            Run 4, lines by lot |
| ----------------------------------------------- | -----------------------------------: | -----------------------------: |
| Score at the gate, steps 80, 160, 240, 320      |       +0.262, +0.294, +0.304, +0.313 | +0.220, +0.262, +0.294, +0.295 |
| Hidden laws found at the gate in the end        |                                  74% |                            38% |
| Exam: what the next law pays, from nothing      |                                 7.89 |                           7.77 |
| Exam: after the regression                      |                                +0.10 |                          +0.10 |
| Says none to shuffled prices                    |                                  98% |                            94% |
| Strong hidden laws: names the right quantity    |                                  44% |                            14% |
| Strong hidden laws: what it names pays, of 91.1 |                                 58.3 |                           56.5 |
| The same with the lines in the other order      |                          8.5 (run 2) |                           52.4 |
| Every quantity has an invented name             |                                 7.76 |                           6.33 |

The short way is closed. Run 4 earns about the same in either order, so it reads the digits, and with all of them at 0 it names no
law. It hits the right quantity less often, but then it names a neighbour that pays nearly as much. And it leans more on the names
that it knows. **On real coins nothing has changed:** its next law pays 0.10 ± 0.13 more than that of run 1, which had the same
lessons, and 0.44 ± 0.15 less than the list that reads nothing. So the place of the line was not what held the model back.

The gate refused run 4 four times. It counts every look at its questions, also those of the three runs before, so its bar was higher
by then. But with 38% of the hidden laws found, run 4 would have failed at the first look, too.

### What follows

As a measuring stick it works: the same questions, rivals and controls say the same in four runs. As a researcher the model is not
needed here. What it knows about laws that last fits into a list, and one regression explains more than all of them. If a model is
to win here, it needs something to read that does not fit into a column of numbers, such as what the exchange announces, and it may
have to be a larger one, see [what others have found](#what-others-have-found). The first step of that
[found nothing](#what-exchanges-announce).

## A regression that reads more

The house model reads 209 laws. Nothing but habit says that a regression has to stop there. This one reads 213 numbers more, and
all of its strengths are fitted together on the same lessons:

- **every hour of the week** in New York, 168 of them, in place of our five clocks,
- **funding**, what longs pay to shorts, of the coin and of all coins,
- **the days of big news**: the hour in which the Fed decides or US inflation comes out, the three after it and the day before,
- **averages that fade.** A law is an average over a fixed span, so it forgets an hour all at once. Here the last moves fade in one
  to 64 hours, falls and rises apart, next to the hours since the last jump, the age of the coin and this month against three.

| What the regression reads | Explains at the gate | More than the laws alone | Left out of everything |
| ------------------------- | -------------------: | -----------------------: | ---------------------: |
| The 209 laws              |           54.2 ± 4.1 |                          |                        |
| and averages that fade    |           65.2 ± 4.5 |              +11.0 ± 2.1 |            −10.8 ± 2.1 |
| and every hour of the week |          57.4 ± 4.2 |               +3.2 ± 0.6 |             −3.5 ± 0.4 |
| and the days of big news  |           55.7 ± 4.3 |               +1.5 ± 0.4 |             −1.3 ± 0.4 |
| and funding               |           55.1 ± 4.2 |               +1.0 ± 0.4 |             −0.1 ± 0.1 |
| Everything                |       **70.4 ± 4.7** |          **+16.2 ± 2.3** |                        |

Two thirds of the gain are averages that fade. Funding adds nothing that the others do not say already. It stays in because it was
in when the exam was opened.

All of this was chosen at the gate. Then the exam was opened for it once: **73.7 ± 4.1 instead of 56.2 ± 2.6**, which is 17.5 ± 2.5
more, in all eight pieces of two months and in 79 of 80 worlds. So the yardstick that the three runs were measured with was a weak
one. The model explains 45.7 when it works alone.

**Is there more in these numbers?** We looked twice, on the side, and the code is not part of the project:

- *Trees.* Gradient boosting over all 422 readings, on top of the regression, finds nothing on the lessons that decide how many
  trees to take (−0.1), and +0.4 ± 0.1 at the gate.
- *Invented formulas.* A search wrote 7,500 formulas over the raw hours of the coin, of bitcoin and of all coins, first by lot and
  then from the best ones. Three of them hold in later months and say different things. Together they bring +0.7 ± 0.3 at the gate.

A language model that writes formulas would have to beat that search, and there is less than one nat to win where the regression
took sixteen. We trained one all the same, [below](#a-model-that-writes-formulas).

## Two more tries, both on the side

Two questions were still open on this page, so we tried them on January 1, 2027. The code is not part of the project, and the exam
stayed closed.

### What exchanges announce

If the next law is not in the numbers, it may be in something that the regression does not read.
[TickListing](https://github.com/ticklisting/crypto-exchange-listings) keeps a public list of 4,702 posts since 2017 in which an
exchange says that it lists or removes a coin, with the coin, the kind and the time (CC BY 4.0). It holds no texts. Before fetching
any we asked, without a model: does it help to know that there was a post?

It does not. When a coin is listed in Korea or in the US, or when Binance removes it, its moves in that hour are 5 to 10 times as
large as expected. One hour later the regression has seen most of that. Knowing the posts adds 0.001 ± 0.005 nats per 1,000 hours,
judged on 155 of them from 2024 to May 2025. Even somebody who knew how strong the day after every single post would be could add only
0.004, where the regression that reads more had added 16. So we left the texts where they are.

On the way we met a direction. After a listing on Upbit or Bithumb a coin falls against all others by about 5% in a day. We made it a
rule: sell the coin's future at the end of that hour, buy all coins, and close both a day later, with costs that we assumed and the
funding as it was paid.

| Posts from                                 | Trades |  Left per trade | Worst trade |
| ------------------------------------------ | -----: | --------------: | ----------: |
| 2021 to 2023                               |     61 |     +4.3 ± 1.1% |        −23% |
| 2024 to May 2025                           |     94 |     +2.2 ± 1.7% |       −105% |
| June 2025 to November 2026, looked at once |    148 | **+0.8 ± 2.5%** |       −325% |
| December 2026                              |     22 |   −11.1 ± 12.5% |       −316% |

Seven trades in ten win, and then one loses three times the stake. That is no edge. Holding longer did better in the first three
periods, most of all a week (+6.9 ± 2.4%, +3.6 ± 1.9% and +4.2 ± 2.5%), but that is one of a dozen variants that we looked at. Only new
months can say more.

### A model that writes formulas

Models with one to four billion weights wrote better programs after they had learned from their own search, in
[EvoTune](https://arxiv.org/abs/2504.05108). Does ours, with 0.6 billion, write better formulas than an ordinary search?

Everybody may try 1,344 formulas and starts from the same 64 by lot. A mark is what a formula alone explains on the coins and years of
the lessons. The ordinary search changes the best formulas so far and puts pieces of them together. The model reads eight good ones
with their marks and writes the next, and after every round it learns to write the better ones when it is shown worse ones. As it
comes, 1 in 128 of its answers is a formula that can be read. So all arms with a model start from the same one, which has learned to
write formulas and to put pieces together without seeing any real mark. No setting was chosen on these six seeds.

| Who searches                                  | Seeds | Best mark | That formula at the gate |
| --------------------------------------------- | ----: | --------: | -----------------------: |
| By lot                                        |     6 |      44.9 |               39.5 ± 1.6 |
| The model, without learning from marks        |     3 |      48.1 |               42.8 ± 1.3 |
| The model, taught with marks dealt out by lot |     3 |      41.5 |               32.5 ± 1.4 |
| The model, taught with its own marks          |     6 |      51.0 |               45.6 ± 0.6 |
| Ordinary search, as we first wrote it         |     6 |      49.8 |               45.6 ± 0.8 |
| Ordinary search, tuned                        |     6 |  **53.4** |           **50.0 ± 0.4** |
| Half of each                                  |     6 |      53.0 |               48.2 ± 0.5 |

All of it in nats per 1,000 hours. The regression that reads more explains 69.7 on the same hours of the gate.

**Learning works, and it is not needed.** Its own marks help the model in all three seeds that can be compared: +2.7 ± 0.1 in the best
mark and +2.3 ± 0.8 at the gate. With marks dealt out by lot it gets worse. But the tuned search beats it on all six seeds, with half a
minute on the processor instead of five on the graphics chip. The model settles on one family of short formulas and writes variants of
it, while the search goes on building. Half of each is no better than the search alone.

**The rival has to be tuned as hard as the model.** On the first three seeds the model looked like the winner, with 52.3 against 49.3.
Then the ordinary search got 14 settings to choose from, and that turned it around. A greedier way to teach the model got stuck on one
seed of three.

**Where next to nothing is left, a better searcher does worse.** The same game on what the regression that reads more leaves over: at
the gate the best formula by lot pays −0.18 ± 0.25, that of the first search −0.39 ± 0.22, that of the tuned one −0.59 ± 0.22 (four
seeds each) and that of the model −0.53 ± 0.07 (two seeds). Little but noise is left there, and who searches better finds more of it.

The first form of this game was ten formulas, one after another. By lot and the ordinary search came out level in it (50.1 and 50.2 at
the gate, four seeds), so it could not tell a good searcher from a bad one. We dropped it before the model had finished it once.

## What others have found

On January 1, 2027 we went through papers and public code to see whether somebody has solved this. We found nobody who shows a
language model that explains a market better than a plain regression over the same numbers. What they do show:

- **It writes formulas about as well as a genetic search.** [One comparison](https://github.com/Aroesler1/Alpha-Factor-Mining-Framework)
  gives a loop with a large model a rank correlation of 0.0101 on the years 2018 to 2025, a genetic search 0.0081 and formulas by
  lot 0.0005, and the first two cannot be told apart (p = 0.46). In [FactorBench](https://arxiv.org/abs/2610.06947) no kind of method
  wins everywhere. Its best agent gets 0.0253, a fixed list of 101 formulas 0.0238.
- **Small models can learn to search.** Models with one to four billion weights wrote better programs after they had learned from
  their own search, in [EvoTune](https://arxiv.org/abs/2504.05108). For laws of physics a trained model together with a search beats
  the usual search, and the model alone stays behind it, in [SymbolicLM](https://arxiv.org/abs/2609.33594).
- **Text helps large models.** In [Context is Key](https://arxiv.org/abs/2410.18959) the error of a model with 405 billion weights
  falls by 67% when it reads the text that belongs to a series. A model with half a billion, about the size of ours, gets worse.
- **Who proposes should not judge.** [A referee that was frozen beforehand](https://arxiv.org/abs/2609.27051) lets 5 to 11 times fewer
  weak factors through than leaky ones. That is what the gate, the exam and the [frozen forecasts](forward.md) are for.

## What went wrong on the way

- **Counting every sixth hour.** Our first pilots judged a law on a sample of the hours to save time. A law about the clock
  repeats every 12 hours, so the sample always met it at the same point, and a false law looked true. Now every hour counts.
- **Dead coins as calm coins.** 6 of the first 30 worlds at the gate and 9 of 60 in the exam held hours of a coin that had
  been removed already. A price that stands still is easy to explain, and the best law seemed to pay up to twice as much there.
- **Notes that hid half of the answers.** They first showed a third of the laws. When a hidden law was one of those shown, its
  line stood out most in 82% to 94% of the cases, otherwise in 16% to 29%. Nobody could have read it there.
- **A question that one number answers.** The first version gave a year of past. One seed of it went all the way to the exam,
  and the laws that the model named paid less than the fixed list (6.8 against 7.0). At the gate we then found two reasons.
  Lines with the same digit stood in an order drawn by lot, and with a year of past the rule that only looks does as well as
  anything that can be learned. Now the order is exact and the past is short.
- **A game beside the regression.** Only then did we measure what one regression explains. It made most of the first version
  pointless, and the house model is what came of it.

All changes rest on the months of the lessons and the gate alone, and the three runs above were started again after the last
one. But this exam is not untouched: one seed of an earlier version has taken it, and we had seen what the other methods earn
in it. The shares, metals and funds were in that first exam, too, without the house model. The regression from their own months
and the comparison of two laws are younger than the runs and were made with the exam open. So was the control with the lines.

## Limits

- **It earns no money.** The model learns how large moves will be, not where they go. That helps to size a position, and
  nothing here trades.
- **It is not the better tool.** An ordinary regression explains more, on coins and on shares.
- **It takes the short way if there is one.** Three runs learned to follow the place of a line. The fourth could not, and it is no
  better on real coins.
- **Hidden laws have the form of the list.** A law that acts a day late, or comes and goes, was never hidden.
- **The world is small.** There are 209 laws, and a computer tries them all in a tenth of a second. What can be learned here
  is which of them will last, not how to search faster.
- **It invents nothing.** It names a law from a list, and the notes hold a rough look at half of that list.
- **Few months.** Coins move together, so the exam has only eight observations that are really apart, one for every two
  months. The shares and metals have one.

## Run it

```bash
uv run python -m reflexive.market.archive     # once, about 700 MB, half an hour
uv run reflexive research                     # the language model, about 40 minutes
uv run reflexive research --mixed             # the same with the lines of the notes in an order by lot
uv run reflexive research --learner numbers   # a small reader in its place, a few minutes
uv run python -m reflexive.research.pooled    # the two regressions and what each kind of reading is worth, two minutes
uv run python -m reflexive.research.report    # gathers the runs for the page
```
