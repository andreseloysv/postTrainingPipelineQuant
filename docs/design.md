# Design notes

For readers who know quant research or reinforcement learning and want to check the reasoning.
Where a number says *(measure: name)*, `uv run python benchmarks/measure.py name` prints it again.

## 1. A market with a known answer comes first

On real prices a flat learning curve has two explanations: there is no edge, or the pipeline is broken.
Nobody can tell which. The arena removes the second one. It plants three edges and one state without any:

| State   | What happens                      | What earns  |
| ------- | --------------------------------- | ----------- |
| trend   | a persistent drift                | momentum    |
| range   | a pull back to an anchor          | reversion   |
| squeeze | volatility dries up, then a break | breakout    |
| noise   | nothing to predict                | staying out |

Told the hidden state, the best orders earn +0.349 per window. The best single order for everything earns
+0.071 *(measure: words)*. The distance between the two is what there is to learn.

**The market answers.** When a policy is promoted, the edges it harvested shrink, and some of its setups turn
into traps that only volume gives away. Edges that nobody trades recover. This is a model of crowding, not
an estimate of it: the rate of decay is a setting. Its job is to keep the benchmark from saturating, and to
show what happens to a champion that stops learning.

**The first market is easy, the next ones are not.** A person who has read the instructions can write ten lines that
trade what the words of the snapshot point at, with a quarter of the size where the words are weak. In the first market
these ten lines earn more than the trained language model. Then the market answers, and they keep walking into its traps
*(measure: byhand)*:

| Run with seed 12, reward in market           | 0      | 1      | 2      | 3      | 4      | 5      |
| -------------------------------------------- | ------ | ------ | ------ | ------ | ------ | ------ |
| ten lines written by hand, never updated     | +0.185 | +0.066 | −0.051 | −0.085 | −0.123 | −0.177 |
| the same, out at low volume, half the size   | +0.109 | +0.136 | +0.072 | +0.093 | +0.084 | +0.047 |
| the language model                           | +0.147 | +0.116 | +0.037 | +0.073 | +0.086 | +0.037 |
| best possible                                | +0.362 | +0.273 | +0.184 | +0.200 | +0.179 | +0.134 |

The second row is what a person can add who has understood the traps. It is the best of four versions, chosen on these
same windows, and it keeps up with the model. With seed 11 it is ahead at first, +0.117 against +0.057 in market 1, and
level in market 2, +0.099 against +0.096. So the point of the model is not that nobody else could do this. It found
[that line about volume](#4-learning) without being told that there is one to find.

Four runs of the language model are recorded: seeds 12 and 11, each before and after
[one change to the training](#4-learning). Where nothing else is said, these notes mean the runs after the change.

## 2. What the model reads

**No ticker, no date, no price level.** Language models have read about every famous crash, and agents that
look good on past prices lose most of it after their training cutoff
([Look-Ahead-Bench](https://arxiv.org/pdf/2601.13770), [BlindTrade](https://arxiv.org/html/2603.17692)).
A window is described by scale-free numbers only.

**Numbers with their meaning in words.** To a 0.6B model `0.53` is four characters. It has read "moves revert"
many times. So each number comes with one of five phrases that compare it with other training windows. Little
is lost: rounding three numbers to five steps keeps +0.258 of the +0.349, or 74% *(measure: words)*. In a supervised
test with the right answers, the model picked the right strategy in half of the windows after 10 updates with
words, and not at all with neutral ranks ("low", "high").

**Some contexts have lost a rule.** An order only counts with `is_done`. In a quarter of the tasks the
instructions look like a compacted summary that no longer mentions it. A prompted model can lose that rule.
A trained one has it in its weights. The exam measures both cases.

The desk answers an order without `is_done` with "order staged, not finished", so a second turn can still save it.
That makes the share of finished orders an easy test. The harder one is the first order alone, before anything can
remind the model. I let the eleven saved champions take their exams again: with the rule in context, every first order
was complete. Without it, ten of them still reached 100% and the last one of seed 12 reached 95 to 98%. (Their adapters
are not in the repository.) In the sampled answers of the training it is 71 to 98% after step 40, and the two cases take
turns in being ahead *(measure: rule)*.

## 3. Reward

    reward = (sum(x) - 0.15 * sum(x^2)) / sqrt(24)        x = net result per hour, in units of volatility

- Fees are 4 basis points per trade, plus slippage that grows with volatility.
- The second term charges for risk. Doubling a bet does not double the reward, and the best size is
  proportional to edge over variance. Raw profit would teach the model to gamble.
- Staying out earns 0. An order that is never finished costs 1, so failing never pays.
- In the arena one decision is traded on many independent futures and averaged. A simulator can replay a
  moment, a real market cannot, so on real prices there is exactly one.

## 4. Learning

**Compared with the group, not with zero.** Every window is answered several times, and only the distance to the
group's average trains the model (GRPO). What the window did to everybody cancels. With random decisions that is 5% of
the reward's variance in the arena and 22% on real prices *(measure: baseline)*. It grows as the policy makes up its
mind: in the two older recordings from 13 or 14% in the first quarter to between 20 and 50% after that. In the two newer
ones it stays between 13 and 18%, because those policies keep trying everything. The distance is not divided by the
group's spread: a window where the choice hardly matters should teach little.

**A warm start without knowledge.** The untrained model finishes 1% of its orders, because it writes the call in
another format. So it first sees well-formed calls whose every decision is drawn at random. Skill that shows up
later can only come from reward. Each strategy appears equally often in every batch: when an early version left
reversion at 3%, reinforcement learning never found out when it pays.

**A charge for drifting.** The policy pays for every nat it moves away from the warm start. As the warm start is
undecided, this acts as a bonus for staying undecided until the evidence is in.

| Charge | Promotions in 300 steps | Entropy at the end | Learning champion | First champion, frozen |
| ------ | ----------------------- | ------------------ | ----------------- | ---------------------- |
| 0      | 3.7                     | 0.41               | +0.066            | −0.001                 |
| 0.02   | 3.0                     | 0.50               | +0.056            | +0.002                 |
| 0.05   | 4.0                     | 0.70               | +0.053            | −0.003                 |
| 0.1    | 2.3                     | 0.87               | +0.055            | −0.013                 |

Fast policy, means over three seeds, reward in the last market generation *(measure: drift)*. More promotions
also mean a harder market, so compare within a row, not between rows. In every row the champion that stopped
learning has lost its whole edge. The fast policy learns with any charge.

The language model needs it for two reasons. One is the credit described next. The other is its language. In the older
run with seed 11 some answers go astray in one step out of seven, up to 12 of the 72: they repeat a word, or invent
parts of a call. Such an answer can be 100 nats away from the warm start and pays 10 for it, about twenty times what a
good order earns. Step 125 of that recording shows a case under *Answers*.

**A strategy has to survive until it can be used.** A language model cannot tell windows apart at first, so every
strategy is judged by its average over all of them. Reversion is right in a range and a disaster in a squeeze.
On average it loses, the usual credit drops it within a few steps, and then there is nothing left to learn from.

|                                            | momentum | reversion | breakout | staying out |
| ------------------------------------------ | -------- | --------- | -------- | ----------- |
| earns on average                           | −0.07    | −0.64     | −0.09    | 0           |
| where a blind policy settles, usual credit | 25%      | 0.1%      | 21%      | 53%         |
| where it settles with softmax credit       | 16%      | 25%       | 35%      | 25%         |

*(measure: credit)* The language model therefore gets a softmax over the rewards of its group as credit. It asks in
which windows an answer is the best one, not what it earns on average. With the charge for drifting there is one
best policy p\*, and this credit follows the gradient of KL(p\* ‖ p) instead of KL(p ‖ p\*): it covers everything that
is right somewhere. The idea is the one behind [MPO](https://arxiv.org/abs/1806.06920), and the collapse it prevents
is described in [FlowRL](https://arxiv.org/abs/2509.15207). The price is that noisy rewards favour volatile
answers. So it is used where a decision is averaged over 64 futures, and not on real prices.

**Two things this credit cannot see.** It compares the answers to one window with each other. What nobody tries and
what everybody does stay invisible. The first run with seed 12 shows both:

- A strategy can still die out. Between steps 40 and 43 momentum fell from 33 of the 72 answers to none, and what
  nobody tries earns no credit. From then on the model traded trends with breakouts. The best breakout earns +0.38
  there and the best momentum order +0.47 *(measure: credit)*, so the total hardly shows what is missing.
- A shared habit is free. From step 116 to 181 no answer mentioned volume any more, which is about 20 nats away from
  the warm start. All answers paid the same for it, so the comparison did not notice. The gate did, because its limit
  on drift is absolute: it refused steps 120 and 160 for this, too. In the first market volume decides nothing. Later
  it is what gives a trap away.

**So the warm start writes one of the six answers.** It still tries every strategy, and next to its answer a shared
habit has a price. The answers now come from a mixture q of both, so the softmax weighs them by p\*/q. Credit is the
share that p\* gives an answer minus the share that p gives it, both estimated from the same six answers. It vanishes
for all of them once p is p\*, whoever wrote them. Importance sampling calls this a
[defensive mixture](https://doi.org/10.1080/01621459.2000.10473909): the warm start is at most six times as likely as
the mixture to write an answer, so no single answer can blow up the weights.

This is where a policy that cannot tell windows apart settles on the market's real rewards *(measure: guests)*. The
shares are not quite those of the exact calculation above, because six answers are a small sample:

|                                                | momentum | reversion | breakout | staying out |
| ---------------------------------------------- | -------- | --------- | -------- | ----------- |
| all answers its own, from an even start        | 16.0%    | 18.5%     | 36.2%    | 29.2%       |
| all answers its own, after two have died out   | 0.0%     | 0.0%      | 46.3%    | 53.7%       |
| one by the warm start, from an even start      | 16.2%    | 19.5%     | 35.9%    | 28.4%       |
| one by the warm start, after two have died out | 16.2%    | 19.5%     | 35.9%    | 28.4%       |

The same seed again, with nothing else changed:

| Seed 12, 360 steps                                             | Before    | One answer by the warm start |
| -------------------------------------------------------------- | --------- | ---------------------------- |
| momentum in the model's own answers, from step 61 on           | 0%        | 15 to 23%                    |
| own answers that mention volume, lowest 20 steps               | 0%        | 99%                          |
| drift from the warm start, highest exam                        | 21.8 nats | 2.3 nats                     |
| exam at step 80, on the same windows                           | +0.026    | +0.147                       |
| promotions                                                     | 2         | 5                            |
| one step, median                                               | 19 s      | 34 s                         |

The gain at step 80 is 0.122 ± 0.029. Most of it comes from ranges: the new policy picked reversion in 67 of the 96,
the old one in 30. Then the two last champions traded in each other's last market. The new one earned more in both,
+0.083 against +0.045 where the market had adapted to the old one, and +0.050 against −0.020 where it had adapted to
the new one. That comparison needs the saved adapters, which are not in the repository.

**A second seed takes another path to the same place.** This is the new training once more with seed 11, so with other
windows, another warm start and other random numbers:

| After the change, 360 steps                          | Seed 12   | Seed 11   |
| ---------------------------------------------------- | --------- | --------- |
| promotions                                           | 5         | 3         |
| first promotion, at step                             | 80        | 120       |
| momentum in the model's own answers, from step 61 on | 15 to 23% | 14 to 27% |
| momentum in the trends of the last exam              | 0%        | 73%       |
| stays out of traps, last exam                        | 97%       | 90%       |
| stays out of real setups, last exam                  | 11%       | 2%        |
| last market, champion that kept learning             | +0.037    | +0.031    |
| last market, first champion, frozen                  | −0.051    | −0.109    |

With seed 11 the last market opened at the last step, so its champion had not trained there yet. On the way, two exams
fell below zero. At step 320 the averaged weights had taken up reversion in 71 windows where it does not pay, and the
exam went from +0.068 to −0.021. The gate refused it. At step 360 the exam reached +0.096, the best of that market.

**With seed 11 there was less to repair.** Momentum had never died out there. In its last exam, at step 240, the older
run earned +0.100 on 192 windows. On the same windows the new run's last champion earns 0.027 ± 0.014 less, in a market
that it never trained in. (That comparison needs the saved adapters, too.) So the change is an insurance against losing
a strategy. It is no shortcut.

What these runs do not show:

- That it learns faster. With seed 12 the first promotion came 160 steps earlier than before the change, with seed 11
  it came 60 steps later.
- That it brings momentum into the exams. With seed 12 they trade trends with breakouts, before the change and after it.
  With seed 11 the last exam of both versions prefers momentum.
- That it is free. A step takes longer, because sampling runs twice and the model keeps using its second turn. Its
  sampled answers also earn less than those of the older run, since they keep trying everything. Exams take the most
  likely answer.
- How much of it is luck. Two seeds agree on the traps below, but two runs are no statistics.

**It learned to see the traps.** They exist since the first promotion: setups that look right and turn against the
trade. Only fading volume gives them away. The snapshot names the volume, and nothing tells the model what it means.
These are the shares of windows in which it stays out *(measure: traps)*:

| Exam                                | Traps in it | Out of the traps | Out of the real setups |
| ----------------------------------- | ----------- | ---------------- | ---------------------- |
| seed 12, step 120                   | 23          | 0%               | 0%                     |
| seed 12, step 200                   | 70          | 69%              | 4%                     |
| seed 12, step 360                   | 96          | 97%              | 11%                    |
| seed 11, step 200                   | 43          | 19%              | 17%                    |
| seed 11, step 280                   | 49          | 41%              | 26%                    |
| seed 11, step 360                   | 49          | 90%              | 2%                     |
| seed 12 before the change, step 360 | 63          | 30%              | 29%                    |
| seed 11 before the change, step 240 | 20          | 50%              | 2%                     |

Where both shares are alike, the model stays out at random. It takes a while until they part: about 120 steps with traps
for seed 12 and 200 for seed 11. The older runs ended after 120 and 180 such steps, so they had less time. The one with
seed 11 was on its way without the change, too.

**The same credit makes details visible.** These are the model's answers in all four recorded runs, credited in both
ways. The numbers say how many standard errors lie between the better setting and the other one *(measure: signal)*:

| Better setting, and what it is compared with | Usual credit | Softmax credit |
| -------------------------------------------- | ------------ | -------------- |
| trend: momentum, other strategies            | 17.5         | 20.2           |
| trend: momentum over 96 bars, over 12        | 4.6          | 18.0           |
| range: reversion, other strategies           | 33.4         | 50.1           |
| range: reversion over 96 bars, over 12       | 2.9          | 13.1           |
| squeeze: breakout, other strategies          | 34.8         | 48.0           |
| squeeze: breakout over 48 bars, over 96      | 6.6          | 19.0           |
| noise: staying out, other strategies         | 37.5         | 53.9           |

The usual credit says little about which lookback pays. A single reversion in a squeeze costs 1.5 and moves the average
of its whole group, and that hides differences of 0.1 between good orders. Softmax credit only asks which answer is
best.

**A slow start and an average.** One update can change a small model's mind. In a test run the exam fell from +0.03
at step 25 to −0.10 at step 50, while the reward during training kept rising: the most likely answer to a squeeze
had moved from breakout to reversion. Such changes are not random. The mix of strategies swings with a period of
about eleven steps, because the optimiser overshoots. So the learning rate grows over the first 20 steps, and exams
and champions use a running average over about ten, which cancels most of a swing. The average starts anew after a
promotion, so that it does not drag the old market along. The fast policy needs neither, and a hosted service cannot
average weights.

The newest weights can also break for a moment. At steps 358 and 359 of the first run with seed 12 two thirds of the
answers contained a call that nobody can read, for example with a comma in the place of a colon. At step 360 all of
them were fine again. The average finished every order in the exam of that step.

**Grading every order instead of a few answers** *(settings `orders`)*. What the model decides is short: a strategy, a
lookback and a size, or to stay out. That makes 49 orders, and the market of a window can be played again with each of
them. For twelve windows this takes a fiftieth of a second, while writing six answers to each takes about 15 seconds.
So in this mode nothing is written in training:

- The words of all 49 orders form a tree in which every common beginning appears once. One pass over it gives the
  model's probability of each order.
- The update follows from the whole table of rewards and not from an estimate out of six answers. These are
  [expected policy gradients](https://arxiv.org/abs/1706.05374), for a language model.
- Half of the signal asks what earns most on average, KL(p ‖ p\*). The other half asks what would have been right in
  this window, KL(p\* ‖ p), with three times the charge. The first alone drops a strategy that loses on average, as
  described above. The second alone follows every accident of the future.
- Finishing an order is one more choice. Without `is_done` it fails, and the model has to find that out. A failure
  costs one more than the order would have lost. With −1 for every failure, leaving an order open looked like the way
  out of one that loses more. In a market with real costs that is one order in seven.
- The words between the decisions only have to keep the format. The numbers of an order that stays out mean nothing, so
  any of the list may follow there, but no other word.
- Exams stay as they are. There the model writes its answer word by word, and the harness takes or refuses it.

Nothing goes in that a sampled answer could not have brought: these are the rewards of training windows, and exams use
others. Two things get lost. The list holds orders only, so the model cannot learn when a backtest pays. And the
verifier must be able to play a window again. A replay of prices can do that, but it never saw the order. What that
leaves out, and how a few real orders bring it back, comes [further below](#what-the-replay-misses).

**A harder market pays less, so the charge has to shrink with it.** In the first market the best order of a window earns
0.40 on average, in the last ones less than half of that. With a fixed charge being undecided gets cheaper and cheaper
in comparison, and an undecided policy earns most by staying out. The first version did exactly that: it stayed out of
the traps, and of a third of the real setups, too. Now both charges are a share of what the best order of a window earns
in the training windows of the current market.

| Fast policy, 360 steps, seeds 1 to 8   | Promotions | Of the best possible | Out of the traps | Trades real setups |
| -------------------------------------- | ---------- | -------------------- | ---------------- | ------------------ |
| six answers per window                 | 1.8        | 34% ± 1              | 75%              | 89%                |
| every order, fixed charges             | 1.9        | 44% ± 1              | 93%              | 66%                |
| every order, charges follow the market | 2.1        | 51% ± 1              | 89%              | 77%                |

*(measure: ways)* The third column is the reward as a share of what the market of the exam allows, on average over all
nine exams. Each row beats the one above it on all eight seeds. The last two columns belong to the last exam.

**The language model, with the same two seeds.** The warm starts, the first market and its exams are those of the two
runs above. Only the way of learning is new:

| 360 steps                              | Seed 12, six answers | Seed 12, every order | Seed 11, six answers | Seed 11, every order |
| -------------------------------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| one step, median                       | 34 s                 | 3 s                  | 26 s                 | 4 s                  |
| the whole run with its exams           | 243 min              | 41 min               | 198 min              | 53 min               |
| first promotion, at step               | 80                   | 40                   | 120                  | 40                   |
| training until then                    | 42 min               | 3 min                | 47 min               | 3 min                |
| last promotion, at step                | 280                  | 120                  | 360                  | 80                   |
| training until then                    | 134 min              | 8 min                | 145 min              | 5 min                |
| promotions                             | 5                    | 2                    | 3                    | 2                    |
| exams below zero, of nine              | 1                    | 0                    | 3                    | 0                    |
| of the best possible, average exam     | 30%                  | 50%                  | 15%                  | 56%                  |
| of the best possible, last three exams | 36%                  | 51%                  | 20%                  | 57%                  |
| stays out of the traps, last exam      | 97%                  | 100%                 | 90%                  | 86%                  |
| trades the real setups, last exam      | 89%                  | 70%                  | 98%                  | 75%                  |

The shares of the best possible flatter the new runs. A market gets harder only when a policy is promoted, and two
promotions leave an easier market than five. So the last champions of both ways traded the same windows, those of the
last exams of either run. (This needs the saved adapters, too.)

| The last champions on the same 384 windows | Best possible | Six answers | Every order | Difference     |
| ------------------------------------------ | ------------- | ----------- | ----------- | -------------- |
| seed 12, last market of six answers        | +0.134        | +0.050      | +0.046      | −0.004 ± 0.007 |
| seed 12, last market of every order        | +0.171        | +0.080      | +0.084      | +0.005 ± 0.008 |
| seed 11, last market of six answers        | +0.197        | +0.031      | +0.092      | +0.061 ± 0.016 |
| seed 11, last market of every order        | +0.184        | +0.073      | +0.104      | +0.031 ± 0.013 |

With seed 12 both are equally good, with seed 11 the new one is better. It gets there after 5 to 8 minutes of training
instead of 134 to 145.

**Then nothing moves any more.** After the second promotion every checkpoint is refused for the same reason: it does not
beat the champion by more than luck explains. There is little left to gain. A table that knows the best order for each
of the 625 combinations of words, learned from 48,000 graded windows, earns +0.102 with seed 12 and +0.117 with seed 11
in the last exam. The model earns +0.085 and +0.103, which is 83% and 88% of that *(measure: reader)*. An exam of 384
windows cannot tell such a distance from luck. More training does not help from there on, only more facts in the
snapshot or longer exams.

**It is careful.** At the end it stays out of 86 to 100% of the traps, but also out of a quarter to a third of the real
setups. The two runs above stayed out of 2 and 11% of them. In the reward both nearly cancel out: with seed 12 the last
checkpoint earns as much as the champion, which had learned less about traps and trades more.

What these runs do not show:

- That the method is untouched by these two seeds. Its settings were chosen with the fast policy on seeds 1 to 8. But an
  earlier version had been tried on the first market of both seeds, and on a late market of seed 12.
- That it works for answers that are longer than a decision from a list.
- How much of it is luck. Two seeds are no statistics.

### What the replay misses

**A replay never saw the order.** It plays the prices again that came, with fees and slippage. But an order of some size
moves the price while it is filled, and no recording holds that. The usual rule was found on
[the stocks of Tokyo](https://arxiv.org/abs/2411.13965) and on [Bitcoin](https://arxiv.org/abs/1412.4503) alike: the
price moves by the volatility times the square root of the order's share of the volume. The arena can hide such a cost.
With the setting `impact` every trade costs more than the replay says. Exams charge it, the training windows do not. At
0.3 a full position is 9% of what trades in a bar, at 0.6 it is 36%, and at 1.0 it is all of it.

**One real order per window shows the difference** *(settings `fills`)*. An exchange reports one result for one order. So
in every training window one order is really placed, drawn from what the policy would do there. Its result holds the
hidden cost, and the noise of its fills on top. Then the same order is replayed on the prices that came. Both went
through the same market, so its luck cancels, and what is left is what the replay does not know. A regression with eight
numbers learns it from how much an order trades. From the next step on it corrects the rewards of all orders, and the
model itself needs no additional pass.

| Real orders so far           | 18  | 36 | 90 | 180 | 360 | 720 | 1,440 |
| ---------------------------- | --- | -- | -- | --- | --- | --- | ----- |
| the learned cost is wrong by | 13% | 9% | 9% | 8%  | 8%  | 8%  | 7%    |

Impact 0.6, average over the 49 orders *(measure: fills)*. A step places 18. The rest stays, because the regression
knows the amount and its square, while the cost in the arena grows with the power 1.5. That is on purpose: nobody knows
the formula of an exchange either.

**It matters when orders are large.** The fast policy, after 120 steps in a market that never changes, on 1,600 windows
with the real costs. Means over eight seeds *(measure: large)*:

| A full position is    | Trusts the replay | Learns the gap | Knows the real costs |
| --------------------- | ----------------- | -------------- | -------------------- |
| 9% of a bar's volume  | +0.131 ± 0.004    | +0.143 ± 0.003 | +0.143 ± 0.002       |
| 36% of a bar's volume | +0.028 ± 0.010    | +0.105 ± 0.001 | +0.104 ± 0.001       |
| all of a bar's volume | −0.119 ± 0.019    | +0.079 ± 0.001 | +0.078 ± 0.001       |

Whoever learns the gap earns as much as somebody who was told the real costs. Whoever trusts the replay trades too large.
With the largest orders training even makes it worse: −0.079 after 40 steps, −0.119 after 120.

**The same correction works for an exam.** The arena knows the real costs, so its exams charge them. At an exchange an
exam would be a replay as well, and a replay flatters. These are the same answers of the fast policy in three exams,
after 80 steps with 18 real orders each. Means over eight seeds *(measure: flatters)*:

| A full position is    | Real costs | Replay | Replay with the learned gap |
| --------------------- | ---------- | ------ | --------------------------- |
| 9% of a bar's volume  | +0.142     | +0.171 | +0.141                      |
| 36% of a bar's volume | +0.104     | +0.138 | +0.105                      |
| all of a bar's volume | +0.078     | +0.126 | +0.080                      |

With each of the seeds the corrected exam is within 0.003 of the one with the real costs. The gate in these runs still
uses the real ones.

**More sizes help a little.** A size only scales a position, so the rewards of 1,201 orders follow from the same sums as
those of 49. And in the tree they share nearly all their words. A training step of the language model takes 5.7 seconds
instead of 3.0. This is what the fast policy earns with sizes in steps of 0.05 instead of 0.25, on the same eight seeds
and with the gap learned in both cases:

| Reward after 120 steps             | 49 orders      | 241 orders     |
| ---------------------------------- | -------------- | -------------- |
| first market, 9% of a bar's volume | +0.143 ± 0.003 | +0.148 ± 0.003 |
| first market, 36%                  | +0.105 ± 0.001 | +0.108 ± 0.001 |
| a harder market, 9%                | +0.046 ± 0.001 | +0.049 ± 0.001 |
| a harder market, 36%               | +0.030 ± 0.001 | +0.032 ± 0.001 |

*(measure: sizes)* The harder market is like one after two promotions: its edges are weaker, and a quarter of the setups
are traps.

**A word that nobody trains drifts.** The first language model runs with 1,201 orders broke down in three of four cases.
In the worst exam the desk refused 68% of the orders. The model had decided to stay out, but it wrote `"lookback":1.0`,
a size where the lookback belongs. These numbers mean nothing in an order that stays out, so the lesson had left them
out. With a hundred sizes to learn, the model carried their digits over to that place. Nothing in the training could show
it, because the lesson did not look there. The exam did, where the model writes every word itself, and the gate refused
these checkpoints. Now the lesson says which words may follow there.

**The language model, with two seeds.** Four runs with 160 steps and 1,201 orders, in a market where a full position is
36% of a bar's volume. All exams charge the real costs. The runs only differ in whether real orders correct the replay:

| 160 steps                     | Seed 12, learns the gap | Seed 12, trusts the replay | Seed 11, learns the gap | Seed 11, trusts the replay |
| ----------------------------- | ----------------------- | -------------------------- | ----------------------- | -------------------------- |
| promotions                    | 2                       | 1                          | 4                       | 2                          |
| last exam, reward             | +0.036                  | −0.012                     | +0.033                  | −0.062                     |
| of the best possible          | 50%                     | −9%                        | 56%                     | −98%                       |
| out of the traps, last exam   | 98%                     | 87%                        | 99%                     | 98%                        |
| trades real setups, last exam | 49%                     | 82%                        | 61%                     | 73%                        |
| orders finished, from step 40 | 100%                    | 100%                       | 100%                    | 100%                       |

Every run takes its exams in its own latest market. So the last champions also traded the same 384 windows, in three
markets. This is what the one that learned the gap earns more than the other:

| Market                                         | Seed 12        | Seed 11        |
| ---------------------------------------------- | -------------- | -------------- |
| the last one of the run that learns the gap    | +0.029 ± 0.007 | +0.028 ± 0.006 |
| the last one of the run that trusts the replay | +0.018 ± 0.006 | +0.007 ± 0.003 |
| the first one                                  | −0.021 ± 0.008 | −0.022 ± 0.007 |

In the first row, the hardest markets, the champion that learned the gap earns +0.033 and +0.024. The other one breaks
even, with +0.004 ± 0.009 and −0.003 ± 0.007. It comes from step 40 with seed 12 and from step 80 with seed 11, because
the gate refused everything after that.

**The replay promises more and more while the results get worse.** After its only promotion the run with seed 12 stayed
in one market. Over the next three times 40 steps the replay promised it +0.02, +0.04 and +0.08 per window. The exams
with the real costs said +0.05, 0.00 and −0.01, and the gate refused all three. The loss comes from range markets. The
strategy for them trades most often and pays the hidden cost each time. A good size there is 0.2, this model takes 0.35.
In its last two exams it loses 0.18 and 0.30 per window there. With the learned gap the model first stays out of range
markets, and comes back to them later.

**It pays to be careful only where it is hard.** In the first market the order is reversed. Both champions come there
from harder ones, and the one that learned the gap has become more careful: it trades 39 and 40% of the real setups, the
other one 73 and 67%.

**What it still misses, it mostly misses by staying out.** In the last market of its run the model that learned the gap
trades 49 and 61% of the real setups. There it earns +0.125 and +0.083 per window, which is 87 and 92% of what the best
order for the hidden state would earn. In the setups that it leaves out this order would earn +0.093 and +0.088. That is
80 and 73% of all that is missing to the best possible. A part of it is out of reach, because the best order knows the
state and the model only sees prices. How large this part is was not measured.

After the first 18 real orders the learned cost is wrong by 7 and 8%, and by 6 to 11% over the rest of these runs.

The same seed does not give the same run twice. An earlier attempt with seed 12 and the learned gap was cut off at step
145 by an empty battery, after three promotions. In the same three comparisons its champion was ahead by 0.047 ± 0.007
and 0.016 ± 0.006, and behind by 0.020 ± 0.007.

What this does not show:

- That it works at an exchange. The hidden cost is a formula of the arena, and no order was ever sent anywhere.
- What a gap with another cause does. The regression only sees how much an order trades. Fills that fail just when the
  price runs away have nothing to do with that.
- What the order does to the prices after it. In the arena they stay as they were until the next promotion.
- What the lesson costs. Only a large order shows what a large order does to the price, and in the arena it is free.
- What more steps bring. These runs stopped after 160.

### A teacher that averages first

**One window shows what paid there, not what pays.** The prompt says four facts in five steps each. What an order earns
also depends on things that the prompt does not say: the state of the market, whether the setup is a trap, and the
hidden future. So two windows can read the same and still pay differently. Until here the model had to average that by
itself, in its weights, while these kept moving. That takes many steps. It also takes large charges against following
every accident, and with large charges staying out looks best. That is a part of the reason why the model of the last
section left out half of the real setups.

**Averaging is cheap outside of the model** *(settings `teacher`)*. Whenever a market opens, a processor replays 48,000
training windows with all 1,201 orders, sorts them by the four facts and keeps the average of every order. That takes
about ten seconds. From then on a lesson no longer says "this paid here" but "this pays where the prompt reads like
that". Reinforcement learning calls such a table a critic. What real orders show about the missing cost still corrects
it, and nothing has to be replayed again for that: the learned cost is linear in what an order trades, so it can be
taken off the averages.

**Then the model only has to copy.** It learns the second half of the signal alone, KL(p\* ‖ p), where p\* places an
order more often the more it earns on average. The first half had to find out what earns most, and that is known now. It
would even be in the way: its gradient fades where the model is sure of itself, so a model that has just been promoted
hardly changes its mind about the new traps. The charge is 0.1 of what the best order of a window earns, instead of 0.25
and 0.75, because an average holds hardly any luck that the model could fall for. And the learning rate no longer falls
towards the end.

The same stand-in learns in five ways, for 40 steps in every market of the two runs above, always at the same rate. It
reads the words of the prompt, alone and in pairs, and the rate is chosen so that it is as slow as the language model.
The numbers are shares of what the best orders for all combinations of words earn in the exam at the end of each market.
Means over four seeds *(measure: lessons)*:

| 40 steps in every market            | Seed 12, markets 0 to 2 | on average | Seed 11, markets 0 to 4 | on average |
| ----------------------------------- | ----------------------- | ---------- | ----------------------- | ---------- |
| the results of every window         | 60%, 68%, 65%           | 64% ± 1.2% | 60%, 70%, 70%, 72%, 65% | 67% ± 0.5% |
| a teacher, charges as before        | 67%, 71%, 67%           | 68% ± 0.7% | 67%, 73%, 70%, 72%, 61% | 68% ± 0.4% |
| a teacher, copied                   | 88%, 68%, 88%           | 81% ± 0.8% | 88%, 70%, 87%, 90%, 81% | 83% ± 0.9% |
| a teacher, copied, starting again   | 88%, 73%, 88%           | 83% ± 1.0% | 88%, 76%, 87%, 91%, 78% | 84% ± 0.9% |
| the same, every batch learned twice | 93%, 87%, 93%           | 91% ± 1.3% | 93%, 88%, 94%, 94%, 77% | 89% ± 1.0% |

The averages alone bring four points and one. Copying them brings 13 and 15 more. In its last market the stand-in that
copies trades 58 and 53% of the real setups. With the results of every window it trades 33 and 31%. It pays for that
with traps: it stays out of 93 and 92% of them instead of 97 and 99%. One market gains nothing. It is the second one,
right after the first promotion, with 68 and 70%. The language model has the same weak spot, see below. The last two
rows belong to two ways out that are described there.

**The language model, with the same two seeds.** Settings, warm starts and first markets are those of the runs that
learn the gap. Only the lesson is new:

| 160 steps                         | Seed 12, single windows | Seed 12, a teacher | Seed 11, single windows | Seed 11, a teacher |
| --------------------------------- | ----------------------- | ------------------ | ----------------------- | ------------------ |
| promotions                        | 2                       | 4                  | 4                       | 4                  |
| exam at step 40, the same windows | +0.077                  | +0.117             | +0.066                  | +0.112             |
| last exam, reward                 | +0.036                  | +0.021             | +0.033                  | +0.027             |
| last exam, market                 | 2                       | 3                  | 3                       | 3                  |
| best possible there               | +0.073                  | +0.040             | +0.059                  | +0.047             |
| of the best possible              | 50%                     | 52%                | 56%                     | 57%                |
| out of the traps, last exam       | 98%                     | 87%                | 99%                     | 90%                |
| trades real setups, last exam     | 49%                     | 75%                | 61%                     | 74%                |
| orders finished, from step 40     | 100%                    | 100%               | 100%                    | 100%               |

The exam at step 40 is the only one that all four runs take on the same windows, because they share the first market.
There the model with a teacher earns +0.117 instead of +0.077, and +0.112 instead of +0.066. Both runs with a teacher
are promoted at every exam. After the first 18 real orders the learned cost is wrong by 7 and 8%, and by 5 to 14% over
the rest of the runs.

The runs with a teacher took 30 and 31 minutes, the two before 54 and 48. That says nothing about the lesson. A step
costs the same either way, and the laptop was busy during the earlier runs: their warm start is the same work, and it
took 5.6 and 3.6 minutes instead of 2.7 and 2.2.

**It trades every kind of setup.** With the results of single windows both models left the range setups alone for 120
steps. The strategy for them trades most often, so the hidden cost hits it hardest. With a teacher the model trades them
from the first exam on with seed 12, and from the second with seed 11:

| Real range setups that the model trades | Step 40 | Step 80 | Step 120 | Step 160 |
| --------------------------------------- | ------- | ------- | -------- | -------- |
| seed 12, single windows                 | 5%      | 0%      | 1%       | 33%      |
| seed 12, a teacher                      | 52%     | 68%     | 59%      | 76%      |
| seed 11, single windows                 | 2%      | 2%      | 1%       | 67%      |
| seed 11, a teacher                      | 7%      | 68%     | 67%      | 77%      |

In trends and squeezes all four runs trade 54 to 88% of the real setups in every exam.

**A better champion makes a harder market.** The arena weakens what a champion trades, and these champions trade more.
After the first promotion the best possible reward is +0.099 and +0.095 with a teacher, and +0.129 and +0.127 without.
So the last exams cannot be compared with each other, and the last champions also traded the same 384 windows:

| Market                                      | Seed 12        | Seed 11        |
| ------------------------------------------- | -------------- | -------------- |
| the last one of the run with a teacher      | +0.019 ± 0.004 | +0.004 ± 0.002 |
| the last one of the run with single windows | +0.006 ± 0.003 | +0.002 ± 0.002 |
| the first one                               | −0.011 ± 0.004 | −0.011 ± 0.003 |

This is what the champion with a teacher earns more than the other one. **At the end they are close.** With seed 11 both
runs were promoted four times, and the champion with a teacher is ahead by two standard errors in its own last market
and by one in the other. With seed 12 it is clearly ahead in its own last market, with +0.008 against −0.012. That
market is two promotions further than the other run ever came. In the first market both are behind by 0.011. They trade
more of the real setups there, 53 and 49% instead of 39 and 40%, and still earn less from them. So after 160 steps the
champion with a teacher is not clearly the better one. What a teacher changes is how fast the first market is learned,
and that range setups get traded at all.

**Where the reward is lost.** On the way from the best possible order to the order of the model, reward is
lost in three places. The best possible order knows the state of the market. The best order for the words does not. A
perfect copy of the teacher leaves out what hardly pays, because of the charge. And the model is no perfect copy:

| Exam              | Best possible | Best for the words | Perfect copy | The model | of the best for the words |
| ----------------- | ------------- | ------------------ | ------------ | --------- | ------------------------- |
| seed 12, step 40  | +0.180        | +0.137             | +0.129       | +0.117    | 85%                       |
| seed 12, step 80  | +0.099        | +0.070             | +0.067       | +0.046    | 66%                       |
| seed 12, step 120 | +0.065        | +0.043             | +0.037       | +0.038    | 87%                       |
| seed 12, step 160 | +0.040        | +0.023             | +0.019       | +0.021    | 91%                       |
| seed 11, step 40  | +0.175        | +0.139             | +0.132       | +0.112    | 81%                       |
| seed 11, step 80  | +0.095        | +0.066             | +0.062       | +0.029    | 44%                       |
| seed 11, step 120 | +0.083        | +0.060             | +0.056       | +0.053    | 90%                       |
| seed 11, step 160 | +0.047        | +0.032             | +0.030       | +0.027    | 86%                       |

The words cost most. The best order for the words earns 76 and 79% of the best possible in the first market, and 57 to
72% in the harder ones. The charge costs little: a perfect copy earns 86 to 96% of the best order for the words. And in
six of the eight exams the model earns 81 to 91% of the best order for the words. With seed 12 it even earns as much as
a perfect copy in the last two.

**Its weak spot is the market right after a promotion.** The other two exams are those at step 80. The teacher knows a
new market after ten seconds. The model needs about 80 steps for the new traps: at step 80 it stays out of 34 and 22% of
them, and one market later, at step 120, out of 97 and 96%. With seed 11 the traps cost it 0.029 per window at step 80,
of the 0.033 that are missing to a perfect copy. The gate promotes both models all the same, because the champion that
it compares them with has not seen these traps at all. The stand-in has the same weak spot in its second market. How
deep it is changes from run to run: the first run with seed 12 stayed out of 49% of these traps at step 80.

Choosing what to practise hardly helps. In the stand-in, practising the combinations of words where the teacher's answer
has changed brings two points, and three times the learning rate brings nine to thirteen. So the lesson does not come
too rarely, the steps are too short: the optimizer moves about as far in every step, however wrong the model is, and a
model that was just promoted is sure of itself. The language model cannot take longer steps. It breaks its format at
twice the rate. But it can take more of them, and that closes the gap in the end. Two other ways were tried before.

**A way out, tested and not built.** In a first test the champion of step 40 read 3,072 windows of its new market
without learning from them, which takes 75 seconds. A small layer on top of its last state was then solved against the
teacher in a few seconds, for the choice of the strategy alone. No weight of the model changed. With this layer the
champion took the exam of its new market again and earned +0.058 and +0.049. Forty steps of training had brought +0.047
and +0.029, and a perfect copy earns +0.067 and +0.062. It stayed out of 83 and 86% of the traps. An exam has only 35 or
36 traps, so these shares are rough. One market later the training keeps up by itself, and the layer brought at once
what 40 steps brought: +0.038 and +0.051 against +0.038 and +0.054. The teacher of the test knew the real costs, the one
of the runs had learned them. Neither test is in this repository, and the runs above do not use the layer.

Two more checks show where such a layer fails. In the first one the layer stayed in place and the champion trained 40
more steps underneath it, on the windows of the run. The gain was gone: +0.029 and +0.049, out of 17 and 20% of the
traps, where the layer alone had brought +0.051 and +0.056 (solved from 1,024 windows this time). A likely reason: the
layer answers for the traps, so the weights have nothing to learn there, and once the weights have moved, the layer no
longer fits what they tell it. In the second one the layer was solved again on the champions of step 80, from 1,024
windows. With seed 11 that lifted the exam from +0.029 to +0.049. With seed 12 it broke the replies: that champion
finished only 29% of its orders. The layer had fitted its 1,024 windows almost exactly and was wrong on new ones. Where
the model names its strategy, the layer changed the word in 87% of the replies, and after a word that was forced on it
the model often misspelled it, "flatt" for "flat", and lost the format. At all other places the layer was quiet, so it
does not help to switch it off there. The first tests had three times as many windows and chose the settings of the
layer on windows that the solve had not seen. So a layer like this must be solved again whenever the weights have moved,
the model must train without it, and it needs an exam of its own before it is used.

**Starting again at a promotion, built and no better** *(settings `restart`)*. The first check has a second finding. Its
40 steps without a layer earned +0.057 and +0.063 and left 64 and 89% of the traps alone. The runs earned +0.029 and
+0.047 in these same steps. The check starts from the champion, which holds the averaged weights, with a fresh
optimizer. A run goes on from the weights that it was training and keeps its optimizer as it is. Repeated, the check
earned +0.059 and +0.063 and left 89 and 86% of the traps alone. With an optimizer that had first seen 20 steps of the
market before, without moving a weight, it earned +0.035 with seed 11 and +0.068 with seed 12 and left 17 and 94%
alone. In the stand-in, starting again brings five and six points in the second market, see the fourth row of the table
above. In its other markets it changes little, between three points less and one more. And starting an optimizer again
when the problem changes is known to help [an agent that learns Atari games](https://arxiv.org/abs/2306.17833).

So it was built. With `restart = true` the training goes on from the champion after every promotion, and the policy gets
a new optimizer. Both seeds ran again with nothing else changed:

| 40 steps after a promotion       | Seed 12, goes on | starts again | Seed 11, goes on | starts again |
| -------------------------------- | ---------------- | ------------ | ---------------- | ------------ |
| Step 80, stays out of the traps  | 34%              | 28%          | 22%              | 29%          |
| Step 80, of a perfect copy       | 69%              | 78%          | 47%              | 50%          |
| Step 120, stays out of the traps | 97%              | 97%          | 96%              | 95%          |
| Step 120, of a perfect copy      | 101%             | 85%          | 95%              | 89%          |
| Step 160, stays out of the traps | 87%              | 97%          | 90%              | 92%          |
| Step 160, of a perfect copy      | 106%             | 80%          | 90%              | 91%          |

It is no better. Each champion makes its own market, so the two ways are compared by shares and not by rewards. At step
80, where the gap is, the new runs stay out of 28 and 29% of the new traps and the runs before out of 34 and 22%. An
exam has 29 to 38 of these traps, so one share is good to about eight points. The later exams show no gain either. With
seed 12 the new run earns a smaller share of a perfect copy there, with seed 11 about the same. An exam knows its reward
to 0.004 to 0.010, which is 12 to 20 of these points, so the exams cannot tell the two ways apart.

With a new optimizer the checks were four tries from two champions, with a teacher that knows the real costs, and all
four came out well. The same 40 steps were then taken eight more times, through the code of the runs: from the champion
of step 40 of each of the four runs, once with a teacher that knows the costs and once with the teacher of the runs,
which learns them. This is the share of the new traps that the model leaves alone in the exam, and what it earns:

| 40 steps from the champion of step 40 | Teacher knows the costs | Teacher learns them |
| ------------------------------------- | ----------------------- | ------------------- |
| of the run that goes on, seed 12      | 57%, +0.066             | 23%, +0.050         |
| of the run that starts again, seed 12 | 17%, +0.054             | 52%, +0.065         |
| of the run that goes on, seed 11      | 83%, +0.056             | 53%, +0.046         |
| of the run that starts again, seed 11 | 8%, +0.023              | 50%, +0.035         |

The same 40 steps end anywhere between 8 and 83% of the traps, so four good tries in a row were luck. The teacher is
not the reason either. Each of the two wins two of the four comparisons. Together they leave 42 and 44% of all these
traps alone and earn the same, +0.001 ± 0.007 between them. Their lessons are almost the same anyway: they differ by
0.003 nats in the traps. For the two champions of the new runs, the right column repeats what these runs did
themselves in steps 41 to 80. The runs left 28 and 29% of the traps alone, the repeats 52 and 50%.

The exam at step 80 comes while the model is still learning the traps, and catches it early or late. In the tries that
ended at 57 and 83% its chance to stay out of a trap in training was 79 and 71% in the last ten steps. In those that
ended at 17 and 8% it was 23 and 20%. A steadier measure is this chance over all 40 steps, in the 40 to 51 training
windows of a run that are traps and that its store keeps. It is 35, 43 and 30% in the three runs that go on, the first
run with seed 12 among them, and 27 and 30% in the two that start again. Each is good to four points, and the lesson
asks for 80 to 83%. By this measure too nothing is gained.

A new optimizer also starts with a jolt. Its first step moves every weight by the full rate, whatever the gradient
says. After the first promotion the gradient one step later was 114 and 115 in the two runs, where the steps around it
have 14 to 31, and the policy was 4.2 and 4.0 nats away from an undecided one, against 1.3 to 2.0 around it. Another
step later it was back. The loss for leaving the reply format went over 0.2 in ten and eleven steps after the first
four, against eight and six in the runs that go on. Every order of every exam was finished.

So starting again does not close the gap. It belongs to the first market that has traps. Forty steps later, in the next
market, all five runs stay out of 95 to 98% of its traps. From then on a champion takes them along: those of step 120
and 160 stay out of 83 to 96% of the traps of their next market before they have trained in it. The checks are not in
this repository. The two runs are, as recordings.

**Two steps on every batch close the gap** *(settings `twice`)*. Until here the optimizer moved the weights once for
every batch of windows. That is careful where a batch holds a few lucky and unlucky tries. Here it holds averages with
hardly any luck in them, and it can be used again. With `epochs = 2` the model reads the same 18 windows a second time,
with the weights that the first step has just moved, and the optimizer takes another step. Nothing else differs from the
runs that start again. Three seeds ran both ways:

| 40 steps in every market            | Seed 12, one step | two steps | Seed 11, one step | two steps | Seed 13, one step | two steps |
| ----------------------------------- | ----------------- | --------- | ----------------- | --------- | ----------------- | --------- |
| Step 40, of a perfect copy          | 85%               | 95%       | 90%               | 102%      | 98%               | 97%       |
| Step 80, of a perfect copy          | 78%               | 104%      | 50%               | 97%       | 67%               | 102%      |
| Step 120, of a perfect copy         | 85%               | 104%      | 89%               | 114%      | 99%               | 99%       |
| Step 160, of a perfect copy         | 80%               | 95%       | 91%               | 96%       | 80%               | 88%       |
| Step 80, stays out of the new traps | 28%               | 94%       | 29%               | 92%       | 64%               | 95%       |

The first promotion leaves no gap any more. At step 80 the model stays out of 92 to 95% of the new traps, where it was
28 to 64%, and it earns as much as a perfect copy of its teacher. Over all twelve exams that is 99% of a perfect copy
instead of 83%, and 88% in the worst one instead of 50%. No exam knows such a share better than to 8 points, and those
of the harder markets only to 22, so the shares above 100% are luck.

The training shows how it gets there. This is how likely the model is to stay out of a trap when it reads the window
for the first time, in steps 41 to 50, 51 to 60, 61 to 70 and 71 to 80, over all three seeds: 26, 30, 35 and 39% with
one step per batch, and 36, 48, 79 and 72% with two. The lesson asks for 77 to 86%. With one step per batch the model
gets that far only in the next market, with 74% in steps 101 to 110.

It also helps before there are any traps. In the first exam, on the same windows, two steps earn 0.013 ± 0.003 and
0.015 ± 0.003 more with seeds 12 and 11. With seed 13 one step was enough, and two earn 0.002 ± 0.003 less. The stand-in
agrees: in the last row of the table above, its weak second market goes from 73 and 76% to 87 and 88%.

**On the same windows.** Each champion makes its own market, so the champions of both ways also traded the same
windows, with the real costs. This is what two steps earn more than one:

| Champions of                                     | Seed 12        | Seed 11        | Seed 13        |
| ------------------------------------------------ | -------------- | -------------- | -------------- |
| step 80, in the second market with one step      | +0.018 ± 0.005 | +0.025 ± 0.007 | +0.018 ± 0.004 |
| step 80, in the second market with two steps     | +0.021 ± 0.005 | +0.029 ± 0.007 | +0.019 ± 0.004 |
| the last ones, in the last market with one step  | +0.001 ± 0.001 | 0.000 ± 0.002  | +0.003 ± 0.002 |
| the last ones, in the last market with two steps | +0.002 ± 0.001 | −0.004 ± 0.002 | +0.004 ± 0.002 |
| the last ones, in the first market               | −0.002 ± 0.002 | +0.009 ± 0.004 | +0.002 ± 0.002 |

At step 80 two steps are ahead in all six comparisons. In the markets with one step they earn +0.061 on average instead
of +0.040. At the end both ways are even. The later markets only bring more of the same traps, and by then the model
with one step knows them as well. So the second step does not make a better trader in the end. It makes one that is up
to date 40 steps after something new has appeared in the market.

**What it costs.** The model reads every batch twice, so the training takes 25 minutes instead of 13, and the rest of a
run stays as it is. The two runs with seed 13 were made in the same night: 27 minutes and 39, which is 45% more. The
others were made on different days, when the laptop was more or less busy.

**It is the number of steps that was missing.** In short runs of 40 steps from the champions of step 40, in the first
market with traps, other ways to use the same windows were tried as well:

| 40 steps from a champion of step 40                       | Tries | Out of the new traps | Of a perfect copy |
| --------------------------------------------------------- | ----- | -------------------- | ----------------- |
| one step on the batch                                     | 8     | 43% ± 9%             | 77%               |
| two steps, each on one half of the batch                  | 8     | 67% ± 9%             | 83%               |
| one step on a batch of twice the size                     | 4     | 72% ± 11%            | 85%               |
| two steps on the batch                                    | 8     | 87% ± 5%             | 98%               |
| one step on the batch and one on windows of earlier steps | 8     | 92% ± 1%             | 99%               |

The last row was the first idea: read again what the model was furthest from, as in [prioritized
replay](https://arxiv.org/abs/1511.05952). The row above it was only its control, and it does as well. In whole runs
with seeds 12 and 11 the two earn the same again, 102 and 101% of a perfect copy. So the simpler one was built, and for
that not a line of the training had to change. A batch of twice the size costs as much as the second step. It seems to
bring less, but four tries cannot tell that for sure.

**Why one step was too few.** A trap is a setup on fading volume. In the first exam with traps of the two runs
`teacher`, 32 and 33 of the 35 and 36 traps say "very low volume", and in 99 to 100% of all such windows the lesson is
to stay out. So one rule would do. But before the first promotion volume has no meaning, and the model has learned to
leave it aside. In the state from which the champions of step 40 choose a strategy, trend and volatility make about 30%
each of all that differs between windows, and volume makes 0.1%. The word is not lost: a straight line through that
state still names it in every window. It is only written 300 times smaller than the trend. What is written that small
also gets small corrections, so the rule needs many steps to grow. This last sentence is a reading of the numbers and
not a measurement.

A small layer fits this reading. It hears each of the four words equally loud, in the middle of the model where no step
of the training changes anything, and adds to the choice of the strategy. It has 684 numbers. With one step per batch it
stayed out of 92% ± 1% of the new traps in eight short tries, and in whole runs with three seeds it earned 95% of a
perfect copy for 9% more time. Both together earned 98%, no more than the second step alone. The layer has to know the
words of this prompt and the second step does not, so only the second step is built.

**A larger model is no way around it.** Qwen3 1.7B, almost three times as large, ran with the settings of `restart`.
Over two seeds it earned 93% of a perfect copy and stayed out of 58 and 92% of the new traps. With two steps per batch
it earned 99% with one seed, which is what the small model earns, in 80 minutes instead of 40. MiniCPM5 is newer. With
one step per batch it earned 81% with 1B and 77% with 2B, over two seeds each. The 1B stayed out of 85 and 94% of the
new traps, but it was slow in the first market. All of them ran with the settings that were chosen for the small one.
These runs, the short ones and those with the layer are not in this repository. The six of the table are, as recordings.

**What is left is the lesson.** The model now copies its teacher as well as these exams can tell. But a perfect copy
earns 72 to 75% of the best possible in the first market and 46 to 60% in the last one. More training cannot bring the
rest. That takes a prompt that says more.

What this does not show:

- That a market needs a language model for this. The table earns more than the model that copies it. What the model adds
  is that it reads the prompt, uses the tools and finishes its orders. The table stands for a critic, and it only works
  because the prompt says so little. Where a prompt is free text, something that can read has to take its place.
- That it learns from as little. The teacher replays 48,000 windows with eight futures each for every market. Over a
  whole run the lesson before saw 2,880 windows with 64 futures each. In the arena they cost nothing. Real prices do not
  have that many independent windows.
- That the settings are untouched by these markets. They were chosen with the stand-in, in the markets of the two
  earlier runs with the same seeds, on other windows. The learning rate of the language model was tested on seed 13,
  with one step per batch. So that seed is no fresh one.
- That the training is steady. With this lesson the loss for leaving the reply format went over 0.2 in eight and six
  steps after the first four, against one and four in the runs before. Those had a charge for drifting and a learning
  rate that falls. The exams do not show it: every order in them was finished.
- How much of it is luck. Two seeds are no statistics, and three are few. A first run with seed 12 used the same lesson
  and was promoted three times. Until step 40 both runs went alike, with +0.118 and +0.117. At step 80 the first one
  earned +0.062 where the run above earned +0.046. Its fourth exam, +0.016, was refused with a gain of +0.002 and a
  lower bound of −0.001.

## 5. The gate

A checkpoint becomes champion only if it passes all six checks:

| Check                         | Why |
| ----------------------------- | --- |
| beats the champion            | Paired on identical windows, bootstrap over whole hours, one-sided 95% bound, lowered with every look |
| beats one fixed rule          | The same test. A model that found one good order for everything has not learned to read the market |
| not a lucky draw              | Deflated Sharpe ratio, charged for every look at the exam |
| cannot see the future         | The same orders on futures with shuffled signs must earn nothing before costs |
| finishes its orders           | At least 95%, also when the rule is missing from the context |
| still speaks the same language | A limit on the drift from the warm start, measured on the exam's own answers |

Until the first promotion the champion is the warm start. It leaves a third of its orders unfinished and is easy to
beat, so the fixed rule is the bar that counts. On real prices the best fixed rule of the training years was to stay
out. There, beating it means earning anything at all.

**Every look is charged, across runs.** The best of 20 checkpoints without any skill passes a naive test in 67% of
the cases, and in 0.7% once every look is charged. The two comparisons need the same charge: a policy exactly as
good as the fixed rule, examined 12 times, would be promoted at some point in 14 to 39% of the runs. With the
charge it is 5 to 7% *(measure: looks)*. An exam is known by its windows in the arena and by its days on real
prices. Starting again, moving the border by a day or adding a coin does not reset the count.

**Five coins are not five observations.** Results of one order on five coins at the same hour have a
correlation of 0.50. Counting each coin calls 17% of the policies without skill skilled, where 5% are allowed.
Counting each hour once gives 4% *(measure: coins)*.

**Few large exams beat many small ones.** This is the share of exams that recognise a policy that really is better
than the fixed rule, at the third look *(measure: exam)*. The fast policy learns quickly and gets 192 windows every 20
steps. The language model learns slowly, and every look raises its bar, so it gets 384 windows every 40 steps. That
costs the same and sees more.

| Right strategy in  | True gain | 48 windows | 96 windows | 192 windows | 384 windows |
| ------------------ | --------- | ---------- | ---------- | ----------- | ----------- |
| 60% of the windows | +0.053    | 7%         | 8%         | 15%         | 38%         |
| 70% of the windows | +0.121    | 33%        | 55%        | 89%         | 100%        |
| 80% of the windows | +0.171    | 65%        | 92%        | 100%        | 100%        |

**Looking ahead has two ways in, so it has two tests.** The one in the gate finds a strategy that trades on a bar
before it is known. For honest rules its score has mean 0 and spread 1, and leaves the allowed range in 0.1% of the
cases *(measure: leak)*. It would miss future prices in a prompt, because orders chosen with them do not fit the
shuffled futures either. For that, a unit test changes every price after a decision and requires that all prompts up
to it stay the same, letter by letter.

**Two recordings are older than some of these rules.** The older run with seed 11 took exams on 192 windows every 20
steps, and its comparisons were not charged for looks. In both runs before the change the drift came from the last
training batch, not from the exam. The current gate, given the recorded rewards, decides every exam the same way
*(measure: regrade)*. Measured on exam answers, their three champions are 2.6, 3.3 and 2.8 nats away from the warm
start, far below the limit of 12. That needs the saved adapters, which are not in the repository.

## 6. Real prices

    | train ............................ | one week | judged, 90 days |
    | train ..................................................... | one week | judged, 90 days |

Hourly prices of five coins from Binance's public archive. Time only moves forward, the week between the two
parts is left out, and judged windows never overlap. Judged days must start after the release of the model.
The configuration is refused otherwise. A promotion moves on to the next 90 days, and the run ends when there
is no unseen data left.

## 7. On a laptop

- **Memory.** On a Mac the GPU shares its memory with everything else. A job that claims too much does not fail,
  the computer does. Each run has a budget of 4 GB, refuses to start without room for it, and stops with its
  checkpoints kept when memory runs out. Swap needs room on the disk, so the disk counts too: a run waits ten
  minutes for space before it gives up.
- **Prompts are read once.** All answers to one window share its prompt, in sampling and in training. Gradients
  flow back through the shared part, so the result is the same.
- **Precision.** In 16 bits a logit near 25 is only known to the nearest 0.125. Logits are computed in 32 bits,
  and the page shows the remaining difference between sampler and trainer.
- **Contexts only grow.** The conversation is never rendered again between turns. That would re-tokenise the
  model's own words, sometimes differently, and train on tokens it never produced.

## 8. The seam

The pipeline only calls `sample`, `forward_backward`, `optim_step`, `save` and a few helpers
([policy/base.py](../src/reflexive/policy/base.py)). These are the primitives of the
[Tinker API](https://tinker-docs.thinkingmachines.ai/). Three policies implement them: the language model on this
Mac, a hosted model on GPUs, and five softmax heads that run the whole loop in seconds. The last one is also the
classical baseline. On tasks this small it is a serious competitor.

What differs behind the seam: a hosted service keeps its weights to itself. So the page shows one storey for the
whole model, and exams grade the newest weights instead of an average. Starting again at a promotion is not written for
it either: there is no average to go on from, and its optimizer would have to be started again at the service.
