// What is true after the first n events of a run. Pure, so any moment can be rebuilt exactly.

export const empty = () => ({
  run: null, // the "started" event
  loading: null,
  status: "waiting",
  error: null,
  step: 0,
  stage: null,
  market: null,
  markets: [],
  warmup: null,
  evals: [],
  eval: null,
  tasks: null,
  texts: new Map(), // "task-sample" -> live text
  episodes: null,
  orders: null, // where a run learns from every order: the windows of this step with all rewards and probabilities
  fills: null, // the last real orders, and what they have shown about the replay so far
  finished: null, // share of this step's answers that ended in an order
  train: [],
  gates: [],
  gate: null,
  promotions: [],
  league: [],
});

export function apply(state, event) {
  state.step = Math.max(state.step, event.step ?? 0);
  switch (event.type) {
    case "loading":
      state.loading = event;
      state.status = "loading";
      break;
    case "started":
      state.run = event;
      state.status = "running";
      break;
    case "stage":
      state.stage = event.on ? event.stage : null;
      break;
    case "market":
      state.market = event;
      state.markets.push(event);
      break;
    case "warmup":
      state.warmup = event;
      break;
    case "eval":
      state.eval = event;
      state.evals.push(event);
      break;
    case "tasks":
      state.tasks = event.tasks;
      state.texts = new Map();
      state.episodes = state.orders = null;
      break;
    case "text":
      state.texts.set(`${event.task}-${event.sample}`, event);
      break;
    case "episodes":
      state.episodes = event.groups;
      state.finished = event.finished;
      break;
    case "orders":
      state.orders = event;
      state.episodes = event.windows.map((window) => likeliest(window, state.run.orders));
      state.finished = event.windows.reduce((sum, { finished }) => sum + finished, 0) / event.windows.length;
      break;
    case "fills":
      state.fills = event;
      break;
    case "train":
      state.train.push(event);
      break;
    case "gate":
      state.gate = event;
      state.gates.push(event);
      break;
    case "promoted":
      state.promotions.push(event);
      break;
    case "league":
      state.league.push(event);
      break;
    case "failed":
      state.error = event.error;
      state.status = "failed";
      break;
    case "finished":
      state.status = event.status;
      state.stage = null;
      break;
  }
  return state;
}

/** The orders that the policy would place most often in a window, in the shape of answers. `mean` is what it would
 *  earn there on average, and an order is worth learning when it earns more than that. */
function likeliest({ rewards, policy, mean = average(rewards, policy) }, orders, n = 8) {
  const top = orders.map((_, k) => k).sort((a, b) => policy[b] - policy[a]).slice(0, n);
  return { mean, samples: top.map((k) => ({ order: orders[k], reward: rewards[k], advantage: rewards[k] - mean })) };
}

const average = (rewards, policy) => rewards.reduce((sum, reward, k) => sum + reward * policy[k], 0);

/** How many orders the verifier grades. The page draws 49 of them, or as many ranges of sizes where the list is longer. */
export const graded = (run) => run.graded ?? run.orders.length;

/** What stands out in a window: the best order and the one the policy would place in an exam, each with its reward and
 *  its cell on the board. And what the policy would earn there on average. */
export function standouts(window, run) {
  const { rewards, policy, best, own, mean = average(rewards, policy) } = window;
  const cell = ({ strategy, lookback, size }) =>
    run.orders.findIndex((o) => o.strategy === strategy && (strategy === "flat" || (o.lookback === lookback && size <= o.size)));
  const at = (k) => ({ order: run.orders[k], reward: rewards[k] });
  const [top, placing] = own ? [best, own] : [at(rewards.indexOf(Math.max(...rewards))), at(placed(policy, run))];
  return { mean, best: { ...top, cell: cell(top.order) }, own: { ...placing, cell: cell(placing.order) } };
}

/** What the policy places in an exam: it writes the likeliest strategy, then the likeliest lookback, then the size.
 *  A language model writes numbers digit by digit, so it first settles whether the size is a full one. */
function placed(policy, { orders, language_model }) {
  const words = [(o) => o.strategy, (o) => o.lookback, language_model && ((o) => o.size === 1), (o) => o.size];
  let left = orders.map((_, k) => k);
  for (const word of words.filter(Boolean)) {
    const shares = new Map();
    for (const k of left) shares.set(word(orders[k]), (shares.get(word(orders[k])) ?? 0) + policy[k]);
    const [best] = [...shares].reduce((a, b) => (b[1] > a[1] ? b : a));
    left = left.filter((k) => word(orders[k]) === best);
  }
  return left[0];
}

/** Where a run learns from every order, nobody writes answers. */
export const stationName = (key, name, run) => (key === "answers" && run?.orders ? "Orders" : name);

export function stateAt(events, count) {
  const state = empty();
  for (let i = 0; i < count; i++) apply(state, events[i]);
  return state;
}

/** What the market is called after `generation` promotions. Real prices do not adapt, they move on. */
export const era = (generation, real) =>
  real ? `fold ${generation + 1}` : generation ? `generation ${generation}` : "original market";

/** Share of what the market still offers that the policy earns. Null where nobody knows the maximum. */
export function captured(state) {
  const best = state.market?.oracle;
  return state.eval && best > 0 ? state.eval.score / best : null;
}

/** Since the first promotion some setups are traps, and nothing tells the policy which. For the exam that met the
 *  first ones and for every checkpoint after it: the step, and how many windows of each kind there were and in
 *  which share of them it stayed out. */
export function caution({ run, evals, markets }) {
  const rows = [];
  for (const { step, label, generation, choices } of run?.regimes ? evals : []) {
    const { trap, regime } = markets.find((m) => m.generation === generation).windows;
    if (!trap.some(Boolean) || (label !== "checkpoint" && rows.length)) continue;
    const kind = (i) => (trap[i] ? "traps" : regime[i] < run.regimes.length - 1 ? "real" : "noise");
    const seen = { traps: [], real: [], noise: [] };
    choices.forEach((choice, i) => seen[kind(i)].push(run.strategies[choice] === "flat"));
    const count = (all) => ({ windows: all.length, out: all.filter(Boolean).length / all.length });
    rows.push({ step, traps: count(seen.traps), real: count(seen.real), noise: count(seen.noise) });
  }
  return rows;
}

/** Every market so far, with the policy that keeps learning at its last exam there, and the first
 *  champion, which is never trained again, on the same windows. */
export function rivals({ evals, league, promotions }) {
  if (!promotions.length) return [];
  const exam = (generation) => evals.findLast((e) => e.label === "checkpoint" && e.generation === generation)?.score;
  const [{ score }] = promotions; // on the day of its promotion, the first champion is the learning policy
  return [
    { generation: 0, learning: score, frozen: score },
    ...league.map(({ generation, current, frozen }) => ({ generation, learning: exam(generation) ?? current, frozen })),
  ];
}
