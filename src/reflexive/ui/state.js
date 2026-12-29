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
      state.episodes = null;
      break;
    case "text":
      state.texts.set(`${event.task}-${event.sample}`, event);
      break;
    case "episodes":
      state.episodes = event.groups;
      state.finished = event.finished;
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
