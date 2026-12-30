import { h, minus, percent, signed, whole } from "./dom.js";
import { actor, unmarked } from "./pages.js";
import { caution, era, graded, rivals, taught } from "./state.js";

const first = (events, test) => events.findIndex(test);
const type = (name) => (event) => event.type === name;
const authors = ({ model, language_model, config: { rl } }) => {
  const policy = language_model ? model : "The small policy";
  return rl.warm_samples
    ? `Every window gets ${rl.samples} answers. ${policy} writes ${rl.samples - rl.warm_samples} of them. The version it started from writes ${rl.warm_samples === 1 ? "the last one" : "the others"}, because that one still tries every strategy.`
    : `${policy} answers every window ${rl.samples} times.`;
};

/** Each stop picks a moment of the run, looks at one station and says what happens there. `part` is the id of the
 *  section it talks about, if that is not the first one. */
const STOPS = [
  {
    station: "overview",
    at: (events) => events.length - 1,
    title: "A benchmark that fights back",
    text: ({ run, market }) => `This is one complete training run. ${actor(run)} trades, is graded on what happens next and learns from the difference. When it becomes good, ${market.calendar ? "it moves on to days it has never seen" : "the market adapts"} and the loop starts again.`,
  },
  {
    station: "market",
    at: (events) => first(events, (e) => e.type === "eval" && e.label === "start"),
    title: ({ market }) => (market.calendar ? "Real prices, in the order they happened" : "First, a market where the truth is known"),
    text: ({ market, run }) => market.calendar
      ? `These are real days. Dark ones were trained on, bright ones judge the policy. ${run.language_model ? "All judged days lie after the release of the model, so it cannot have read about them." : "Time only moves forward, and a week between them is left out."}`
      : "On real prices nobody knows the right answer, so a flat curve can mean no edge or a broken pipeline. Here the edges are planted. A pipeline that cannot find these must not be trusted with real ones.",
  },
  {
    station: "tasks",
    at: (events) => first(events, type("tasks")),
    title: "Windows without names or dates",
    text: () => "Language models have read about every famous crash. So a window carries no ticker, no date and no price level, only a few numbers and what they mean. The next 24 hours stay hidden.",
  },
  {
    station: "answers",
    at: (events) => first(events, (e) => e.type === "stage" && e.on && e.stage === "rollout"),
    title: "Many answers to the same window",
    text: ({ run }) => `${authors(run)} An answer may run a backtest, and it has to finish with an order. Some windows start from a compacted context that lost the rule about is_done.`,
  },
  {
    station: "answers",
    at: (events) => first(events, type("episodes")),
    title: "The future decides",
    text: () => "The hidden bars are revealed and every order is traded on them, with fees, slippage and a charge for risk. The white line is the average of the window. What the market did to everyone cancels out; what remains is the decision.",
  },
  {
    station: "answers",
    at: (events) => first(events, type("orders")),
    title: ({ run }) => (taught(run) ? "The averaging is done before the lesson" : "Every order gets a grade"),
    text: ({ run }) => taught(run)
      ? `Two windows can read the same and still pay differently. So before the first lesson a processor replayed ${whole(taught(run))} windows of this market, in seconds, and noted what all ${whole(graded(run))} orders earned, with fees, slippage and a charge for risk. The grade of an order is its average where the prompt reads the same. The model writes nothing here. It only says how likely it is to place each order.`
      : `The hidden bars are revealed, and the verifier trades all ${whole(graded(run))} orders of the list on them, with fees, slippage and a charge for risk. That takes a fraction of the time that writing a few answers takes, so nothing has to be written here. The model says how likely it is to place each order.`,
  },
  {
    station: "answers",
    at: (events) => first(events, type("fills")),
    title: "One order per window is real",
    text: ({ fills }) => `A replay cannot know what an order does to the price, because the market it replays never saw the order. So one order per window is really placed, ${fills.windows.length} in this step. The difference to its own replay shows what is missing, and from the next step on all grades are corrected.`,
  },
  {
    station: "model",
    at: (events) => first(events, type("train")),
    title: "Credit flows back into the model",
    text: ({ run }) => taught(run)
      ? "The model moves towards what the teacher would do, for all orders at once. Only small adapters on top of the frozen model change. The numbers are known by now, so all of the training goes into putting them where the model decides: into its weights."
      : run.orders
      ? "Every order that pays more than the others becomes more likely, all at once. Only small adapters on top of the frozen model change. A charge for leaving the undecided start keeps it from settling on one favourite strategy too early."
      : "The best answers of a group become more likely, the others less. Only small adapters on top of the frozen model change. A charge for drifting keeps it from settling on one favourite strategy too early.",
  },
  {
    station: "gate",
    at: (events) => first(events, (e) => e.type === "gate" && !e.passed),
    title: "A checkpoint is refused",
    text: ({ gate }) => `At step ${gate.step} the gate said no. ${sentence(gate.checks.find((c) => !c.passed))} Every look at the same exam raises the bar. And on scrambled futures the same orders must earn nothing, or the simulation would be looking ahead.`,
  },
  {
    station: "gate",
    at: (events) => first(events, (e) => e.type === "gate" && e.passed),
    title: "A new champion",
    text: ({ gate, eval: report }) => `At step ${gate.step} all six checks pass. The new champion earns ${signed(report.score, 3)} per window it has never seen, after costs and risk.`,
  },
  {
    station: "market",
    at: (events) => {
      const promoted = first(events, type("promoted"));
      return promoted < 0 ? -1 : promoted + first(events.slice(promoted), type("market"));
    },
    title: "The market answers",
    text: ({ market, markets }) => market.oracle === null
      ? "Time moves on: the next fold learns from three more months and is judged on the three after them."
      : `What was harvested shrinks. The best possible reward falls from ${signed(markets.at(-2).oracle, 3)} to ${signed(market.oracle, 3)}, and some setups become traps that only volume gives away.`,
  },
  {
    station: "gate",
    at: (events) => {
      const planted = first(events, (e) => e.type === "promoted" && e.traps_after);
      const last = events.findLastIndex(type("gate"));
      return planted >= 0 && last > planted ? last : -1;
    },
    part: "traps",
    title: (state) => {
      const { traps, real } = caution(state).at(-1);
      return traps.out > real.out + 0.25 ? "It learned to see the traps" : "Traps look like real setups";
    },
    text: (state) => {
      const { step, traps, real } = caution(state).at(-1);
      return `${unmarked(state.run).replace("gives it away", "gives a trap away")} At step ${step} the policy stays out of ${percent(traps.out)} of the traps, and of ${percent(real.out)} of the real setups.`;
    },
  },
  {
    station: "league",
    at: (events) => (events.some(type("league")) ? events.length - 1 : -1),
    title: (state) => {
      const { learning, frozen } = rivals(state).at(-1);
      return learning > frozen ? "Standing still loses" : "The first champion stays as it was";
    },
    text: (state) => {
      const { generation, learning, frozen } = rivals(state).at(-1);
      return `Blue is the first champion, left exactly as it was. In ${era(generation, state.market.calendar)} it earns ${signed(frozen, 3)} per window. The policy that kept learning earns ${signed(learning, 3)} on the same windows.`;
    },
  },
  {
    station: "overview",
    at: (events) => (events.some((e) => e.label === "base model") ? events.length - 1 : -1),
    title: "A rule that survives compaction",
    text: ({ evals }) => {
      const [before, now] = [evals.find((e) => e.label === "start"), evals.at(-1)];
      return `When it only knew the format, the model finished ${percent(before.finished)} of its orders with the rule in its context, and ${percent(before.finished_compacted)} once compaction had dropped it. Now it is ${percent(now.finished)} and ${percent(now.finished_compacted)}. A prompt can get lost; what is trained stays in the weights.`;
    },
  },
];

function sentence({ name, says }) {
  return `It failed "${name}": ${minus(says)}.`;
}

export class Tour {
  constructor(root, { player, look }) {
    Object.assign(this, { root, player, look });
  }

  get open() {
    return !this.root.hidden;
  }

  start() {
    this.stops = STOPS.map((stop) => ({ ...stop, index: stop.at(this.player.events) })).filter((stop) => stop.index >= 0);
    if (!this.stops.length) return;
    this.root.hidden = false;
    this.go(0);
  }

  close() {
    this.root.hidden = true;
  }

  go(k) {
    if (k < 0) return;
    if (k >= this.stops.length) return this.close();
    this.k = k;
    const stop = this.stops[k];
    // Stop right before the moment, then play it, so that its motion is seen.
    this.player.toggle(false);
    this.player.live = false;
    this.player.speed = 1;
    this.player.seek(stop.index);
    this.look(stop.station);
    this.root.toggleAttribute("data-stays", Boolean(stop.part));
    setTimeout(() => {
      if (!this.open || this.k !== k) return;
      this.player.next();
      // Where the screen has room for both, the text stays in view while the page moves down to the section.
      if (stop.part && getComputedStyle(this.root).position === "sticky") {
        const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
        document.getElementById(stop.part).scrollIntoView({ block: "end", behavior: calm ? "instant" : "smooth" });
      }
    }, 500);
    const state = this.player.preview();
    const button = (label, to, primary) =>
      h("button", { type: "button", class: primary ? "button primary" : "button", onclick: () => this.go(to) }, label);
    this.root.replaceChildren(
      h("h2", null, typeof stop.title === "function" ? stop.title(state) : stop.title),
      h("div", null,
        h("p", null, stop.text(state)),
        h("footer", null,
          h("span", null, `${k + 1} of ${this.stops.length}`),
          h("button", { type: "button", class: "button", onclick: () => this.close() }, "Close"),
          k > 0 && button("Back", k - 1),
          button(k === this.stops.length - 1 ? "Finish" : "Next", k + 1, true))),
    );
    this.root.querySelector(".primary").focus({ preventScroll: true });
  }
}
