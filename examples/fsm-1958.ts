import Perceptron from "../src/1958-perceptron";
import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

type Ctx = {
  features: number[];
  dangerScore: number;
  enemyNearby: boolean;
};

// Train a perceptron quickly on a toy dataset: danger if sum > 0.5
const trainPerceptron = () => {
  const p = new Perceptron(2, 0.2, 30);
  const inputs = [
    [0, 0], // safe
    [0.2, 0.1], // safe-ish
    [0.4, 0.2], // borderline
    [0.6, 0.4], // danger
    [0.8, 0.6], // danger
  ];
  const labels = [-1, -1, -1, 1, 1];
  p.train(inputs, labels);
  return p;
};

const perceptron = trainPerceptron();

const registry: Record<string, Condition<Ctx>> = {
  dangerPerc: {
    eval: (ctx): ConditionResult => {
      const raw = perceptron.predict(ctx.features);
      // Pretend activation is dangerScore for illustration
      return { pass: raw > 0, score: raw, reason: raw > 0 ? "perc danger" : "perc safe" };
    },
  },
  safeHeuristic: {
    eval: (ctx): ConditionResult => ({ pass: ctx.dangerScore < 0.2 && !ctx.enemyNearby, reason: "heuristic safe" }),
  },
  timeout: {
    eval: (): ConditionResult => ({ pass: true, reason: "timeout" }),
  },
};

const config: FSMConfig<Ctx> = {
  initial: "patrol",
  states: {
    patrol: {
      id: "patrol",
      transitions: [
        { to: "engage", conditionId: "dangerPerc", minDwellMs: 0, priority: 2 },
        { to: "fallback", conditionId: "timeout", minDwellMs: 4000, maxDwellMs: 4000, priority: -1 },
      ],
    },
    engage: {
      id: "engage",
      transitions: [
        { to: "patrol", conditionId: "safeHeuristic", minDwellMs: 500, priority: 1 },
        { to: "fallback", conditionId: "timeout", minDwellMs: 5000, maxDwellMs: 5000, priority: -1 },
      ],
    },
    fallback: { id: "fallback", transitions: [] },
  },
};

export async function runFsm1958() {
  const logs: any[] = [];

  const fsm = buildFsm(config, registry, {
    initialCtx: { features: [0, 0], dangerScore: 0, enemyNearby: false },
    startTime: 0,
    log: (event) => logs.push(event),
  });

  const timeline: { t: number; features: number[]; enemyNearby: boolean }[] = [
    { t: 0, features: [0, 0], enemyNearby: false }, // safe
    { t: 800, features: [0.7, 0.6], enemyNearby: true }, // danger
    { t: 1600, features: [0.8, 0.5], enemyNearby: true }, // stay danger
    { t: 2600, features: [0.1, 0.1], enemyNearby: false }, // becomes safe
    { t: 3800, features: [0, 0], enemyNearby: false }, // still safe
  ];

  const stateTimeline: { time: number; state: string }[] = [];

  for (const step of timeline) {
    const f0 = step.features[0] ?? 0;
    const f1 = step.features[1] ?? 0;
    fsm.setCtx((prev) => ({ ...prev, features: step.features, enemyNearby: step.enemyNearby, dangerScore: f0 + f1 }));
    fsm.step(step.t);
    stateTimeline.push({ time: step.t, state: fsm.state() });
  }

  console.log("=== FSM example: perceptron (1958) ===");
  console.log("state timeline:");
  console.table(stateTimeline);

  console.log("transitions:");
  console.table(logs.map((e) => ({ time: e.time, from: e.from, to: e.to, condition: e.conditionId, timeout: e.timeout })));
}

if (import.meta.main) {
  await runFsm1958();
}
