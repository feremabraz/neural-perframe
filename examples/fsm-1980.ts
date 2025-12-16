import { createNeocognitron, predict } from "../src/1980-neocognitronf";
import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

type Heatmap = number[][];

type Ctx = {
  pattern: number;
};

const neo = createNeocognitron([
  {
    sKernels: [
      [
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
      ], // vertical lane
      [
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
      ], // horizontal lane
      [
        [1, 0, 1],
        [0, 1, 0],
        [1, 0, 1],
      ], // surround burst
    ],
    poolSize: 1,
  },
]);

const registry: Record<string, Condition<Ctx>> = {
  lineBeam: {
    eval: (ctx): ConditionResult => ({ pass: ctx.pattern === 0, reason: "vertical focus" }),
  },
  sweep: {
    eval: (ctx): ConditionResult => ({ pass: ctx.pattern === 1, reason: "horizontal sweep" }),
  },
  nova: {
    eval: (ctx): ConditionResult => ({ pass: ctx.pattern === 2, reason: "surround pressure" }),
  },
  reset: { eval: (): ConditionResult => ({ pass: true, reason: "timeout" }) },
};

const config: FSMConfig<Ctx> = {
  initial: "scan",
  states: {
    scan: {
      id: "scan",
      transitions: [
        { to: "beam", conditionId: "lineBeam", minDwellMs: 0, priority: 2 },
        { to: "sweep", conditionId: "sweep", minDwellMs: 0, priority: 2 },
        { to: "nova", conditionId: "nova", minDwellMs: 0, priority: 1 },
        { to: "scan", conditionId: "reset", minDwellMs: 3000, maxDwellMs: 3000, priority: -1 },
      ],
    },
    beam: {
      id: "beam",
      transitions: [{ to: "scan", conditionId: "reset", minDwellMs: 1500, maxDwellMs: 1500, priority: -1 }],
    },
    sweep: {
      id: "sweep",
      transitions: [{ to: "scan", conditionId: "reset", minDwellMs: 1500, maxDwellMs: 1500, priority: -1 }],
    },
    nova: {
      id: "nova",
      transitions: [{ to: "scan", conditionId: "reset", minDwellMs: 1500, maxDwellMs: 1500, priority: -1 }],
    },
  },
};

const maps: Heatmap[] = [
  [
    [0, 0.9, 0],
    [0, 0.7, 0],
    [0, 0.8, 0],
  ], // vertical lane
  [
    [0, 0, 0],
    [0.8, 0.9, 0.7],
    [0, 0, 0],
  ], // horizontal sweep
  [
    [0.6, 0.1, 0.5],
    [0.2, 0.9, 0.3],
    [0.5, 0.1, 0.6],
  ], // surround cluster
];

const getHeatmap = (idx: number): Heatmap => {
  const map = maps[idx];
  if (!map) {
    throw new Error("heatmap missing for index " + idx);
  }
  return map;
};

export async function runFsm1980() {
  const logs: any[] = [];
  const fsm = buildFsm(config, registry, {
    initialCtx: { pattern: 0 },
    startTime: 0,
    log: (event) => logs.push(event),
  });

  const timeline: { t: number; heatmap: Heatmap }[] = [
    { t: 0, heatmap: getHeatmap(0) },
    { t: 900, heatmap: getHeatmap(1) },
    { t: 1800, heatmap: getHeatmap(2) },
  ];

  const stateTimeline: { time: number; state: string; pattern: number }[] = [];

  for (const stepInput of timeline) {
    const pattern = predict(neo, stepInput.heatmap);
    fsm.setCtx((prev) => ({ ...prev, pattern }));
    fsm.step(stepInput.t);
    stateTimeline.push({ time: stepInput.t, state: fsm.state(), pattern });
  }

  console.log("=== FSM example: Neocognitron ability (1980) ===");
  console.log("state timeline:");
  console.table(stateTimeline);

  console.log("transitions:");
  console.table(logs.map((e) => ({ time: e.time, from: e.from, to: e.to, condition: e.conditionId, timeout: e.timeout })));
}

if (import.meta.main) {
  await runFsm1980();
}
