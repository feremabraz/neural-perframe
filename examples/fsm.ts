import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

type Ctx = {
  enemyNearby: boolean;
  threat: number; // 0..1 threat score
  hp: number;
};

const registry: Record<string, Condition<Ctx>> = {
  enemyNear: {
    eval: (ctx): ConditionResult => ({ pass: ctx.enemyNearby, reason: ctx.enemyNearby ? "enemy spotted" : "no enemy" }),
  },
  dangerHigh: {
    eval: (ctx): ConditionResult => ({ pass: ctx.threat > 0.75 || ctx.hp < 30, score: ctx.threat, reason: "danger high" }),
  },
  safe: {
    eval: (ctx): ConditionResult => ({ pass: !ctx.enemyNearby && ctx.threat < 0.3, score: 1 - ctx.threat, reason: "area clear" }),
  },
  timeout: {
    eval: (): ConditionResult => ({ pass: true, reason: "timeout" }),
  },
};

const config: FSMConfig<Ctx> = {
  initial: "explore",
  states: {
    explore: {
      id: "explore",
      transitions: [
        { to: "combat", conditionId: "enemyNear", priority: 2 },
        { to: "fallback", conditionId: "timeout", minDwellMs: 4000, maxDwellMs: 4000, priority: -1 },
      ],
    },
    combat: {
      id: "combat",
      transitions: [
        { to: "retreat", conditionId: "dangerHigh", minDwellMs: 500, priority: 2 },
        { to: "explore", conditionId: "safe", minDwellMs: 500, priority: 1 },
        { to: "fallback", conditionId: "timeout", minDwellMs: 6000, maxDwellMs: 6000, priority: -1 },
      ],
    },
    retreat: {
      id: "retreat",
      transitions: [
        { to: "explore", conditionId: "safe", minDwellMs: 1000, priority: 1 },
        { to: "fallback", conditionId: "timeout", minDwellMs: 8000, maxDwellMs: 8000, priority: -1 },
      ],
    },
    fallback: { id: "fallback", transitions: [] },
  },
};

export async function runFsm() {
  const logs: any[] = [];

  const fsm = buildFsm(config, registry, {
    initialCtx: { enemyNearby: false, threat: 0.1, hp: 100 },
    startTime: 0,
    log: (event) => logs.push(event),
  });

  const timeline = [
    { t: 0, update: { enemyNearby: false, threat: 0.1, hp: 100 } },
    { t: 1000, update: { enemyNearby: true, threat: 0.6, hp: 80 } },
    { t: 2000, update: { enemyNearby: true, threat: 0.9, hp: 35 } },
    { t: 3200, update: { enemyNearby: false, threat: 0.2, hp: 35 } },
    { t: 4500, update: { enemyNearby: false, threat: 0.1, hp: 35 } },
  ];

  const stateTimeline: { time: number; state: string }[] = [];

  for (const step of timeline) {
    fsm.setCtx((prev) => ({ ...prev, ...step.update }));
    fsm.step(step.t);
    stateTimeline.push({ time: step.t, state: fsm.state() });
  }

  console.log("=== FSM example: heuristic ===");
  console.log("state timeline:");
  console.table(stateTimeline);

  console.log("transitions:");
  console.table(logs.map((e) => ({ time: e.time, from: e.from, to: e.to, condition: e.conditionId, timeout: e.timeout })));
}

if (import.meta.main) {
  await runFsm();
}
