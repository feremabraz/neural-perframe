import { step, type LSTMParams, zeroState } from "../src/1997-longrangef";
import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

// Deterministic-ish LSTM tuned for smoothing input rhythm; weights chosen to favor
// short, consistent intervals accumulating flow and decay on longer gaps.
const lstm: LSTMParams = {
  inputSize: 1,
  hiddenSize: 1,
  weights: {
    wi: [[3]],
    wf: [[1.2]],
    wo: [[1]],
    wg: [[2.5]],
    ui: [[0.4]],
    uf: [[0.3]],
    uo: [[0.5]],
    ug: [[0.6]],
    bi: [0],
    bf: [0.2],
    bo: [0],
    bg: [0],
  },
};

const normalizeInterval = (ms: number): number => {
  // Map fast presses (200ms) toward 1, slow (700ms) toward 0.
  const clamped = Math.min(Math.max(ms, 200), 700);
  return (700 - clamped) / 500;
};

type Ctx = {
  intervalMs: number;
  comboFlow: number;
  fatigue: number;
};

const registry: Record<string, Condition<Ctx>> = {
  comboReady: {
    eval: (ctx): ConditionResult => ({
      pass: ctx.comboFlow > 0.35 && ctx.intervalMs < 380,
      score: ctx.comboFlow,
      reason: ctx.comboFlow > 0.35 ? "window open" : "flow low",
    }),
  },
  fatigued: {
    eval: (ctx): ConditionResult => ({ pass: ctx.fatigue > 0.65, score: ctx.fatigue, reason: "fatigue high" }),
  },
  reset: { eval: (): ConditionResult => ({ pass: true, reason: "timeout" }) },
  cooled: {
    eval: (ctx): ConditionResult => ({ pass: ctx.comboFlow < 0.15 && ctx.fatigue < 0.5, reason: "recovered" }),
  },
};

const config: FSMConfig<Ctx> = {
  initial: "neutral",
  states: {
    neutral: {
      id: "neutral",
      transitions: [
        { to: "combo", conditionId: "comboReady", minDwellMs: 0, priority: 2 },
        { to: "recover", conditionId: "fatigued", minDwellMs: 0, priority: 1 },
        { to: "recover", conditionId: "reset", minDwellMs: 4000, maxDwellMs: 4000, priority: -1 },
      ],
    },
    combo: {
      id: "combo",
      transitions: [
        { to: "neutral", conditionId: "cooled", minDwellMs: 500, priority: 1 },
        { to: "recover", conditionId: "fatigued", minDwellMs: 500, priority: 2 },
        { to: "recover", conditionId: "reset", minDwellMs: 2500, maxDwellMs: 2500, priority: -1 },
      ],
    },
    recover: {
      id: "recover",
      transitions: [
        { to: "neutral", conditionId: "cooled", minDwellMs: 800, priority: 1 },
        { to: "combo", conditionId: "comboReady", minDwellMs: 800, priority: 0 },
        { to: "recover", conditionId: "reset", minDwellMs: 6000, maxDwellMs: 6000, priority: -1 },
      ],
    },
  },
};

export async function runFsm1997() {
  const logs: any[] = [];
  let state = zeroState(lstm.hiddenSize);
  const scratch = { gateI: [0], gateF: [0], gateO: [0], gateG: [0] };

  const fsm = buildFsm(config, registry, {
    initialCtx: { intervalMs: 500, comboFlow: 0, fatigue: 0 },
    startTime: 0,
    log: (event) => logs.push(event),
  });

  const rhythm: { t: number; interval: number }[] = [
    { t: 0, interval: 520 },
    { t: 600, interval: 340 },
    { t: 1200, interval: 310 },
    { t: 1800, interval: 280 },
    { t: 2500, interval: 450 },
    { t: 3200, interval: 380 },
    { t: 4000, interval: 520 },
  ];

  const stateTimeline: { time: number; state: string; comboFlow: number; intervalMs: number }[] = [];

  for (const stepInput of rhythm) {
    const normalized = normalizeInterval(stepInput.interval);
    const nextState = zeroState(lstm.hiddenSize);
    state = step(lstm, state, [normalized], nextState, scratch);
    const comboFlow = state.h[0] ?? 0;
    const fatigue = Math.min(1, Math.max(0, comboFlow * 0.4 + normalized * 0.2));

    fsm.setCtx((prev) => ({ ...prev, intervalMs: stepInput.interval, comboFlow, fatigue }));
    fsm.step(stepInput.t);
    stateTimeline.push({ time: stepInput.t, state: fsm.state(), comboFlow: Number(comboFlow.toFixed(3)), intervalMs: stepInput.interval });
  }

  console.log("=== FSM example: LSTM combo timing (1997) ===");
  console.log("state timeline:");
  console.table(stateTimeline);

  console.log("transitions:");
  console.table(logs.map((e) => ({ time: e.time, from: e.from, to: e.to, condition: e.conditionId, timeout: e.timeout })));
}

if (import.meta.main) {
  await runFsm1997();
}
