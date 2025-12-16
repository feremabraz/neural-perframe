import { expect, test } from "bun:test";
import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

type Ctx = { score?: number };

function makeCondition(fn: () => ConditionResult): Condition<Ctx> {
  return {
    eval: () => fn(),
  };
}

test("priority ordering picks highest", () => {
  const registry: Record<string, Condition<Ctx>> = {
    low: makeCondition(() => ({ pass: true })),
    high: makeCondition(() => ({ pass: true })),
  };

  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [
          { to: "low", conditionId: "low", priority: 0 },
          { to: "high", conditionId: "high", priority: 10 },
        ],
      },
      low: { id: "low", transitions: [] },
      high: { id: "high", transitions: [] },
    },
  };

  const fsm = buildFsm(config, registry);
  fsm.step(0);
  expect(fsm.state()).toBe("high");
});

test("min dwell blocks early, then allows", () => {
  const registry: Record<string, Condition<Ctx>> = {
    go: makeCondition(() => ({ pass: true })),
  };

  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [{ to: "run", conditionId: "go", minDwellMs: 5 }],
      },
      run: { id: "run", transitions: [] },
    },
  };

  const fsm = buildFsm(config, registry, { startTime: 0 });
  fsm.step(3); // too early
  expect(fsm.state()).toBe("idle");
  fsm.step(5); // at min dwell boundary
  expect(fsm.state()).toBe("run");
});

test("max dwell triggers unconditional timeout", () => {
  const registry: Record<string, Condition<Ctx>> = {
    never: makeCondition(() => ({ pass: false })),
  };

  const events: any[] = [];

  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [
          { to: "fallback", conditionId: "never", maxDwellMs: 10 },
        ],
      },
      fallback: { id: "fallback", transitions: [] },
    },
  };

  const fsm = buildFsm(config, registry, { log: (e) => events.push(e), startTime: 0 });
  fsm.step(5);
  expect(fsm.state()).toBe("idle");
  fsm.step(11); // exceed max dwell
  expect(fsm.state()).toBe("fallback");
  expect(events.at(-1)).toMatchObject({ timeout: true, from: "idle", to: "fallback" });
});

test("cooldown prevents immediate re-fire across states", () => {
  const registry: Record<string, Condition<Ctx>> = {
    go: makeCondition(() => ({ pass: true })),
  };

  const config: FSMConfig<Ctx> = {
    initial: "A",
    states: {
      A: {
        id: "A",
        transitions: [{ to: "B", conditionId: "go", cooldownMs: 5 }],
      },
      B: {
        id: "B",
        transitions: [{ to: "A", conditionId: "go", cooldownMs: 5 }],
      },
    },
  };

  const fsm = buildFsm(config, registry, { startTime: 0 });
  fsm.step(0); // A -> B
  expect(fsm.state()).toBe("B");
  fsm.step(2); // cooldown blocks return
  expect(fsm.state()).toBe("B");
  fsm.step(6); // cooldown elapsed
  expect(fsm.state()).toBe("A");
});

test("hysteresis uses score threshold", () => {
  let score = 0.4;
  const registry: Record<string, Condition<Ctx>> = {
    gate: makeCondition(() => ({ pass: true, score })),
  };

  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [{ to: "go", conditionId: "gate", hysteresis: 0.5 }],
      },
      go: { id: "go", transitions: [] },
    },
  };

  const fsm = buildFsm(config, registry, { startTime: 0 });
  fsm.step(0);
  expect(fsm.state()).toBe("idle");
  score = 0.6;
  fsm.step(1);
  expect(fsm.state()).toBe("go");
});

test("unknown condition id throws at build", () => {
  const registry: Record<string, Condition<Ctx>> = {};
  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [{ to: "next", conditionId: "missing" }],
      },
      next: { id: "next", transitions: [] },
    },
  };

  expect(() => buildFsm(config, registry)).toThrow();
});

test("logging captures timeout reason", () => {
  const registry: Record<string, Condition<Ctx>> = {
    sometimes: makeCondition(() => ({ pass: false, reason: "not yet" })),
  };
  const events: any[] = [];

  const config: FSMConfig<Ctx> = {
    initial: "idle",
    states: {
      idle: {
        id: "idle",
        transitions: [{ to: "next", conditionId: "sometimes", maxDwellMs: 3 }],
      },
      next: { id: "next", transitions: [] },
    },
  };

  const fsm = buildFsm(config, registry, { log: (e) => events.push(e), startTime: 0 });
  fsm.step(4);
  expect(events).toHaveLength(1);
  expect(events[0]).toMatchObject({ timeout: true, from: "idle", to: "next" });
});
