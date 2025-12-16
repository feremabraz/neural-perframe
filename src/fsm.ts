import { z } from "zod";

export type StateId = string;

export type ConditionResult = {
  pass: boolean;
  score?: number;
  reason?: string;
};

export interface Condition<Ctx = unknown> {
  eval(ctx: Ctx): ConditionResult;
}

export type Transition = {
  to: StateId;
  conditionId: string;
  priority?: number; // higher first
  hysteresis?: number; // if set, score must exceed this
  cooldownMs?: number;
  minDwellMs?: number; // debounce: do not leave before this time
  maxDwellMs?: number; // timeout: unconditional escape when exceeded
};

export type StateDef<Ctx = unknown> = {
  id: StateId;
  onEnter?: (ctx: Ctx) => void;
  onExit?: (ctx: Ctx) => void;
  tick?: (ctx: Ctx, dt: number) => void;
  transitions: Transition[];
};

export type FSMConfig<Ctx = unknown> = {
  initial: StateId;
  states: Record<StateId, StateDef<Ctx>>;
};

export type TransitionEvent = {
  time: number;
  from: StateId;
  to: StateId;
  conditionId: string;
  score?: number;
  reason?: string;
  timeout: boolean;
};

const transitionSchema = z.object({
  to: z.string(),
  conditionId: z.string(),
  priority: z.number().optional(),
  hysteresis: z.number().optional(),
  cooldownMs: z.number().min(0).optional(),
  minDwellMs: z.number().min(0).optional(),
  maxDwellMs: z.number().min(0).optional(),
});

const stateSchema = z.object({
  id: z.string(),
  transitions: z.array(transitionSchema),
  onEnter: z.function().args(z.any()).returns(z.any()).optional(),
  onExit: z.function().args(z.any()).returns(z.any()).optional(),
  tick: z.function().args(z.any(), z.number()).returns(z.any()).optional(),
});

const configSchema = z.object({
  initial: z.string(),
  states: z.record(stateSchema),
});

function ensureConditions<Ctx>(config: FSMConfig<Ctx>, registry: Record<string, Condition<Ctx>>): void {
  const missing = new Set<string>();
  const unknownStates = new Set<string>();

  if (!config.states[config.initial]) {
    throw new Error(`initial state \"${config.initial}\" is not defined in states`);
  }

  for (const [key, state] of Object.entries(config.states)) {
    if (state.id !== key) {
      throw new Error(`state key \"${key}\" must match state.id \"${state.id}\"`);
    }

    for (const t of state.transitions) {
      if (!config.states[t.to]) {
        unknownStates.add(t.to);
      }
      if (!registry[t.conditionId]) {
        missing.add(t.conditionId);
      }
    }
  }

  if (missing.size > 0) {
    throw new Error(`missing conditionIds in registry: ${Array.from(missing).join(",")}`);
  }
  if (unknownStates.size > 0) {
    throw new Error(`transitions point to unknown states: ${Array.from(unknownStates).join(",")}`);
  }
}

export function validateConfig<Ctx>(config: FSMConfig<Ctx>, registry: Record<string, Condition<Ctx>>): FSMConfig<Ctx> {
  const parsed = configSchema.parse(config);
  ensureConditions(parsed, registry);
  return parsed;
}

export function buildFsm<Ctx>(
  config: FSMConfig<Ctx>,
  registry: Record<string, Condition<Ctx>>,
  options?: { log?: (event: TransitionEvent) => void; initialCtx?: Ctx; startTime?: number }
) {
  const validated = validateConfig(config, registry);
  let ctx: Ctx = options?.initialCtx ?? ({} as Ctx);
  let current: StateId = validated.initial;
  let lastEnter: number = options?.startTime ?? 0;
  const lastFire: Record<string, number> = {};

  const initialState = validated.states[current];
  if (!initialState) {
    throw new Error(`initial state ${current} missing after validation`);
  }
  initialState.onEnter?.(ctx);

  function state(): StateId {
    return current;
  }

  function setCtx(next: Ctx | ((prev: Ctx) => Ctx)): Ctx {
    ctx = typeof next === "function" ? (next as (prev: Ctx) => Ctx)(ctx) : next;
    return ctx;
  }

  function step(now: number): void {
    const stateDef = validated.states[current];
    if (!stateDef) {
      throw new Error(`unknown current state ${current}`);
    }

    const dt = now - lastEnter;
    stateDef.tick?.(ctx, dt);

    const ordered = [...stateDef.transitions].sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    for (const t of ordered) {
      const dwell = now - lastEnter;
      if (t.minDwellMs !== undefined && dwell < t.minDwellMs) continue;

      const maxDwellExceeded = t.maxDwellMs !== undefined && dwell > t.maxDwellMs;
      const last = lastFire[t.conditionId] ?? Number.NEGATIVE_INFINITY;
      if (!maxDwellExceeded && t.cooldownMs !== undefined && now - last < t.cooldownMs) continue;

      const cond = registry[t.conditionId];
      if (!cond) {
        throw new Error(`unknown condition ${t.conditionId}`);
      }

      const { pass, score, reason } = cond.eval(ctx);
      const marginOk = t.hysteresis !== undefined ? (score ?? 0) > t.hysteresis : pass;
      const shouldFire = maxDwellExceeded || (pass && marginOk);

      if (!shouldFire) continue;

      stateDef.onExit?.(ctx);
      current = t.to;
      lastEnter = now;
      lastFire[t.conditionId] = now;
      const nextState = validated.states[current];
      nextState?.onEnter?.(ctx);

      options?.log?.({
        time: now,
        from: stateDef.id,
        to: current,
        conditionId: t.conditionId,
        score,
        reason: maxDwellExceeded ? reason ?? "timeout" : reason,
        timeout: maxDwellExceeded,
      });
      return;
    }
  }

  return {
    step,
    state,
    ctx: () => ctx,
    setCtx,
  };
}
