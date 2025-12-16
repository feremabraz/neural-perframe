import { expect, test } from "bun:test";
import { createLongRangeLSTM, forward, step, zeroState } from "../src/1997-longrangef";

const makeDeterministicWeights = () => ({
  wi: [[1]],
  wf: [[0]],
  wo: [[1]],
  wg: [[1]],
  ui: [[0]],
  uf: [[0]],
  uo: [[0]],
  ug: [[0]],
  bi: [0],
  bf: [0],
  bo: [0],
  bg: [0],
});

const expectedStep1 = () => {
  const i = 1 / (1 + Math.exp(-1));
  const g = Math.tanh(1);
  const c = i * g;
  const h = i * Math.tanh(c);
  return { c, h };
};

const expectedStep2 = () => {
  const i = 1 / (1 + Math.exp(-1));
  const g = Math.tanh(1);
  const f = 0.5;
  const prevC = expectedStep1().c;
  const c = f * prevC + i * g;
  const h = i * Math.tanh(c);
  return { c, h };
};

test("functional step reuses provided buffers and matches expected output", () => {
  const params = createLongRangeLSTM(1, 1);
  params.weights = makeDeterministicWeights();

  const initial = zeroState(1);
  const outState = zeroState(1);
  const scratch = { gateI: [0], gateF: [0], gateO: [0], gateG: [0] };

  const returned = step(params, initial, [1], outState, scratch);
  expect(returned).toBe(outState);

  const { h, c } = expectedStep1();
  expect(outState.h[0]).toBeCloseTo(h, 6);
  expect(outState.c[0]).toBeCloseTo(c, 6);
});

test("functional forward carries state across timesteps", () => {
  const params = createLongRangeLSTM(1, 1);
  params.weights = makeDeterministicWeights();

  const { outputs, final } = forward(params, [[1], [1]]);
  const step1 = expectedStep1();
  const step2 = expectedStep2();

  expect(outputs.length).toBe(2);
  const first = outputs[0];
  const second = outputs[1];
  if (!first || !second) {
    throw new Error("outputs missing timesteps");
  }

  expect(first[0]).toBeCloseTo(step1.h, 6);
  expect(second[0]).toBeCloseTo(step2.h, 6);
  expect(final.h[0]).toBeCloseTo(step2.h, 6);
  expect(final.c[0]).toBeCloseTo(step2.c, 6);
});

test("functional step rejects bad input length", () => {
  const params = createLongRangeLSTM(1, 1);
  expect(() => step(params, zeroState(1), [], undefined, undefined)).toThrow();
});
