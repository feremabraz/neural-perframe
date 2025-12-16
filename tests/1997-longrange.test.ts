import { expect, test } from "bun:test";
import LongRangeLSTM from "../src/1997-longrange";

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
  const i = 1 / (1 + Math.exp(-1)); // sigmoid(1)
  const g = Math.tanh(1);
  const c = i * g;
  const h = i * Math.tanh(c); // oGate = i (since o uses same pre-activation as i here)
  return { c, h };
};

const expectedStep2 = () => {
  // use prevC from step1 and same gates (f=0.5, i=o=sigmoid(1), g=tanh(1))
  const i = 1 / (1 + Math.exp(-1));
  const g = Math.tanh(1);
  const f = 0.5;
  const prevC = expectedStep1().c;
  const c = f * prevC + i * g;
  const h = i * Math.tanh(c);
  return { c, h };
};

test("LSTM step produces deterministic output with fixed weights", () => {
  const lstm = new LongRangeLSTM(1, 1);
  (lstm as any).weights = makeDeterministicWeights();
  lstm.reset();

  const state = lstm.step([1]);
  const { h, c } = expectedStep1();
  expect(state.h[0]).toBeCloseTo(h, 6);
  expect(state.c[0]).toBeCloseTo(c, 6);
});

test("LSTM forward carries state across timesteps", () => {
  const lstm = new LongRangeLSTM(1, 1);
  (lstm as any).weights = makeDeterministicWeights();
  lstm.reset();

  const { outputs, final } = lstm.forward([[1], [1]]);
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

test("LSTM throws on bad input length", () => {
  const lstm = new LongRangeLSTM(1, 1);
  expect(() => lstm.step([])).toThrow();
});
