import { expect, test } from "bun:test";
import { createNeocognitron, predict } from "../src/1980-neocognitronf";

const ones2x2 = [
  [1, 1],
  [1, 1],
];

const zeros2x2 = [
  [0, 0],
  [0, 0],
];

test("functional predict chooses strongest kernel", () => {
  const model = createNeocognitron([
    {
      sKernels: [
        [
          [1, 1],
          [1, 1],
        ],
        [
          [-1, -1],
          [-1, -1],
        ],
      ],
      poolSize: 1,
      poolStride: 1,
    },
  ]);

  const pred = predict(model, ones2x2);
  expect(pred).toBe(0);
});

test("functional predict on zeros returns first kernel tie", () => {
  const model = createNeocognitron([
    { sKernels: [[[1, 0],[0, 1]], [[1, 1],[1, 1]]], poolSize: 1, poolStride: 1 },
  ]);
  const pred = predict(model, zeros2x2);
  expect(pred).toBe(0);
});
