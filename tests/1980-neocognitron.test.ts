import { expect, test } from "bun:test";
import Neocognitron from "../src/1980-neocognitron";

const ones2x2 = [
  [1, 1],
  [1, 1],
];

const zeros2x2 = [
  [0, 0],
  [0, 0],
];

test("predict chooses strongest kernel", () => {
  const model = new Neocognitron([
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

  const pred = model.predict(ones2x2);
  expect(pred).toBe(0);
});

test("predict on zeros returns first kernel tie", () => {
  const model = new Neocognitron([
    { sKernels: [[[1, 0],[0, 1]], [[1, 1],[1, 1]]], poolSize: 1, poolStride: 1 },
  ]);
  const pred = model.predict(zeros2x2);
  expect(pred).toBe(0);
});
