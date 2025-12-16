import { expect, test } from "bun:test";
import { createPerceptron, predict, train } from "../src/1958-perceptronf";

test("functional perceptron learns AND gate", () => {
  const params = createPerceptron(2, 0.1, 25);
  const inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  const labels = [-1, -1, -1, 1];

  const { perceptron, history } = train(params, inputs, labels);

  expect(history.length).toBeGreaterThan(0);
  expect(predict(perceptron, [0, 0])).toBe(-1);
  expect(predict(perceptron, [0, 1])).toBe(-1);
  expect(predict(perceptron, [1, 0])).toBe(-1);
  expect(predict(perceptron, [1, 1])).toBe(1);
});

test("throws on mismatched lengths", () => {
  const params = createPerceptron(2);
  const inputs = [[0, 0]];
  const labels = [-1, 1];
  expect(() => train(params, inputs, labels)).toThrow();
});

test("throws on bad input shape", () => {
  const params = createPerceptron(2);
  expect(() => predict(params, [1])).toThrow();
});
