import { expect, test } from "bun:test";
import Perceptron from "../src/1958-perceptron";

test("Perceptron learns AND gate", () => {
  const p = new Perceptron(2, 0.1, 25);
  const inputs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  const labels = [-1, -1, -1, 1];

  const history = p.train(inputs, labels);

  expect(history.length).toBeGreaterThan(0);
  expect(p.predict([0, 0])).toBe(-1);
  expect(p.predict([0, 1])).toBe(-1);
  expect(p.predict([1, 0])).toBe(-1);
  expect(p.predict([1, 1])).toBe(1);
});

test("throws on mismatched input length", () => {
  const p = new Perceptron(2);
  expect(() => p.predict([1])).toThrow();
});

test("throws on mismatched training data and labels", () => {
  const p = new Perceptron(2);
  const inputs = [[0, 0]];
  const labels = [-1, 1];
  expect(() => p.train(inputs, labels)).toThrow();
});
