import { expect, test } from "bun:test";
import {
  buildVocabulary,
  createWord2Vec,
  getVector,
  similarity,
  train,
} from "../src/2013-word2vecf";

test("functional word2vec builds vocab and trains", () => {
  const params = createWord2Vec({ dim: 5, learningRate: 0.05, window: 1, negativeSamples: 2, minCount: 1 });
  const sentences = [
    ["a", "b", "c"],
    ["a", "b", "a"],
  ];

  buildVocabulary(params, sentences);
  expect(getVector(params, "a").length).toBe(5);

  const before = similarity(params, "a", "b");
  train(params, sentences, 3);
  const after = similarity(params, "a", "b");
  expect(Number.isFinite(after)).toBe(true);
  expect(Number.isFinite(before)).toBe(true);
});

test("functional word2vec similarity throws on OOV", () => {
  const params = createWord2Vec({ dim: 4 });
  buildVocabulary(params, [["x", "y"]]);
  expect(() => similarity(params, "x", "z")).toThrow();
});

test("functional word2vec buildVocabulary enforces minCount", () => {
  const params = createWord2Vec({ minCount: 2 });
  const sentences = [["rare"], ["common", "common"], ["common"]];
  buildVocabulary(params, sentences);
  expect(() => getVector(params, "rare")).toThrow();
  expect(getVector(params, "common").length).toBeGreaterThan(0);
});
