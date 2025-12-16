import { expect, test } from "bun:test";
import Word2Vec from "../src/2013-word2vec";

test("word2vec builds vocab and trains skip-gram", () => {
  const model = new Word2Vec({ dim: 5, learningRate: 0.05, window: 1, negativeSamples: 2, minCount: 1 });
  const sentences = [
    ["a", "b", "c"],
    ["a", "b", "a"],
  ];

  model.buildVocabulary(sentences);
  expect(model.getVector("a").length).toBe(5);
  expect(() => model.getVector("missing")).toThrow();

  const before = model.similarity("a", "b");
  model.train(sentences, 3);
  const after = model.similarity("a", "b");
  // Training should adjust similarity; we just ensure it stays finite and is a number.
  expect(Number.isFinite(after)).toBe(true);
  expect(Number.isFinite(before)).toBe(true);
});

test("word2vec similarity throws on OOV", () => {
  const model = new Word2Vec({ dim: 4 });
  model.buildVocabulary([["x", "y"]]);
  expect(() => model.similarity("x", "z")).toThrow();
});

test("word2vec buildVocabulary enforces minCount", () => {
  const model = new Word2Vec({ minCount: 2 });
  const sentences = [["rare"], ["common", "common"], ["common"]];
  model.buildVocabulary(sentences);
  expect(() => model.getVector("rare")).toThrow();
  expect(model.getVector("common").length).toBeGreaterThan(0);
});
