import { Bench } from "tinybench";
import Word2Vec from "../src/2013-word2vec";
import { buildVocabulary, createWord2Vec, similarity as simFn, train as trainFn } from "../src/2013-word2vecf";

const sentences = [
  ["a", "b", "c", "a", "b", "a"],
  ["b", "c", "d", "b", "d", "b"],
];

export const runBench2013 = async () => {
  const oop = new Word2Vec({ dim: 16, learningRate: 0.05, window: 2, negativeSamples: 2, minCount: 1 });
  oop.buildVocabulary(sentences);
  oop.train(sentences, 1);

  const func = createWord2Vec({ dim: 16, learningRate: 0.05, window: 2, negativeSamples: 2, minCount: 1 });
  buildVocabulary(func, sentences);
  trainFn(func, sentences, 1);

  const bench = new Bench({ time: 500, iterations: 200 });

  bench
    .add("similarity oop", () => {
      oop.similarity("a", "b");
    })
    .add("similarity functional", () => {
      simFn(func, "a", "b");
    });

  await bench.run();

  const formatHz = (hz: number) => hz.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const format = (name: string, hz: number, margin: number) => {
    return {
      "2013-word2vec": name,
      "ops/sec": formatHz(hz),
      "rme (%)": Number(margin.toFixed(2)),
    };
  };

  const results = bench.tasks.map((task) =>
    format(task.name, task.result?.hz ?? 0, task.result?.rme ?? 0)
  );
  console.table(results);
};

if (import.meta.main) {
  runBench2013();
}
