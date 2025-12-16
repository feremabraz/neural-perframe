import { Bench } from "tinybench";
import Perceptron from "../src/1958-perceptron";
import { createPerceptron, predict as predictFn, train as trainFn } from "../src/1958-perceptronf";

const inputs = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
];
const labels = [-1, -1, -1, 1];

export const runBench1958 = async () => {
  // Prepare models (train once so the benchmark measures prediction only)
  const oop = new Perceptron(2, 0.1, 25);
  oop.train(inputs, labels);
  const funcTrained = (() => {
    const params = createPerceptron(2, 0.1, 25);
    const { perceptron } = trainFn(params, inputs, labels);
    return perceptron;
  })();

  const bench = new Bench({ time: 500, iterations: 1_000 });

  bench
    .add("predict oop", () => {
      oop.predict([1, 1]);
    })
    .add("predict functional", () => {
      predictFn(funcTrained, [1, 1]);
    });

  await bench.run();

  const formatHz = (hz: number) => hz.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const format = (name: string, hz: number, margin: number) => {
    return {
      "1958-perceptron": name,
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
  runBench1958();
}
