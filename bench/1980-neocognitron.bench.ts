import { Bench } from "tinybench";
import Neocognitron from "../src/1980-neocognitron";
import { createNeocognitron, predict as predictFn } from "../src/1980-neocognitronf";

const stageConfig = {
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
};

const input: number[][] = [
  [1, 1],
  [1, 1],
];

export const runBench1980 = async () => {
  const oop = new Neocognitron([stageConfig]);
  const funcModel = createNeocognitron([stageConfig]);

  const bench = new Bench({ time: 500, iterations: 1_000 });

  bench
    .add("predict oop", () => {
      oop.predict(input);
    })
    .add("predict functional", () => {
      predictFn(funcModel, input);
    });

  await bench.run();

  const formatHz = (hz: number) => hz.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const format = (name: string, hz: number, margin: number) => {
    return {
      "1980-neocognitron": name,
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
  runBench1980();
}
