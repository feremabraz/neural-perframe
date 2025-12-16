import { Bench } from "tinybench";
import LongRangeLSTM from "../src/1997-longrange";
import { createLongRangeLSTM, forward as forwardFn, step as stepFn, zeroState } from "../src/1997-longrangef";

const seq: number[][] = [[1], [1], [1], [1]];

const makeTrainedOOP = () => {
  const lstm = new LongRangeLSTM(1, 4);
  // leave random weights; we benchmark forward only
  return lstm;
};

const makeTrainedFunc = () => {
  const params = createLongRangeLSTM(1, 4);
  return params;
};

export const runBench1997 = async () => {
  const oop = makeTrainedOOP();
  const func = makeTrainedFunc();

  const bench = new Bench({ time: 500, iterations: 500 });

  const funcState = zeroState(func.hiddenSize);
  const funcOut = zeroState(func.hiddenSize);
  const scratch = { gateI: Array(func.hiddenSize).fill(0), gateF: Array(func.hiddenSize).fill(0), gateO: Array(func.hiddenSize).fill(0), gateG: Array(func.hiddenSize).fill(0) };

  bench
    .add("step oop", () => {
      oop.step([1]);
    })
    .add("forward oop (len=4)", () => {
      oop.forward(seq);
    })
    .add("step functional (reused buffers)", () => {
      stepFn(func, funcState, [1], funcOut, scratch);
    })
    .add("forward functional (len=4)", () => {
      forwardFn(func, seq);
    });

  await bench.run();

  const formatHz = (hz: number) => hz.toLocaleString("en-US", { maximumFractionDigits: 0 });
  const format = (name: string, hz: number, margin: number) => {
    return {
      "1997-longrange": name,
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
  runBench1997();
}
