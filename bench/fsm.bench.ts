import { Bench } from "tinybench";
import { buildFsm } from "../src/fsm";
import type { Condition, FSMConfig } from "../src/fsm";

type Ctx = Record<string, never>;

const registry: Record<string, Condition<Ctx>> = {
  noop: { eval: () => ({ pass: true }) },
};

const config: FSMConfig<Ctx> = {
  initial: "A",
  states: {
    A: {
      id: "A",
      transitions: [{ to: "B", conditionId: "noop", priority: 1 }],
    },
    B: {
      id: "B",
      transitions: [{ to: "A", conditionId: "noop", priority: 1 }],
    },
  },
};

export async function runBenchFsm() {
  const fsm = buildFsm(config, registry, { startTime: 0 });

  const bench = new Bench({ time: 200, iterations: 0 });
  bench.add("fsm step", () => {
    const now = performance.now();
    fsm.step(now);
  });

  await bench.run();
  const rows = bench.tasks.map((task, idx) => {
    const hz = task.result?.hz ?? 0;
    const rme = task.result?.rme ?? 0;
    return {
      "fsm step": task.name,
      "ops/sec": hz.toLocaleString("en-US", { maximumFractionDigits: 0 }),
      "rme (%)": Number(rme.toFixed(2)),
    };
  });

  console.table(rows);
}

if (import.meta.main) {
  runBenchFsm();
}
