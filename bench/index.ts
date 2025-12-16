import { runBench1958 } from "./1958-perceptron.bench";
import { runBench1980 } from "./1980-neocognitron.bench";
import { runBench1997 } from "./1997-longrange.bench";
import { runBench2013 } from "./2013-word2vec.bench";
import { runBenchFsm } from "./fsm.bench";

await runBench1958();
await runBench1980();
await runBench1997();
await runBench2013();
await runBenchFsm();
