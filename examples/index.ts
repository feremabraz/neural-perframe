import { runFsm } from "./fsm.ts";
import { runFsm1958 } from "./fsm-1958.ts";
import { runFsm1980 } from "./fsm-1980.ts";
import { runFsm1997 } from "./fsm-1997.ts";
import { runFsm2013 } from "./fsm-2013.ts";

await runFsm();
await runFsm1958();
await runFsm1980();
await runFsm1997();
await runFsm2013();
