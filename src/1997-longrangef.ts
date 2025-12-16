type Vector = number[];

type Weights = {
  wi: number[][];
  wf: number[][];
  wo: number[][];
  wg: number[][];
  ui: number[][];
  uf: number[][];
  uo: number[][];
  ug: number[][];
  bi: Vector;
  bf: Vector;
  bo: Vector;
  bg: Vector;
};

export type LSTMParams = {
  inputSize: number;
  hiddenSize: number;
  weights: Weights;
};

export type LSTMState = {
  h: Vector;
  c: Vector;
};

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

const randomScalar = (): number => Math.random() * 0.1 - 0.05;

const randomMatrix = (rows: number, cols: number): number[][] => {
  const out: number[][] = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let r = 0; r < rows; r++) {
    const row = out[r];
    if (!row) {
      throw new Error("unexpected undefined row during init");
    }
    for (let c = 0; c < cols; c++) {
      row[c] = randomScalar();
    }
  }
  return out;
};

const randomVector = (size: number): Vector => Array.from({ length: size }, randomScalar);

const assertVector = (v: Vector, expected: number, name: string): void => {
  if (v.length !== expected) {
    throw new Error(`${name} expected length ${expected}, received ${v.length}`);
  }
  for (const value of v) {
    if (!Number.isFinite(value)) {
      throw new Error(`${name} values must be finite numbers`);
    }
  }
};

export const createLongRangeLSTM = (inputSize: number, hiddenSize: number): LSTMParams => {
  if (!Number.isFinite(inputSize) || inputSize <= 0) {
    throw new Error("inputSize must be a positive integer");
  }
  if (!Number.isFinite(hiddenSize) || hiddenSize <= 0) {
    throw new Error("hiddenSize must be a positive integer");
  }
  const inSize = Math.trunc(inputSize);
  const hidSize = Math.trunc(hiddenSize);
  return {
    inputSize: inSize,
    hiddenSize: hidSize,
    weights: {
      wi: randomMatrix(hidSize, inSize),
      wf: randomMatrix(hidSize, inSize),
      wo: randomMatrix(hidSize, inSize),
      wg: randomMatrix(hidSize, inSize),
      ui: randomMatrix(hidSize, hidSize),
      uf: randomMatrix(hidSize, hidSize),
      uo: randomMatrix(hidSize, hidSize),
      ug: randomMatrix(hidSize, hidSize),
      bi: randomVector(hidSize),
      bf: randomVector(hidSize),
      bo: randomVector(hidSize),
      bg: randomVector(hidSize),
    },
  };
};

export const zeroState = (hiddenSize: number): LSTMState => ({
  h: Array(hiddenSize).fill(0),
  c: Array(hiddenSize).fill(0),
});

type Scratch = {
  gateI: Vector;
  gateF: Vector;
  gateO: Vector;
  gateG: Vector;
};

const ensureScratch = (hiddenSize: number, scratch?: Partial<Scratch>): Scratch => {
  return {
    gateI: scratch?.gateI && scratch.gateI.length === hiddenSize ? scratch.gateI : Array(hiddenSize).fill(0),
    gateF: scratch?.gateF && scratch.gateF.length === hiddenSize ? scratch.gateF : Array(hiddenSize).fill(0),
    gateO: scratch?.gateO && scratch.gateO.length === hiddenSize ? scratch.gateO : Array(hiddenSize).fill(0),
    gateG: scratch?.gateG && scratch.gateG.length === hiddenSize ? scratch.gateG : Array(hiddenSize).fill(0),
  };
};

export const step = (
  params: LSTMParams,
  state: LSTMState,
  input: Vector,
  outState?: LSTMState,
  scratch?: Partial<Scratch>
): LSTMState => {
  assertVector(input, params.inputSize, "input");
  assertVector(state.h, params.hiddenSize, "state.h");
  assertVector(state.c, params.hiddenSize, "state.c");

  const next: LSTMState = outState ?? { h: Array(params.hiddenSize).fill(0), c: Array(params.hiddenSize).fill(0) };
  assertVector(next.h, params.hiddenSize, "outState.h");
  assertVector(next.c, params.hiddenSize, "outState.c");

  const { wi, wf, wo, wg, ui, uf, uo, ug, bi, bf, bo, bg } = params.weights;
  const { gateI, gateF, gateO, gateG } = ensureScratch(params.hiddenSize, scratch);

  const hPrev = state.h;
  const cPrev = state.c;
  const hNext = next.h;
  const cNext = next.c;
  const size = params.hiddenSize;

  for (let j = 0; j < size; j++) {
    const wiRow = wi[j];
    const wfRow = wf[j];
    const woRow = wo[j];
    const wgRow = wg[j];
    const uiRow = ui[j];
    const ufRow = uf[j];
    const uoRow = uo[j];
    const ugRow = ug[j];
    if (!wiRow || !wfRow || !woRow || !wgRow || !uiRow || !ufRow || !uoRow || !ugRow) {
      throw new Error("unexpected undefined weight row");
    }

    const biVal = bi[j];
    const bfVal = bf[j];
    const boVal = bo[j];
    const bgVal = bg[j];
    if (biVal === undefined || bfVal === undefined || boVal === undefined || bgVal === undefined) {
      throw new Error("unexpected undefined bias value");
    }

    let si = biVal;
    let sf = bfVal;
    let so = boVal;
    let sg = bgVal;

    for (let k = 0; k < params.inputSize; k++) {
      const x = input[k];
      if (x === undefined) {
        throw new Error("input contained undefined after validation");
      }
      const wik = wiRow[k];
      const wfk = wfRow[k];
      const wok = woRow[k];
      const wgk = wgRow[k];
      if (wik === undefined || wfk === undefined || wok === undefined || wgk === undefined) {
        throw new Error("unexpected undefined input weight");
      }
      si += wik * x;
      sf += wfk * x;
      so += wok * x;
      sg += wgk * x;
    }

    for (let k = 0; k < size; k++) {
      const hVal = hPrev[k];
      if (hVal === undefined) {
        throw new Error("hidden state contained undefined");
      }
      const uik = uiRow[k];
      const ufk = ufRow[k];
      const uok = uoRow[k];
      const ugk = ugRow[k];
      if (uik === undefined || ufk === undefined || uok === undefined || ugk === undefined) {
        throw new Error("unexpected undefined recurrent weight");
      }
      si += uik * hVal;
      sf += ufk * hVal;
      so += uok * hVal;
      sg += ugk * hVal;
    }

    const iGate = sigmoid(si);
    const fGate = sigmoid(sf);
    const oGate = sigmoid(so);
    const gGate = Math.tanh(sg);

    gateI[j] = iGate;
    gateF[j] = fGate;
    gateO[j] = oGate;
    gateG[j] = gGate;

    const prevC = cPrev[j];
    if (prevC === undefined) {
      throw new Error("cell state contained undefined");
    }
    const newC = fGate * prevC + iGate * gGate;
    const newH = oGate * Math.tanh(newC);
    cNext[j] = newC;
    hNext[j] = newH;
  }

  return next;
};

export const forward = (
  params: LSTMParams,
  sequence: Vector[],
  initialState?: Partial<LSTMState>
): { outputs: Vector[]; final: LSTMState } => {
  let currentState: LSTMState = {
    h: initialState?.h ? [...initialState.h] : Array(params.hiddenSize).fill(0),
    c: initialState?.c ? [...initialState.c] : Array(params.hiddenSize).fill(0),
  };
  assertVector(currentState.h, params.hiddenSize, "initial h");
  assertVector(currentState.c, params.hiddenSize, "initial c");

  let nextState: LSTMState = { h: Array(params.hiddenSize).fill(0), c: Array(params.hiddenSize).fill(0) };
  const outputs: Vector[] = [];
  const scratch = ensureScratch(params.hiddenSize);

  for (let t = 0; t < sequence.length; t++) {
    const x = sequence[t];
    if (x === undefined) {
      throw new Error("sequence contains an undefined timestep");
    }
    const updated = step(params, currentState, x, nextState, scratch);
    outputs.push([...updated.h]);

    // swap references without mutating the state objects' inner arrays
    const tmp = currentState;
    currentState = updated;
    nextState = tmp;
  }

  return { outputs, final: { h: [...currentState.h], c: [...currentState.c] } };
};
