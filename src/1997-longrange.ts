type Vector = number[];

type LSTMState = {
  h: Vector;
  c: Vector;
};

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

export default class LongRangeLSTM {
  private readonly inputSize: number;
  private readonly hiddenSize: number;
  private readonly weights: Weights;
  private h: Vector;
  private c: Vector;
  private readonly gateI: Vector;
  private readonly gateF: Vector;
  private readonly gateO: Vector;
  private readonly gateG: Vector;

  constructor(inputSize: number, hiddenSize: number) {
    if (!Number.isFinite(inputSize) || inputSize <= 0) {
      throw new Error("inputSize must be a positive integer");
    }
    if (!Number.isFinite(hiddenSize) || hiddenSize <= 0) {
      throw new Error("hiddenSize must be a positive integer");
    }
    this.inputSize = Math.trunc(inputSize);
    this.hiddenSize = Math.trunc(hiddenSize);

    this.weights = {
      wi: randomMatrix(this.hiddenSize, this.inputSize),
      wf: randomMatrix(this.hiddenSize, this.inputSize),
      wo: randomMatrix(this.hiddenSize, this.inputSize),
      wg: randomMatrix(this.hiddenSize, this.inputSize),
      ui: randomMatrix(this.hiddenSize, this.hiddenSize),
      uf: randomMatrix(this.hiddenSize, this.hiddenSize),
      uo: randomMatrix(this.hiddenSize, this.hiddenSize),
      ug: randomMatrix(this.hiddenSize, this.hiddenSize),
      bi: randomVector(this.hiddenSize),
      bf: randomVector(this.hiddenSize),
      bo: randomVector(this.hiddenSize),
      bg: randomVector(this.hiddenSize),
    };

    this.h = Array(this.hiddenSize).fill(0);
    this.c = Array(this.hiddenSize).fill(0);
    this.gateI = Array(this.hiddenSize).fill(0);
    this.gateF = Array(this.hiddenSize).fill(0);
    this.gateO = Array(this.hiddenSize).fill(0);
    this.gateG = Array(this.hiddenSize).fill(0);
  }

  reset(h0?: Vector, c0?: Vector): void {
    if (h0) {
      this.assertVector(h0, this.hiddenSize, "h0");
      this.h = [...h0];
    } else {
      this.h.fill(0);
    }
    if (c0) {
      this.assertVector(c0, this.hiddenSize, "c0");
      this.c = [...c0];
    } else {
      this.c.fill(0);
    }
  }

  step(input: Vector): LSTMState {
    this.assertVector(input, this.inputSize, "input");

    const { wi, wf, wo, wg, ui, uf, uo, ug, bi, bf, bo, bg } = this.weights;
    const hPrev = this.h;
    const cPrev = this.c;
    const size = this.hiddenSize;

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

      for (let k = 0; k < this.inputSize; k++) {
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

      this.gateI[j] = iGate;
      this.gateF[j] = fGate;
      this.gateO[j] = oGate;
      this.gateG[j] = gGate;

      const prevC = cPrev[j];
      if (prevC === undefined) {
        throw new Error("cell state contained undefined");
      }
      const newC = fGate * prevC + iGate * gGate;
      const newH = oGate * Math.tanh(newC);
      this.c[j] = newC;
      this.h[j] = newH;
    }

    return { h: this.h, c: this.c };
  }

  forward(sequence: Vector[], initialState?: Partial<LSTMState>): { outputs: Vector[]; final: LSTMState } {
    if (initialState?.h) {
      this.assertVector(initialState.h, this.hiddenSize, "initial h");
      this.h = [...initialState.h];
    }
    if (initialState?.c) {
      this.assertVector(initialState.c, this.hiddenSize, "initial c");
      this.c = [...initialState.c];
    }

    const outputs: Vector[] = [];
    for (let t = 0; t < sequence.length; t++) {
      const x = sequence[t];
      if (x === undefined) {
        throw new Error("sequence contains an undefined timestep");
      }
      const state = this.step(x);
      outputs.push([...state.h]); // copy to avoid aliasing across timesteps
    }

    return { outputs, final: { h: [...this.h], c: [...this.c] } };
  }

  getState(): LSTMState {
    return { h: [...this.h], c: [...this.c] };
  }

  private assertVector(v: Vector, expected: number, name: string): void {
    if (v.length !== expected) {
      throw new Error(`${name} expected length ${expected}, received ${v.length}`);
    }
    for (const value of v) {
      if (!Number.isFinite(value)) {
        throw new Error(`${name} values must be finite numbers`);
      }
    }
  }
}
