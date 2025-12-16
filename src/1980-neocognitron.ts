type Matrix = number[][];
type Kernel = number[][];

type StageConfig = {
  sKernels: Kernel[];
  poolSize?: number;
  poolStride?: number;
  activation?: "relu" | "identity";
};

type MatrixShape = { h: number; w: number };

const assertRect = (m: Matrix, name: string): MatrixShape => {
  if (m.length === 0) throw new Error(`${name} must have rows`);
  const firstRow = m[0];
  if (!firstRow || firstRow.length === 0) throw new Error(`${name} must have columns`);
  const w = firstRow.length;
  for (let r = 0; r < m.length; r++) {
    const row = m[r];
    if (!row || row.length !== w) throw new Error(`${name} rows must be equal length`);
    for (let c = 0; c < w; c++) {
      const value = row[c];
      if (!Number.isFinite(value)) throw new Error(`${name} values must be finite numbers`);
    }
  }
  return { h: m.length, w };
};

const convolveValid = (input: Matrix, kernel: Kernel): Matrix => {
  const { h, w } = assertRect(input, "input");
  const { h: kh, w: kw } = assertRect(kernel, "kernel");
  if (kh > h || kw > w) {
    throw new Error("kernel larger than input");
  }
  const outH = h - kh + 1;
  const outW = w - kw + 1;
  const out: Matrix = Array.from({ length: outH }, () => Array(outW).fill(0));
  for (let r = 0; r < outH; r++) {
    for (let c = 0; c < outW; c++) {
      let sum = 0;
      for (let kr = 0; kr < kh; kr++) {
        for (let kc = 0; kc < kw; kc++) {
          const row = input[r + kr];
          const krow = kernel[kr];
          if (!row || !krow) {
            throw new Error("unexpected undefined during convolution");
          }
          const val = row[c + kc];
          const kval = krow[kc];
          if (val === undefined || kval === undefined) {
            throw new Error("unexpected undefined during convolution");
          }
          sum += val * kval;
        }
      }
      const outRow = out[r];
      if (!outRow) {
        throw new Error("unexpected undefined output row");
      }
      outRow[c] = sum;
    }
  }
  return out;
};

const relu = (m: Matrix): Matrix => m.map((row) => row.map((v) => (v > 0 ? v : 0)));

const pool = (m: Matrix, size: number, stride: number, mode: "max" | "avg" = "max"): Matrix => {
  if (size <= 0 || stride <= 0) throw new Error("pool size/stride must be positive");
  const { h, w } = assertRect(m, "pool input");
  const outH = Math.floor((h - size) / stride) + 1;
  const outW = Math.floor((w - size) / stride) + 1;
  if (outH <= 0 || outW <= 0) {
    throw new Error("pool window larger than input");
  }
  const out: Matrix = Array.from({ length: outH }, () => Array(outW).fill(0));
  for (let r = 0; r < outH; r++) {
    for (let c = 0; c < outW; c++) {
      let acc = mode === "max" ? -Infinity : 0;
      for (let pr = 0; pr < size; pr++) {
        for (let pc = 0; pc < size; pc++) {
          const row = m[r * stride + pr];
          if (!row) {
            throw new Error("unexpected undefined during pooling");
          }
          const v = row[c * stride + pc];
          if (v === undefined) {
            throw new Error("unexpected undefined during pooling");
          }
          if (mode === "max") {
            if (v > acc) acc = v;
          } else {
            acc += v;
          }
        }
      }
      const outRow = out[r];
      if (!outRow) {
        throw new Error("unexpected undefined output row during pooling");
      }
      outRow[c] = mode === "max" ? acc : acc / (size * size);
    }
  }
  return out;
};

const mean = (m: Matrix): number => {
  const { h, w } = assertRect(m, "mean input");
  let total = 0;
  let count = 0;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const row = m[r];
      if (!row) {
        throw new Error("unexpected undefined row during mean");
      }
      const val = row[c];
      if (val === undefined) {
        throw new Error("unexpected undefined during mean");
      }
      total += val;
      count++;
    }
  }
  return total / count;
};

const argmax = (values: number[]): number => {
  if (values.length === 0) {
    throw new Error("argmax requires non-empty values");
  }
  const first = values[0];
  if (first === undefined) {
    throw new Error("argmax first value undefined");
  }
  let best = 0;
  let bestVal = first;
  for (let i = 1; i < values.length; i++) {
    const v = values[i];
    if (v === undefined) {
      throw new Error("argmax encountered undefined value");
    }
    if (v > bestVal) {
      bestVal = v;
      best = i;
    }
  }
  return best;
};

export type Stage = {
  sFeatureMaps: Matrix[];
  cFeatureMaps: Matrix[];
};

export default class Neocognitron {
  private readonly stages: StageConfig[];

  constructor(stages: StageConfig[]) {
    if (stages.length === 0) throw new Error("stages must not be empty");
    stages.forEach((stage, idx) => {
      if (!stage.sKernels || stage.sKernels.length === 0) {
        throw new Error(`stage ${idx} must have kernels`);
      }
      stage.sKernels.forEach((k, kIdx) => assertRect(k, `stage ${idx} kernel ${kIdx}`));
      const firstKernel = stage.sKernels[0];
      if (!firstKernel) {
        throw new Error(`stage ${idx} missing first kernel`);
      }
      const h = firstKernel.length;
      const w = firstKernel[0]?.length ?? 0;
      if (w === 0) {
        throw new Error(`stage ${idx} kernels must have columns`);
      }
      for (let k = 1; k < stage.sKernels.length; k++) {
        const kh = stage.sKernels[k]?.length;
        const kw = stage.sKernels[k]?.[0]?.length;
        if (kh !== h || kw !== w) {
          throw new Error(`stage ${idx} kernels must share shape`);
        }
      }
    });
    this.stages = stages.map((s) => ({ ...s }));
  }

  forward(input: Matrix): Stage[] {
    assertRect(input, "input");
    let currentMaps: Matrix[] = [input];
    const outputs: Stage[] = [];

    for (const stage of this.stages) {
      // S-layer: convolve each current map with each kernel and sum over maps (single-input maps only here)
      const baseMap = currentMaps[0];
      if (!baseMap) {
        throw new Error("unexpected empty feature maps");
      }

      const sMaps: Matrix[] = stage.sKernels.map((kernel) => {
        // For simplicity, single input map; extendable to multiple maps by summing over channels
        return relu(convolveValid(baseMap, kernel));
      });

      // C-layer: pooling
      const poolSize = stage.poolSize ?? 2;
      const poolStride = stage.poolStride ?? poolSize;
      const cMaps: Matrix[] = sMaps.map((m) => pool(m, poolSize, poolStride, "max"));

      outputs.push({ sFeatureMaps: sMaps, cFeatureMaps: cMaps });
      currentMaps = cMaps;
    }

    return outputs;
  }

  predict(input: Matrix): number {
    const stages = this.forward(input);
    if (stages.length === 0) {
      throw new Error("no stages available");
    }
    const last = stages[stages.length - 1];
    if (!last) {
      throw new Error("no last stage found");
    }
    const scores = last.cFeatureMaps.map((m) => mean(m));
    return argmax(scores);
  }
}
