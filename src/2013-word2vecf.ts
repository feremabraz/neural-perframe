type Vector = number[];

type Options = {
  dim?: number;
  learningRate?: number;
  window?: number;
  negativeSamples?: number;
  minCount?: number;
};

export type Word2VecParams = {
  dim: number;
  learningRate: number;
  window: number;
  negativeSamples: number;
  minCount: number;
  vocab: Map<string, number>;
  indexToWord: string[];
  input: Vector[];
  output: Vector[];
  cumulative: number[];
};

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

const randomScalar = (): number => Math.random() * 0.01 - 0.005;

const randomVector = (dim: number): Vector => Array.from({ length: dim }, randomScalar);

const dot = (a: Vector, b: Vector): number => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i];
    const bv = b[i];
    if (av === undefined || bv === undefined) {
      throw new Error("dot received undefined entry");
    }
    sum += av * bv;
  }
  return sum;
};

const cosine = (a: Vector, b: Vector): number => {
  let dotVal = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i];
    const bv = b[i];
    if (av === undefined || bv === undefined) {
      throw new Error("cosine received undefined entry");
    }
    dotVal += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dotVal / denom;
};

export const createWord2Vec = (opts: Options = {}): Word2VecParams => {
  const dim = Math.trunc(opts.dim ?? 50);
  const learningRate = opts.learningRate ?? 0.05;
  const window = Math.trunc(opts.window ?? 2);
  const negativeSamples = Math.trunc(opts.negativeSamples ?? 5);
  const minCount = Math.trunc(opts.minCount ?? 1);

  if (dim <= 0) throw new Error("dim must be positive");
  if (window <= 0) throw new Error("window must be positive");
  if (negativeSamples <= 0) throw new Error("negativeSamples must be positive");
  if (minCount <= 0) throw new Error("minCount must be positive");
  if (learningRate <= 0) throw new Error("learningRate must be positive");

  return {
    dim,
    learningRate,
    window,
    negativeSamples,
    minCount,
    vocab: new Map(),
    indexToWord: [],
    input: [],
    output: [],
    cumulative: [],
  };
};

export const buildVocabulary = (params: Word2VecParams, sentences: string[][]): void => {
  const freq = new Map<string, number>();
  for (const sentence of sentences) {
    if (!sentence) throw new Error("sentence undefined");
    for (const token of sentence) {
      if (token === undefined) throw new Error("token undefined");
      freq.set(token, (freq.get(token) ?? 0) + 1);
    }
  }

  const entries = Array.from(freq.entries()).filter((pair): pair is [string, number] => {
    const count = pair?.[1];
    return count !== undefined && count >= params.minCount;
  });
  if (entries.length === 0) throw new Error("no tokens meet minCount");

  entries.sort((a, b) => b[1] - a[1]);
  params.vocab = new Map();
  params.indexToWord = [];
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    if (!entry) {
      throw new Error("vocabulary entry undefined");
    }
    const [word] = entry;
    params.vocab.set(word, i);
    params.indexToWord.push(word);
  }

  params.input = Array.from({ length: entries.length }, () => randomVector(params.dim));
  params.output = Array.from({ length: entries.length }, () => randomVector(params.dim));

  const powered = entries.map(([, c]) => Math.pow(c, 0.75));
  const cumulative: number[] = [];
  let running = 0;
  for (const value of powered) {
    running += value;
    cumulative.push(running);
  }
  params.cumulative = cumulative;
};

export const train = (params: Word2VecParams, sentences: string[][], epochs = 1): void => {
  if (params.vocab.size === 0) {
    buildVocabulary(params, sentences);
  }

  for (let epoch = 0; epoch < epochs; epoch++) {
    for (const sentence of sentences) {
      if (!sentence) throw new Error("sentence undefined");
      const encoded = sentence
        .map((t) => params.vocab.get(t))
        .filter((idx): idx is number => idx !== undefined);
      for (let center = 0; center < encoded.length; center++) {
        const target = encoded[center];
        if (target === undefined) {
          throw new Error("target index undefined after encoding");
        }
        const left = Math.max(0, center - params.window);
        const right = Math.min(encoded.length - 1, center + params.window);
        for (let pos = left; pos <= right; pos++) {
          if (pos === center) continue;
          const context = encoded[pos];
          if (context === undefined) {
            throw new Error("context index undefined after encoding");
          }
          trainPair(params, target, context);
        }
      }
    }
  }
};

export const similarity = (params: Word2VecParams, wordA: string, wordB: string): number => {
  const idxA = params.vocab.get(wordA);
  const idxB = params.vocab.get(wordB);
  if (idxA === undefined || idxB === undefined) {
    throw new Error("word not in vocabulary");
  }
  const vecA = params.input[idxA];
  const vecB = params.input[idxB];
  if (!vecA || !vecB) {
    throw new Error("embedding vector missing");
  }
  return cosine(vecA, vecB);
};

export const getVector = (params: Word2VecParams, word: string): Vector => {
  const idx = params.vocab.get(word);
  if (idx === undefined) throw new Error("word not in vocabulary");
  const vec = params.input[idx];
  if (!vec) {
    throw new Error("embedding vector missing");
  }
  return [...vec];
};

const trainPair = (params: Word2VecParams, targetIdx: number, contextIdx: number): void => {
  const vIn = params.input[targetIdx];
  const vOut = params.output[contextIdx];
  if (!vIn || !vOut) throw new Error("embedding missing");

  update(params, vIn, vOut, 1);

  let negatives = 0;
  while (negatives < params.negativeSamples) {
    const negIdx = sampleNegative(params);
    if (negIdx === contextIdx || negIdx === targetIdx) continue;
    const vNeg = params.output[negIdx];
    if (!vNeg) throw new Error("negative vector missing");
    update(params, vIn, vNeg, 0);
    negatives++;
  }
};

const update = (params: Word2VecParams, vIn: Vector, vOut: Vector, label: 0 | 1): void => {
  const score = dot(vIn, vOut);
  const p = sigmoid(score);
  const grad = p - label;
  for (let d = 0; d < params.dim; d++) {
    const inVal = vIn[d];
    const outVal = vOut[d];
    if (inVal === undefined || outVal === undefined) {
      throw new Error("undefined during update");
    }
    vIn[d] = inVal - params.learningRate * grad * outVal;
    vOut[d] = outVal - params.learningRate * grad * inVal;
  }
};

const sampleNegative = (params: Word2VecParams): number => {
  const total = params.cumulative[params.cumulative.length - 1];
  if (total === undefined || total <= 0) {
    throw new Error("invalid cumulative distribution");
  }
  const r = Math.random() * total;
  let lo = 0;
  let hi = params.cumulative.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const val = params.cumulative[mid];
    if (val === undefined) throw new Error("cumulative undefined");
    if (r <= val) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
};
