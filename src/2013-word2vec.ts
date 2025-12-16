type Vector = number[];

type Options = {
  dim?: number;
  learningRate?: number;
  window?: number;
  negativeSamples?: number;
  minCount?: number;
};

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

const randomScalar = (): number => Math.random() * 0.01 - 0.005;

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

export default class Word2Vec {
  private readonly dim: number;
  private readonly learningRate: number;
  private readonly window: number;
  private readonly negativeSamples: number;
  private readonly minCount: number;
  private vocab: Map<string, number> = new Map();
  private indexToWord: string[] = [];
  private input: Vector[] = [];
  private output: Vector[] = [];
  private cumulative: number[] = [];

  constructor(opts: Options = {}) {
    this.dim = Math.trunc(opts.dim ?? 50);
    this.learningRate = opts.learningRate ?? 0.05;
    this.window = Math.trunc(opts.window ?? 2);
    this.negativeSamples = Math.trunc(opts.negativeSamples ?? 5);
    this.minCount = Math.trunc(opts.minCount ?? 1);

    if (this.dim <= 0) throw new Error("dim must be positive");
    if (this.window <= 0) throw new Error("window must be positive");
    if (this.negativeSamples <= 0) throw new Error("negativeSamples must be positive");
    if (this.minCount <= 0) throw new Error("minCount must be positive");
    if (this.learningRate <= 0) throw new Error("learningRate must be positive");
  }

  buildVocabulary(sentences: string[][]): void {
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
      return count !== undefined && count >= this.minCount;
    });
    if (entries.length === 0) throw new Error("no tokens meet minCount");

    entries.sort((a, b) => b[1] - a[1]);
    this.vocab = new Map();
    this.indexToWord = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (!entry) {
        throw new Error("vocabulary entry undefined");
      }
      const [word] = entry;
      this.vocab.set(word, i);
      this.indexToWord.push(word);
    }

    this.input = Array.from({ length: entries.length }, () => this.randomVector());
    this.output = Array.from({ length: entries.length }, () => this.randomVector());

    const powered = entries.map(([, c]) => Math.pow(c, 0.75));
    const cumulative: number[] = [];
    let running = 0;
    for (const value of powered) {
      running += value;
      cumulative.push(running);
    }
    this.cumulative = cumulative;
  }

  train(sentences: string[][], epochs = 1): void {
    if (this.vocab.size === 0) {
      this.buildVocabulary(sentences);
    }

    for (let epoch = 0; epoch < epochs; epoch++) {
      for (const sentence of sentences) {
        if (!sentence) throw new Error("sentence undefined");
        const encoded = sentence
          .map((t) => this.vocab.get(t))
          .filter((idx): idx is number => idx !== undefined);
        for (let center = 0; center < encoded.length; center++) {
          const target = encoded[center];
          if (target === undefined) {
            throw new Error("target index undefined after encoding");
          }
          const left = Math.max(0, center - this.window);
          const right = Math.min(encoded.length - 1, center + this.window);
          for (let pos = left; pos <= right; pos++) {
            if (pos === center) continue;
            const context = encoded[pos];
            if (context === undefined) {
              throw new Error("context index undefined after encoding");
            }
            this.trainPair(target, context);
          }
        }
      }
    }
  }

  similarity(wordA: string, wordB: string): number {
    const idxA = this.vocab.get(wordA);
    const idxB = this.vocab.get(wordB);
    if (idxA === undefined || idxB === undefined) {
      throw new Error("word not in vocabulary");
    }
    const vecA = this.input[idxA];
    const vecB = this.input[idxB];
    if (!vecA || !vecB) {
      throw new Error("embedding vector missing");
    }
    return cosine(vecA, vecB);
  }

  getVector(word: string): Vector {
    const idx = this.vocab.get(word);
    if (idx === undefined) throw new Error("word not in vocabulary");
    const vec = this.input[idx];
    if (!vec) {
      throw new Error("embedding vector missing");
    }
    return [...vec];
  }

  private trainPair(targetIdx: number, contextIdx: number): void {
    const vIn = this.input[targetIdx];
    const vOut = this.output[contextIdx];
    if (!vIn || !vOut) throw new Error("embedding missing");

    this.update(vIn, vOut, 1);

    let negatives = 0;
    while (negatives < this.negativeSamples) {
      const negIdx = this.sampleNegative();
      if (negIdx === contextIdx || negIdx === targetIdx) continue;
      const vNeg = this.output[negIdx];
      if (!vNeg) throw new Error("negative vector missing");
      this.update(vIn, vNeg, 0);
      negatives++;
    }
  }

  private update(vIn: Vector, vOut: Vector, label: 0 | 1): void {
    const score = dot(vIn, vOut);
    const p = sigmoid(score);
    const grad = p - label; // derivative of log-sigmoid loss
    for (let d = 0; d < this.dim; d++) {
      const inVal = vIn[d];
      const outVal = vOut[d];
      if (inVal === undefined || outVal === undefined) {
        throw new Error("undefined during update");
      }
      vIn[d] = inVal - this.learningRate * grad * outVal;
      vOut[d] = outVal - this.learningRate * grad * inVal;
    }
  }

  private sampleNegative(): number {
    const total = this.cumulative[this.cumulative.length - 1];
    if (total === undefined || total <= 0) {
      throw new Error("invalid cumulative distribution");
    }
    const r = Math.random() * total;
    let lo = 0;
    let hi = this.cumulative.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const val = this.cumulative[mid];
      if (val === undefined) throw new Error("cumulative undefined");
      if (r <= val) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    return lo;
  }

  private randomVector(): Vector {
    return Array.from({ length: this.dim }, randomScalar);
  }
}
