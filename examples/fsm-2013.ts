import { buildVocabulary, createWord2Vec, getVector, similarity, train, type Word2VecParams } from "../src/2013-word2vecf";
import { buildFsm } from "../src/fsm";
import type { Condition, ConditionResult, FSMConfig } from "../src/fsm";

type Ctx = {
  utterance: string;
  friendlyScore: number;
  hostileScore: number;
  questScore: number;
};

const corpus = [
  ["hello", "traveler", "trade"],
  ["greetings", "merchant", "goods"],
  ["attack", "threat", "fight"],
  ["revenge", "danger", "ambush"],
  ["quest", "help", "village"],
  ["aid", "protect", "family"],
];

const w2v: Word2VecParams = createWord2Vec({ dim: 16, window: 2, negativeSamples: 3, learningRate: 0.05 });
buildVocabulary(w2v, corpus);
train(w2v, corpus, 12);

const avgVector = (tokens: string[]): number[] => {
  const vectors: number[][] = [];
  for (const token of tokens) {
    const lower = token.toLowerCase();
    if (w2v.vocab.has(lower)) {
      vectors.push(getVector(w2v, lower));
    }
  }
  if (vectors.length === 0) return Array(w2v.dim).fill(0);
  const out = Array(w2v.dim).fill(0);
  for (const vec of vectors) {
    vec.forEach((v, idx) => {
      out[idx] += v / vectors.length;
    });
  }
  return out;
};

const sentimentScores = (utterance: string) => {
  const tokens = utterance.split(/\s+/).filter(Boolean);
  const vec = avgVector(tokens);

  const friendly = similarityToAnchor(vec, ["hello", "trade", "greetings", "merchant"]);
  const hostile = similarityToAnchor(vec, ["attack", "threat", "fight", "danger"]);
  const quest = similarityToAnchor(vec, ["quest", "help", "protect", "aid"]);

  return { friendly, hostile, quest };
};

const similarityToAnchor = (vec: number[], anchors: string[]): number => {
  let total = 0;
  let count = 0;
  for (const word of anchors) {
    if (!w2v.vocab.has(word)) continue;
    total += similarity(w2v, word, wordFromVec(vec));
    count++;
  }
  return count === 0 ? 0 : total / count;
};

const wordFromVec = (vec: number[]): string => {
  // Find closest known word to the utterance vector; brute-force cosine search.
  let best = "";
  let bestScore = -Infinity;
  w2v.indexToWord.forEach((word, idx) => {
    const candidate = w2v.input[idx];
    if (!candidate) return;
    const dot = vec.reduce((acc, v, i) => {
      const c = candidate[i];
      return acc + v * (c ?? 0);
    }, 0);
    const na = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
    const nb = Math.sqrt(candidate.reduce((acc, v) => acc + v * v, 0));
    const cos = na === 0 || nb === 0 ? 0 : dot / (na * nb);
    if (cos > bestScore) {
      bestScore = cos;
      best = word;
    }
  });
  return best;
};

const registry: Record<string, Condition<Ctx>> = {
  friendlyIntent: {
    eval: (ctx): ConditionResult => ({ pass: ctx.friendlyScore > ctx.hostileScore && ctx.friendlyScore > 0, score: ctx.friendlyScore }),
  },
  hostileIntent: {
    eval: (ctx): ConditionResult => ({ pass: ctx.hostileScore >= ctx.friendlyScore && ctx.hostileScore > 0, score: ctx.hostileScore }),
  },
  questIntent: {
    eval: (ctx): ConditionResult => ({ pass: ctx.questScore >= ctx.friendlyScore && ctx.questScore > ctx.hostileScore, score: ctx.questScore }),
  },
  reset: { eval: (): ConditionResult => ({ pass: true, reason: "timeout" }) },
};

const config: FSMConfig<Ctx> = {
  initial: "listen",
  states: {
    listen: {
      id: "listen",
      transitions: [
        { to: "barter", conditionId: "friendlyIntent", minDwellMs: 0, priority: 2 },
        { to: "combat", conditionId: "hostileIntent", minDwellMs: 0, priority: 2 },
        { to: "questgiver", conditionId: "questIntent", minDwellMs: 0, priority: 1 },
        { to: "listen", conditionId: "reset", minDwellMs: 5000, maxDwellMs: 5000, priority: -1 },
      ],
    },
    barter: {
      id: "barter",
      transitions: [
        { to: "listen", conditionId: "reset", minDwellMs: 3000, maxDwellMs: 3000, priority: -1 },
      ],
    },
    combat: {
      id: "combat",
      transitions: [
        { to: "listen", conditionId: "reset", minDwellMs: 4000, maxDwellMs: 4000, priority: -1 },
      ],
    },
    questgiver: {
      id: "questgiver",
      transitions: [
        { to: "listen", conditionId: "reset", minDwellMs: 4000, maxDwellMs: 4000, priority: -1 },
      ],
    },
  },
};

export async function runFsm2013() {
  const logs: any[] = [];
  const fsm = buildFsm(config, registry, {
    initialCtx: { utterance: "", friendlyScore: 0, hostileScore: 0, questScore: 0 },
    startTime: 0,
    log: (event) => logs.push(event),
  });

  const turns = [
    { t: 0, text: "hello, got wares?" },
    { t: 800, text: "i need help with a quest" },
    { t: 1800, text: "hand over the goods or else" },
    { t: 2600, text: "thanks, goodbye" },
  ];

  const stateTimeline: { time: number; state: string; friendly: number; hostile: number; quest: number }[] = [];

  for (const turn of turns) {
    const scores = sentimentScores(turn.text);
    fsm.setCtx((prev) => ({
      ...prev,
      utterance: turn.text,
      friendlyScore: Number(scores.friendly.toFixed(3)),
      hostileScore: Number(scores.hostile.toFixed(3)),
      questScore: Number(scores.quest.toFixed(3)),
    }));
    fsm.step(turn.t);
    stateTimeline.push({
      time: turn.t,
      state: fsm.state(),
      friendly: Number(scores.friendly.toFixed(3)),
      hostile: Number(scores.hostile.toFixed(3)),
      quest: Number(scores.quest.toFixed(3)),
    });
  }

  console.log("=== FSM example: word2vec dialogue (2013) ===");
  console.log("state timeline:");
  console.table(stateTimeline);

  console.log("transitions:");
  console.table(logs.map((e) => ({ time: e.time, from: e.from, to: e.to, condition: e.conditionId, timeout: e.timeout })));
}

if (import.meta.main) {
  await runFsm2013();
}
