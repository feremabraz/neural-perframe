export type PerceptronParams = {
  weights: number[];
  bias: number;
  learningRate: number;
  epochs: number;
};

export type TrainingRecord = {
  epoch: number;
  totalError: number;
};

const randomScalar = (): number => Math.random() * 0.1 - 0.05;

export const createPerceptron = (
  inputSize: number,
  learningRate = 0.1,
  epochs = 50
): PerceptronParams => {
  if (!Number.isFinite(inputSize) || inputSize <= 0) {
    throw new Error("inputSize must be a positive integer");
  }

  return {
    weights: Array.from({ length: Math.trunc(inputSize) }, () => randomScalar()),
    bias: randomScalar(),
    learningRate,
    epochs,
  };
};

const assertInput = (inputs: number[], expected: number): void => {
  if (inputs.length !== expected) {
    throw new Error(`Expected ${expected} inputs, received ${inputs.length}`);
  }
  for (const value of inputs) {
    if (!Number.isFinite(value)) {
      throw new Error("All input values must be finite numbers");
    }
  }
};

const step = (z: number): number => (z >= 0 ? 1 : -1);

export const predict = (params: PerceptronParams, inputs: number[]): number => {
  assertInput(inputs, params.weights.length);
  let activation = params.bias;
  for (let i = 0; i < inputs.length; i++) {
    const x = inputs[i];
    const w = params.weights[i];
    if (x === undefined || w === undefined) {
      throw new Error("Unexpected undefined value after validation");
    }
    activation += x * w;
  }
  return step(activation);
};

export const train = (
  params: PerceptronParams,
  trainingInputs: number[][],
  labels: number[]
): { perceptron: PerceptronParams; history: TrainingRecord[] } => {
  if (trainingInputs.length !== labels.length) {
    throw new Error("trainingInputs and labels must have the same length");
  }

  const weights = [...params.weights];
  let bias = params.bias;
  const history: TrainingRecord[] = [];
  const inputSize = weights.length;

  for (let epoch = 0; epoch < params.epochs; epoch++) {
    let totalError = 0;

    for (let i = 0; i < trainingInputs.length; i++) {
      const inputs = trainingInputs[i];
      const label = labels[i];

      if (!inputs) {
        throw new Error("trainingInputs contains an undefined row");
      }
      if (label === undefined) {
        throw new Error("labels contains an undefined value");
      }

      assertInput(inputs, inputSize);

      let activation = bias;
      for (let j = 0; j < inputSize; j++) {
        const x = inputs[j];
        const w = weights[j];
        if (x === undefined || w === undefined) {
          throw new Error("Unexpected undefined value after validation");
        }
        activation += x * w;
      }
      const prediction = step(activation);
      const error = label - prediction;
      totalError += Math.abs(error);

      for (let j = 0; j < inputSize; j++) {
        const x = inputs[j];
        if (x === undefined) {
          throw new Error("Unexpected undefined input value after validation");
        }
        const w = weights[j];
        if (w === undefined) {
          throw new Error("Unexpected undefined weight value after validation");
        }
        weights[j] = w + params.learningRate * error * x;
      }
      bias += params.learningRate * error;
    }

    history.push({ epoch, totalError });
    if (totalError === 0) {
      break;
    }
  }

  return {
    perceptron: {
      weights,
      bias,
      learningRate: params.learningRate,
      epochs: params.epochs,
    },
    history,
  };
};
