export type TrainingRecord = {
  epoch: number;
  totalError: number;
};

/**
 * Classic single-layer perceptron for binary classification using a step activation.
 * Labels are expected to be -1 or 1. Converges only on linearly separable data.
 */
export default class Perceptron {
  private readonly inputSize: number;
  private readonly learningRate: number;
  private readonly epochs: number;
  private weights: number[];
  private bias: number;

  constructor(inputSize: number, learningRate = 0.1, epochs = 50) {
    if (!Number.isFinite(inputSize) || inputSize <= 0) {
      throw new Error("inputSize must be a positive integer");
    }

    this.inputSize = Math.trunc(inputSize);
    this.learningRate = learningRate;
    this.epochs = epochs;
    this.weights = this.randomVector(this.inputSize);
    this.bias = this.randomScalar();
  }

  private randomScalar(): number {
    return Math.random() * 0.1 - 0.05; // Small symmetric init helps quick convergence
  }

  private randomVector(size: number): number[] {
    return Array.from({ length: size }, () => this.randomScalar());
  }

  private step(z: number): number {
    return z >= 0 ? 1 : -1;
  }

  private getWeight(index: number): number {
    const value = this.weights[index];
    if (value === undefined) {
      throw new Error("Weights are not initialized for the requested index");
    }
    return value;
  }

  predict(inputs: number[]): number {
    this.assertInput(inputs);
    const activation = inputs.reduce((sum, x, i) => sum + x * this.getWeight(i), this.bias);
    return this.step(activation);
  }

  train(trainingInputs: number[][], labels: number[]): TrainingRecord[] {
    if (trainingInputs.length !== labels.length) {
      throw new Error("trainingInputs and labels must have the same length");
    }

    const history: TrainingRecord[] = [];

    for (let epoch = 0; epoch < this.epochs; epoch++) {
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

        this.assertInput(inputs);

        const prediction = this.predict(inputs);
        const error = label - prediction;
        totalError += Math.abs(error);

        for (let j = 0; j < this.inputSize; j++) {
          const inputValue = inputs[j];
          if (inputValue === undefined) {
            throw new Error("Unexpected undefined input value after validation");
          }
          const currentWeight = this.getWeight(j);
          this.weights[j] = currentWeight + this.learningRate * error * inputValue;
        }
        this.bias += this.learningRate * error;
      }

      history.push({ epoch, totalError });

      if (totalError === 0) {
        break; // Converged on separable data
      }
    }

    return history;
  }

  getParameters(): { weights: number[]; bias: number } {
    return {
      weights: [...this.weights],
      bias: this.bias,
    };
  }

  private assertInput(inputs: number[]): void {
    if (inputs.length !== this.inputSize) {
      throw new Error(`Expected ${this.inputSize} inputs, received ${inputs.length}`);
    }
    for (const value of inputs) {
      if (!Number.isFinite(value)) {
        throw new Error("All input values must be finite numbers");
      }
    }
  }
}
