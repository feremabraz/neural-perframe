# Neural Models for WebGL / WebGPU

Classical machine learning neural models that can be run per-frame on runtime.

Consider this list:

- **Perceptron** — Frank Rosenblatt (1958).
- **Neocognitron** — Fukushima’s Neocognitron (1980).
- **Backpropagation** — Rumelhart, Hinton, Williams (1986).
- **Convolutional** — LeCun et al. (late ’80s/early ’90s).
- **RNN** — Jordan/Elman (late ’80s).
- **LSTM** — Hochreiter & Schmidhuber (1997).
- **CTC** — Graves et al. (2006).
- **word2vec** — Mikolov et al. (2013).
- **Seq2Seq** — Sutskever, Vinyals, Le (2014).
- **Attention4S2S** — Bahdanau et al. (2014).
- **Dropout** — Srivastava et al. (2014).
- **VGGNet** — Simonyan & Zisserman (2014).
- **GANs** — Goodfellow et al. (2014).
- **Batch** — Ioffe & Szegedy (2015).
- **ResNet** — He et al. (2015).
- **Attention** — Vaswani et al. (2017).
- **BERT** — Devlin et al. (2018).

If we remove training-time techniques and heavyweight not per-frame capable models we get:

- **Perceptron** — Frank Rosenblatt (1958).
- **Neocognitron** — Fukushima’s Neocognitron (1980).
- **LSTM** — Hochreiter & Schmidhuber (1997).
- **word2vec** — Mikolov et al. (2013).

This is so because everything else on the list was primarily a training subject (dropout, batch norm), a deep architecture that’s heavy at runtime (VGG/ResNet/Transformers), or a training/inference pattern best suited for offline use (CTC, Seq2Seq/Attention, GANs, BERT).

If we pair the models with a FSM as the deterministic arbiter:
- Perceptron/LSTM/Neocognitron: can be used as gates/scores.
- word2vec: as a feature of similarity into a small gate (perceptron/threshold), not directly as a boolean.

## Concept

In a traditional FSM, both the states and the transition conditions are hand-authored: we hardcode the thresholds, timers, and predicates (e.g., “if threat > 0.7 and HP < 30, go to retreat”).

In our FSM+ML setups, the guardrails are still authored (states, priorities, min/max dwell, timeouts), but transition inputs come from learned models rather than using hardcoded thresholds on raw inputs.

The ML models (perceptron, LSTM, word2vec, Neocognitron) learn to produce signals from data. The FSM  then consumes those signals as conditions, while still enforcing explicit transitions, dwell times, priorities, cooldown/escape, and logging.

## Usefulness

Makes behaviors way more intelligent by improving perception and adaptation. Perception is better because the FSM makes choices based on evidence. Adaptation is better because it adapts over time, something we could see as exclusive of ML.

## Examples

1) Traditional FSM:

Hand-authored rules decide if the NPC explores, fights, retreats, or gives up. It’s the familiar rule set: "if enemy close, fight; if hurt, back off; if too long, fall back". It shows the baseline.

2) Perceptron for "Threat" gate:

Same patrol/engage FSM, but the "is it dangerous?" check comes from a learned model, not from a single threshold. 

![Perceptron](docs/example-1958.png)

3) Neocognitron as an ability picker:

A vision block looks at a heatmap of enemies (line, spread, surround) and picks an ability (beam/sweep/nova).

![Neocognitron](docs/example-1980.png)

4) LSTM for an enemy AI in a fighting game (i.e. Mortal Combat):

Feels like a fighting game input reader. The model watches button rhythm and outputs a score. The FSM uses that score to enter combo, stay, or force recovery according to the player ability.

![LSTM](docs/example-1997.png)

5) Word2vec as a dialogue router:

A small language model scores what the player says. The FSM routes the NPC to barter, fight, or give-quest based on intent instead of keywords.

![Word2vec](docs/example-2013.png)
## How it compares to BT/GOAP/Utility/HTN techniques

Fundamentally:

- FSM+ML gates are **stricter** and, at the same time, can be as **nuanced** as wanted.
- FSM+ML gates are simpler to contrain, debug and specially, **deterministic**.

Additionally:

- Performance wise it is cheaper per frame.
- Guardrails prevent the AI to become stuck.
- A model can replace another without refactoring.
- Way more easier to test.

Thus, if the goal is low-latency, determinism, and easily debuggable NPC logic FSM+ML wins.

## Usage

```
bun install
bun test
bun bench
bun examples
```

## Benchmarks

![Benchmarks](docs/benchmarks.png)

## Tests

![Tests](docs/tests.png)
