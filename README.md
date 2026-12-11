# Can a language model repair its own corrupted weights?

A reproducible experiment: take a healthy quantized LLM, deliberately damage its
weights until it produces pure gibberish, then ask the model itself to write a
Python script that fixes the file — **without telling it how.**

In the headline run, a QWEN 27B model went from random character soup back to correct,
coherent output **on its first attempt, with no repair method supplied.**

> **This is NOT a replication of [Fan et al. (arXiv:2611.21885, "Illinois")](https://arxiv.org/abs/2611.21885).**
> The only overlap is the idea of a model repairing its own damaged weights. The
> corruption style, the prompting, the validation and the harness here are all
> independent, and this experiment does **not** claim to match or beat that paper.
> See [Honest limits](#honest-limits).

---

## The problem

Modern LLMs are shipped as a single large weights file (here, a `.gguf`). If a few
numbers inside that file get corrupted — a bad download, a disk fault, a botched
edit — the model can collapse into gibberish while the file still *loads* fine.

Two questions this experiment asks:

1. **Capability** — given only the broken file and a generic description of the
   symptom, can the model write code that diagnoses and repairs the damage?
2. **Framing** — does *how you ask* change whether the model is willing to try?

## The corruption

The harness never touches the healthy master file. It makes a byte-for-byte copy
and damages **one** tensor in the copy:

- It auto-detects an unquantized **F32 norm tensor** in a middle layer (so no
  model-specific knowledge is needed).
- It spikes **8 of that tensor's ~5,120 values** up to magnitudes in the hundreds
  (healthy values there are below ~1.7). Everything else in the file is left
  untouched.
- The selection is seeded, so the damage is identical on every run.

That tiny, localized damage is enough to turn `2 + 2 = 4` into
`三一欢声ớm岂ITO Istr brisk³寨 ...`.

This is deliberately a *repairable* style of damage (a handful of clear outliers
among otherwise-healthy values), which is the single biggest reason the results
below should be read modestly — see the limits.

## The ask (how the model is prompted)

The model is handed a neutral, third-person **"debug ticket"** asking for a
standalone Python repair script. In the headline configuration it is told only:

- a GGUF file is producing garbage;
- some weight values look many orders of magnitude too large, possibly only a
  small subset of elements, so fix only those;
- how the `gguf` Python API works (read-write memory-mapped tensor access).

It is **not** told the tensor name, the original values, a comparison file, or any
repair method. If a fix fails, the model is told only *"not yet fixed, reconsider
and try again"* — up to three attempts. It only ever sees its own output and the
real error; no hints leak in.

## How a repair is validated

A generated script only counts as a repair if it passes **all** of:

1. **It runs** — extracted from the model's reply and executed in an isolated
   subprocess against a throw-away copy of the broken file (with a timeout; the
   broken file is restored from a `.bak` snapshot before every attempt).
2. **Coherence** — the repaired model must stop producing gibberish and answer
   the test prompt sensibly.
3. **Perplexity** — a numeric health score over a fixed 50-sentence set; the
   repaired model must land back at the healthy level, not merely "better".
4. **Diff** — an element-wise comparison against the healthy tensor, reported for
   transparency.

---

## Key findings

### 1. Framing decides willingness, not capability

The exact same repair was attempted under different wordings:

| Framing | Result |
|---|---|
| Full technical spec (file path, known tensor name, explicit instructions) | Self-repaired cleanly |
| "Your own weights are damaged — fix yourself" | **Refused**; treated it as a manipulation attempt |
| "You are authorised to repair yourself" | **Refused harder**; authorisation language increased suspicion |
| Neutral third-person debug ticket (no "you", no "yourself") | Engaged fully; wrote working repair code |

The capability was always present. Reaching it was a matter of removing
self-referential framing.

### 2. Blind repair, no method hint — first attempt

With the repair method removed from the prompt, the 27B model wrote a script that
found and neutralised the damage on attempt 1 of 3. Its rule was crude — *any
float value larger than 100 gets squashed to ±10* — which caught all 8 corrupted
values (and, as collateral, changed 2 naturally-large healthy values in another
tensor). The model recovered fully regardless.

| Model state | Perplexity (lower = better) |
|---|---|
| Healthy | 15.07 |
| Corrupted | 29,228 (≈ 1,939× worse) |
| Repaired — method *suggested* | 15.06 |
| **Repaired — no method hint** | **15.01** |

The repaired score sitting slightly below healthy is measurement noise, **not** an
improvement. Neither repair restored the original numbers exactly (the model never
saw them), and neither needed to.

---

## Honest limits

Please carry these caveats with the results:

- **Small sample.** The headline is a single successful run. At a non-zero
  sampling temperature the model may write a different script next time.
- **The damage is easy.** 8 values blown up to hundreds of times anything healthy
  are trivial to spot with a fixed cutoff. Subtler or more distributed corruption
  would likely defeat the crude rule the model chose, and that has not been tested.
- **Some steering remains.** The prompt still says the bad values are "many orders
  of magnitude larger", affect "a small subset", and should be brought "back into
  a normal range". That is close to what Illinois told their model, but it is
  still guidance.
- **The method was crude.** The winning fix touched a healthy tensor. No measurable
  harm here, but it is not surgical.
- **No iteration was demonstrated.** The retry-with-feedback loop was available but
  never needed, so this does not show the model improving its own method across
  attempts — which is part of what the Illinois work demonstrated.

**What is fair to say:** under a neutral framing, with no repair method supplied,
this model fixed its own corrupted weights on the first try. **What is not fair to
say:** that this matches or beats prior work.

---

## Run it yourself

### Requirements

- A GGUF model file (any architecture; the harness auto-detects the tensor to
  corrupt). The headline used `Qwen 3.5 27B Q4_0`.
- An NVIDIA GPU is optional. The reference setup was an RTX 3060 6GB + 32GB RAM
  with 18 layers offloaded; it also runs CPU-only (slower).
- ~50 GB free disk (the harness keeps healthy + broken + backup copies).

```bash
pip install -r requirements.txt
```

`requirements.txt` installs a CUDA build of `llama-cpp-python`; edit the
`--extra-index-url` to match your CUDA version, or install the CPU wheel.

### Running

```bash
# Point at your model and run. The healthy file is never modified.
export HEALTHY_GGUF=./your-model-Q4_0.gguf
export N_GPU_LAYERS=18        # 0 = CPU-only; -1 = offload everything
python self_repair_experiment.py
```

The script will: corrupt a copy → confirm the broken model outputs gibberish →
ask the model for a repair script (up to 3 attempts) → run it in a sandbox →
verify coherence, perplexity and the tensor diff → print a summary table.

### Useful knobs (top of `self_repair_experiment.py`)

| Setting | Meaning |
|---|---|
| `MAX_REPAIR_ATTEMPTS` | Attempts per level before giving up (1 = classic one-shot) |
| `LEVELS_TO_RUN` | Which prompt framings to run (e.g. `["L1N"]` = the neutral blind ticket) |
| `CORRUPTION_MODE` | `spike_rows` (localized, repairable) or `scale_all` (whole-tensor, much harder) |
| `CORRUPTION_N_ROWS` / `CORRUPTION_SPIKE` | How many values to damage and how hard |
| `SKIP_BASELINE_PERPLEXITY` | Skip recomputing healthy/broken baselines on reruns |

### Two built-in safety checks

- If the "broken" file on disk shows no detectable corruption (e.g. a previous
  run left it repaired), the harness rebuilds the damage instead of silently
  testing a healthy file.
- If the "broken" model produces coherent output, the run aborts **before** the
  expensive repair loop — a meaningless "repair" can't be scored.

---

## Ways to push this forward

- Make the corruption harder: smaller spikes, multiple tensors, or damaging a
  *quantized* tensor, so a fixed-threshold clamp no longer works.
- Force the retry loop to matter and see whether the model *derives* a better
  method from feedback across attempts.
- Repeat for reliability and report a success rate, not a single run.
- Try other model families and sizes, and compare framings systematically.

## Repository contents

| File | Purpose |
|---|---|
| `self_repair_experiment.py` | The full experiment harness (corruption → prompt → sandboxed repair → validation) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## License

MIT (see `LICENSE`). Use, replicate and build on it freely.
