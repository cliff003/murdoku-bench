# Models

`bench/models.json` is the run matrix: one entry per model and mode, with the Hugging Face revision every
shard used, the vLLM tool-call and reasoning parsers, extra serve flags, the GPU memory a run needs and a
job time limit that fit our runs. `scripts/plan_runs.py` reads it; this page summarises it.

## Roster

| Run | Tier | Model @ revision | Size | Tool / reasoning parser | GPU memory | License |
|---|---|---|---|---|---|---|
| `qwen3.5-4b` | A | `Qwen/Qwen3.5-4B` @ `851bf6e` | 4.7B dense | `qwen3_xml` / `qwen3` | 80 GB | Apache-2.0 |
| `qwen3.5-4b-think` | A | `Qwen/Qwen3.5-4B` @ `851bf6e` | 4.7B dense | `qwen3_xml` / `qwen3` | 80 GB | Apache-2.0 |
| `qwen3.5-9b-think` | A | `Qwen/Qwen3.5-9B` @ `c202236` | 9.7B dense | `qwen3_xml` / `qwen3` | 80 GB | Apache-2.0 |
| `qwen3.5-27b-think` | A | `Qwen/Qwen3.5-27B` @ `fc05dae` | 27.8B dense | `qwen3_xml` / `qwen3` | 80 GB (lab), 141 GB (native) | Apache-2.0 |
| `qwen3.8-27b-think` | A | `Qwen/Qwen3.8-27B` @ `1d4bf0f` | 27.8B dense | `qwen3_xml` / `qwen3` | 80 GB (lab), 141 GB (native) | Apache-2.0 |
| `qwen3.8-27b` | opt | `Qwen/Qwen3.8-27B` @ `1d4bf0f` | 27.8B dense | `qwen3_xml` / `qwen3` | 80 GB (lab) | Apache-2.0 |
| `gemma-4-e4b-think` | B | `google/gemma-4-E4B-it` @ `ee0ef60` | 4.5B effective | `gemma4` / `gemma4` | 80 GB | Apache-2.0 |
| `nemotron-3-nano-4b-think` | B | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35d` | 4.0B, hybrid Mamba-Transformer | `qwen3_coder` / `nemotron_v3` | 80 GB | NVIDIA open model license |
| `gemma-4-26b-a4b-think` | B | `google/gemma-4-26B-A4B-it` @ `4d7ae49` | 25.8B MoE, about 4B active | `gemma4` / `gemma4` | 80 GB (lab), 141 GB (native) | Apache-2.0 |
| `muse-glimmer-30b-think` | B | `meta-models/Muse-Glimmer-30B` @ `a4e59da` | 29.6B dense | `muse_glimmer` / `muse_glimmer` | 80 GB | Apache-2.0 |
| `k2-horizon-7b-think` | B | `IFM/K2-Horizon-7B` @ `4622f94` | 9.0B dense | `k2_horizon` / `k2_horizon` | 80 GB | Apache-2.0 |
| `k2-horizon-3.7b-think` | B | `IFM/K2-Horizon-3.7B` @ `9d280ff` | 5.1B total | `k2_horizon` / `k2_horizon` | 80 GB | Apache-2.0 |
| `ling-3.0-tiny-think` | B | `inclusionAI/Ling-3.0-tiny` @ `9a98e35` | 7.9B MoE | `ling3` / `ling3` | 80 GB | MIT |
| `granite-4.2-3b-think` | B | `ibm-granite/granite-4.2-3b` @ `e459acc` | 3.7B dense | `qwen3_coder` / `granite_thinking_parser` | 80 GB | Apache-2.0 |
| `minicpm5-2b-think` | B | `openbmb/MiniCPM5-2B` @ `f974000` | 2.5B dense | `minicpm5` / `qwen3` | 80 GB | Apache-2.0 |
| `qwen3-vl-4b-think` | B | `Qwen/Qwen3-VL-4B-Thinking` @ `1de27d8` | 4.4B with the vision encoder | `hermes` / `qwen3` | 80 GB | Apache-2.0 |
| `ministral-3-3b-think` | B | `mistralai/Ministral-3-3B-Reasoning-2512` @ `4a36357` | 3.85B with the vision encoder | `mistral` / `mistral` | 80 GB | Apache-2.0 |
| `qwen3.5-2b-think` | opt | `Qwen/Qwen3.5-2B` @ `15852e8` | 2.3B with the vision encoder | `qwen3_xml` / `qwen3` | 80 GB | Apache-2.0 |
| `frognano-4b-think` | opt | `microsoft/FrogNano-4B-2609` @ `b90468c` | 4.7B with the vision encoder | `qwen3_xml` / `qwen3` | 80 GB | MIT / Apache-2.0 (the card lists both) |
| `k2-horizon-32b-think` | opt | `IFM/K2-Horizon-32B` @ `4b05c13` | 34.8B dense | `k2_horizon` / `k2_horizon` | 141 GB | Apache-2.0 |
| `qwen3.8-flash-next-think` | opt | `Qwen/Qwen3.8-Flash-Next-FP8` @ `236dfdf` | 180B in total, FP8 MoE, about 6B active | `qwen3_xml` / `qwen3` | 4 × 80 GB, tensor parallel | qwen-community-1.0 |

Extra vLLM flags: `--trust-remote-code` for the K2-Horizon, Ling and MiniCPM5 models;
`--trust-remote-code --mamba-ssm-cache-dtype float32` for Nemotron; `--tokenizer-mode mistral
--config-format mistral --load-format mistral` for Ministral (from its model card); `--tensor-parallel-size 4
--enable-expert-parallel --moe-backend triton` for Qwen3.8-Flash-Next. Full revisions are in
`bench/models.json`.

A run name ending in `-think` uses the model's thinking mode; `qwen3.5-4b` and `qwen3.8-27b` are the same
checkpoints without it.

## Why these models

- **Tier A, the Qwen family.** Qwen3.5-4B is the base model of our trained checkpoint, in both modes.
  Qwen3.5-9B and Qwen3.5-27B complete its own size curve within one generation. Qwen3.8-27B is the teacher
  of our distillation data; it is a newer generation than the base model, so the Qwen3.5-27B separates size
  from generation.
- **Tier B, other families.** Models of the base model's size from other families (Gemma-4-E4B,
  Nemotron-3-Nano-4B, K2-Horizon-3.7B, Granite-4.2-3B, MiniCPM5-2B, and the multimodal Qwen3-VL-4B and
  Ministral-3-3B), models between 4B and 9B (K2-Horizon-7B, Ling-3.0-tiny), and two stronger models that fit
  one GPU (Gemma-4-26B-A4B, Muse-Glimmer-30B). They show whether the base model's failures are specific to
  Qwen, and where a trained 4B model lands among open models up to about 30B.
- **Optional runs.** Qwen3.5-2B (the bottom of the Qwen3.5 size curve), FrogNano-4B (the same base model
  after RL post-training as a coding agent: does general agentic RL transfer?), and Qwen3.8-27B without
  thinking. Two more are reported outside the main tables: K2-Horizon-32B on the large boards only, and
  Qwen3.8-Flash-Next as a large reference from the teacher's generation.

Every listed model is ungated on Hugging Face, supports at least 128k tokens of context, and has native
tool-call and reasoning parsers in vLLM 0.31. Nemotron uses NVIDIA's own license; check its terms before
publishing results.

## GPU memory

One GPU per job, except the tensor-parallel reference model. Models up to about 10B fit any 40 GB card, but
the reported runs used only NVIDIA H100 (80 GB) and H200 (141 GB) cards, so that speed is comparable across
runs, and the 2-hour episode limit of the native profile makes slower cards change the result.

The 26B to 28B models need an H200-class card under `native`: on an 80 GB card the KV cache of Qwen3.8-27B
holds about 293k tokens (measured), only about two full 131k contexts for eight parallel episodes, so vLLM
keeps pausing requests and episodes run into the time limit. A 141 GB card holds about 1.15M tokens.
Under `lab`, which has no episode time limit, an 80 GB card only lengthens the run. Muse-Glimmer-30B fits
80 GB everywhere because most of its layers use a sliding window. K2-Horizon-32B needs 141 GB for its KV
cache.

## Excluded models

- **gpt-oss-20b and gpt-oss-120b.** Their chat template reads each tool's top-level description, and three
  of Murdoku Lab's four tools have none. Rendering the prompt fails, so vLLM's `/tokenize` answers HTTP 400
  and the harness cannot count the context; in our smoke test every episode stopped at its first request.
  Running them would need a patched template or different tool schemas for these models alone. Their
  entries and the reason are kept under `excluded` in `bench/models.json`.
- **Llama.** Every Llama checkpoint needs manual access approval, the small ones have no reasoning mode,
  and Llama 4 Scout is a 109B mixture of experts without reasoning. Meta's current open model, Muse
  Glimmer, is in tier B.
- Models that need more than one node, and models with less than 64k tokens of context.

## Sampling under native-v2

The `native-v2` profiles (docs/protocol.md) sample every run with its own `sampling` entry: the model's
official thinking-mode values at the pinned revision, from the model card, else the repository's
`generation_config.json`. A value neither gives is the neutral default (top-k off, min-p 0, no penalties). The
entries were read from the pinned files; `source` and `url` in each entry say where.

| Run | Temperature | Top-p | Top-k | Presence penalty | Source |
|---|---|---|---|---|---|
| `qwen3.5-4b-think`, `qwen3.5-9b-think`, `qwen3.5-27b-think` | 1.0 | 0.95 | 20 | 1.5 | card: thinking mode for general tasks (Qwen3.5-27B's `generation_config.json` says temperature 0.6; the card comes first) |
| `qwen3.8-27b-think`, `qwen3.8-flash-next-think` | 1.0 | 0.95 | 20 | 0 | card: Thinking Mode |
| `qwen3-vl-4b-think` | 1.0 | 0.95 | 20 | 1.5 text, 0 screenshots | card: Generation Hyperparameters, Text and VL |
| `gemma-4-e4b-think`, `gemma-4-26b-a4b-think` | 1.0 | 0.95 | 64 | 0 | card: Sampling Parameters; `generation_config.json` agrees |
| `muse-glimmer-30b-think` | 1.0 | 0.95 | 64 | 0 | card: Best Practices; reasoning strength stays the template's default, high |
| `ministral-3-3b-think` | 0.7 | 0.95 | off | 0 | card: Recommended Settings (temperature), its vLLM example (top-p) |
| `k2-horizon-3.7b-think` | 1.0 | 0.95 | off | 0 | card: Recommended settings, reasoning effort high |
| `frognano-4b-think` | 0.6 | 0.95 | off | 0 | card: its evaluation settings (temperature 0.6, repetition penalty 1.0) |

All entries have min-p 0 and repetition penalty 1.0. Runs without an entry (the other K2-Horizon models, Ling,
Granite, MiniCPM5, Nemotron, Qwen3.5-2B and the non-thinking runs) cannot be planned under `native-v2` until one
is added.

Screenshot runs of `gemma-4-e4b-think` are served with `--mm-processor-kwargs {"max_soft_tokens":1120}` (`vision_vllm_args`).
Gemma 4 scales every image to fill a budget of soft tokens: 70, 140, 280, 560 or 1120, default 280. Its model card
recommends the high budgets for reading small text, and the boards have small coordinates and names. At 1120 one token
covers 26 to 38 pixels of a benchmark screenshot, close to the 32 pixels of a Qwen token; at 280 it covers 51 to 77.
The other models use their processor's defaults.

## Adding a model or a trained checkpoint

1. Add an entry to `bench/models.json` with the Hugging Face id or a local path, and the revision.
2. Give a fine-tuned checkpoint its base model's parsers, and set `thinking` the same way as the runs it is
   compared with.
3. For `native-v2`, add its `sampling` entry: the checkpoint's own `generation_config.json` if it sets sampling,
   else the base model's card values, with the source written down.
4. Smoke-test it (`scripts/plan_runs.py --smoke`), then run the same shards under the same profile and
   summarize it together with the baselines.
