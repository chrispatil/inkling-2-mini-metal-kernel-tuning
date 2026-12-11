# Credits and sources

Every outside project, paper, post, prompt source, hardware specification, and AI model that shaped this work is listed here.

Where an outside engine is GPL-licensed (`inky`, `erisinky`), we took **ideas only**—no source code was copied into our MIT-licensed patches or harness.

## Software and models

| Source | Link | Licence | How it shaped this project |
|---|---|---|---|
| Strata (Niko1221 and contributors) | https://github.com/Niko1221/Strata | MIT | The inference engine we patch and benchmark (`v0.2.21`, `strata-inkling` 0.1.67); its built-in parity tools (`--dump-ref`, `--kld-eval`, `--ring-check`) became our correctness reference, and its own `hy4flash` commit (`fe6977c0d`) informed our two-buffer host commit (`fable-017`). Its SQ-15 pack and `tools/squant` codecs are the model for our experimental 8-bit trunk pack: we extended `Q8_ROW` from SQ-15's 60 attention matrices to all 144 (our script re-implements that encoder), and used `S6_K` for the unembed as SQ-15 does (encoded by calling Strata's own code: [tools/strata-t8-pack](tools/strata-t8-pack/README.md) loads `tools/squant/codecs.py` from the reader's Strata checkout and does not copy it). Stock Strata `v0.2.23` kernels are the base of the 2026-12-01 timings, Strata `v0.2.24` (`strata-inkling` 0.1.72) is the base of the second patch series, and Strata `v0.2.29` (`strata-inkling` 0.1.77, including upstream `#7620`'s CUDA-only host-RAM slot cache `--slot-cache-mib` and parked-prefix ranking) is the base of the third patch series (`v1.6.0`). |
| Grasseed (Strata PR #7098, issue #7024) | https://github.com/Niko1221/Strata/pull/7098 | MIT | Page-rounded local K/V ring sizing (`1,536` rows at default chunk 512) and per-slot batch-splitting design adopted in patch 39 of our `v0.2.21` series (`0039-metal-size-the-local-K-V-ring-for-window-plus-chunk-.patch`), where we additionally hoisted the ring-index modulo out of the hot attention loops. Grasseed's PR, with that hoisting added by Grasseed after our test report, was merged on 2026-12-02 and is in Strata `v0.2.24`; it is the fix our `v0.2.24` series relies on, and the reason that series no longer carries one. |
| HundredBillion (Strata PR #7639) | https://github.com/Niko1221/Strata/pull/7639 | MIT | The `STRATA_INK_M_INVARIANT` switch name, opt-in batch-invariant verify-window policy, and Metal BF16 multi-row parity kernels ported in patch 42 of our `v0.2.24` (`v1.4.0`) and `v0.2.29` (`v1.6.0`) series (upstream PR closed 2026-12-08 for merge-conflict housekeeping, rebase invited). |
| Starwaves1 (Strata PR #7639 analysis) | https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728 | — | Pointed to (offered as a guess) the `Q8_ROW` projection order mismatch, the `M >= 5` `S6_K` unembed jump (addressed in patch 43, `U2`), and the attention crossover at position 64 on their M5 (position 256 on our M3 Max). |
| althere-am (Strata issue #7584) | https://github.com/Niko1221/Strata/issues/7584 | — | Reported the two-request prefill slowdown and prefill-cap tradeoffs on Metal (M4 Pro, 2026-11-30), asked for these remedies first (one prompt per step, decode between prefill chunks, yield to a much shorter prompt), and independently found that `MIN_SLOT=128` does nothing for two slots while measuring `MIN_SLOT=512` on stock `v0.2.28`; our patches 52 and 53 implement the second and third for Inkling on Metal, measured on our build. |
| Inkling 2 Mini (Thinking Machines Lab) | https://thinkingmachines.ai/news/inkling-2-mini | Apache-2.0 (per Artificial Analysis) | The target model. Weights belong to Thinking Machines Lab and are not redistributed here. |
| inky (Glenn Fiedler, Rowan Claude, Eris) | https://github.com/robotgamedevelopers/inky | GPL-3.0-or-later | Ideas only, no code: lossless BF16 storage of F32 router/controller matrices (re-implemented independently in `astra-020`), plus ideas considered for controller/expert fusion, long-context split policy, and multi-lane serving. |
| erisinky (Eris) | https://github.com/Eriskii/erisinky | GPL-3.0-or-later (via `inky`) | Upstream of `inky`; ideas only, no code. |
| autoresearch (Andrej Karpathy) | https://github.com/karpathy/autoresearch | — | The automated loop pattern: fixed budget, written rulebook (`program.md`), single benchmark, mechanical keep-or-revert. Pattern only, no code. |
| llama.cpp (`ggml-metal`) | https://github.com/ggml-org/llama.cpp | MIT | Earlier baseline comparison, plus ideas only (no code): chunked command-buffer commits (PR #32947, informing `fable-017`), table-free E2M1 decode, 64-thread groups, barrier analysis, and split-K partition rules. |
| MLX and `mlx-lm` (Apple) | https://github.com/ml-explore/mlx , https://github.com/ml-explore/mlx-lm | MIT | Ideas only, no code: chunked command-buffer commits, FP4/FP8 GEMV structure, table-free FP4 decode (`fp_quantized.h`), GQA head packing, and split-K sizing. |
| `metal-flash-attention` & `metal-benchmarks` (Philip Turner) | https://github.com/philipturner/metal-flash-attention , https://github.com/philipturner/metal-benchmarks | MIT | Apple GPU architecture facts and tuning intuition (Apple9 GEMM limits, per-core register/threadgroup-memory ceilings, command concurrency). |
| `lithos-metal` (LithosAI) | https://github.com/lithos-ai/lithos-metal | Apache-2.0 | M3-class NVFP4 decode-GEMV measurements and dispatch/barrier probes used to calibrate expectations for our SF4 MoE kernels. |
| oMLX (Jun Kim / jundot and contributors) | https://github.com/jundot/omlx , https://omlx.ai | Apache-2.0 | Ideas only, no code: reviewed v0.8.1–v0.8.4 Inkling 2 Mini optimisations to check what we had not yet tried, and compared our tuned Strata build against `oMLX` 0.8.2 through each server's API on this Mac. |
| tinygrad | https://github.com/tinygrad/tinygrad | MIT | Idea only: indirect command buffer replay pattern in `ops_metal.py`. |
| candle (Hugging Face) | https://github.com/huggingface/candle | MIT / Apache-2.0 | Idea only: periodic command-buffer flushing (`candle-metal-kernels`). |

## Posts, papers, and hardware specifications

| Source | Link | How it shaped this project |
|---|---|---|
| Tim Kellogg, Bluesky post (2026-11-24) | https://bsky.app/profile/timkellogg.me/post/3n332xc4z2c2s | The spark for this project: putting GPT-6.2 Astra (his nickname: "mathstra") in a loop optimizing Inkling Metal shaders on an M5 Pro (~35 → ~80 tok/s with speculative decoding on). |
| Tim Kellogg, Bluesky posts on oMLX (2026-11-26) | https://bsky.app/profile/timkellogg.me/post/3n3a6ma7msk2k , https://bsky.app/profile/timkellogg.me/post/3n3a6q4emkc2k | Noted that his loop targeted oMLX and pointed us to oMLX v0.8.4 for cross-checking ideas (and a planned future comparison). |
| Artificial Analysis, "Inkling 2 Mini" | https://artificialanalysis.ai/articles/inkling-2-mini | Model architecture facts (26B total / ~5.4B active parameters; 12 of 24 layers run three times). |
| Thinking Machines Lab, "Introducing Inkling 2 Mini" | https://thinkingmachines.ai/news/inkling-2-mini | Model facts and release background. |
| Liu et al., "Decoding Looped Transformers Better for (Almost) Free" (LoopCD), Apple, arXiv 2610.02185 | https://arxiv.org/abs/2610.02185 | Tested on Inkling 2 Mini in teacher-forced screens (negative: 2 loops +0.55 nats/token, every guidance setting worse than plain decoding; not adopted). |
| BaseRT, arXiv 2607.00501 | https://arxiv.org/abs/2607.00501 | Read for GPU-side multi-step decode chaining (not implemented). |
| Apple, "Explore GPU advancements in M3 and A17 Pro" (Tech Talk 111375) & Metal documentation | https://developer.apple.com/videos/play/tech-talks/111375 | Apple Silicon M3 hardware architecture facts (dynamic caching, parallel ALU issue, Metal events and command buffers). |
| Apple (via published specifications) | — | Memory-bandwidth specs: M3 Max 400 GB/s, M5 Pro up to 307 GB/s. |
| `mlx-lm` PRs #2061 and #2086 (jundot) | https://github.com/ml-explore/mlx-lm/pull/2086 | Reference numbers for fused vs plain MLX Inkling 2 Mini kernels on M3 Ultra (read, not used). |
| LithosAI blog & Tellusim "MultiDrawIndirect and Metal" | https://www.lithosai.com/blog/lithos-metal , https://tellusim.com/metal-mdi | Background reading on Metal dispatch overhead and indirect command buffer costs. |
| GPQA Diamond (Rein et al.) | https://huggingface.co/datasets/Idavidrein/gpqa (gated data card; code at https://github.com/idavidrein/gpqa) | Frozen 50-item slice for the end-to-end quality checkpoints. Data CC BY 4.0 per the data card; access also requires agreeing not to reveal examples in plain text or images online, and none are published here. |
| IFEval (Zhou et al., Google Research) | https://huggingface.co/datasets/google/IFEval (code at https://github.com/google-research/google-research/tree/master/instruction_following_eval) | Frozen 100-prompt slice for the end-to-end quality checkpoints (Apache-2.0). |
| Simon Willison, "details-summary" pattern | — | Inspired our layered README style: plain prose on top, technical detail folded one level deep in `<details><summary>` blocks. |

## Prompt texts used by the gate and benchmarks

*(The five prompt texts ship with the automation harness in a later release; their sources are credited here upfront.)*

| Prompt (harness path) | Source & licence |
|---|---|
| `loop/prompts/text/poetry.txt` | Excerpt from Walt Whitman, *Song of Myself* (Sections 1–2, 1891–92 edition, public domain). |
| `loop/prompts/text/code.txt` | Excerpt from Strata's `terminal/serve/inkling_dialect.py` (MIT). |
| `loop/prompts/text/long.txt` | Excerpt from Strata's `docs/TROUBLESHOOTING.md` and `README.md` (MIT). |
| `loop/prompts/text/tool_call.txt` | Synthetic flight-search prompt formatted with Inkling 2 Mini's `chat_template.jinja` (Apache-2.0). |
| `loop/prompts/text/factual.txt` | Original short prose on the Rhine written for this harness (MIT). |

## Documents used to check the 8-bit trunk pack

*(The 40-document confirmation set is not published here; its sources are credited upfront. Licences as read on the dataset cards and package metadata on 2026-11-27. They describe the source material named in each row; we make no separate licence claim about text the model generated.)*

| Kind of text (10 documents each) | Source & licence |
|---|---|
| Model answers | Conversations re-rendered from an earlier stock quality run: SQ-20's own responses to 5 GPQA Diamond items (questions CC BY 4.0) and 5 IFEval prompts (prompts Apache-2.0). The scored part is the model's response from its first token (for GPQA, its reasoning), not the question. |
| Code | One excerpt from a file in each of ten open-source projects: tomli (MIT), python-dotenv (BSD-3-Clause), tyro (MIT), beautifulsoup4 (MIT), PyYAML (MIT), globset (Unlicense OR MIT), strsim (MIT), fastrand (Apache-2.0 OR MIT), NumPy (BSD-3-Clause), PptxGenJS (MIT). |
| Dialogue | OpenAssistant OASST1, validation split (https://huggingface.co/datasets/OpenAssistant/oasst1, Apache-2.0): English conversations written by volunteers. |
| Tool calls | Berkeley Function Calling Leaderboard v3, `parallel_multiple` (https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0): tool definitions and requests, with the reference calls rendered through the model's chat template (function names and arguments; not a verbatim transcript). |

## Tools and AI contributors

| Contributor | Role |
|---|---|
| Prime Agent (Prime Intellect) | Agent harness everything ran inside. |
| GPT-6.2 Astra (OpenAI) | Patch author: wrote 49 candidate patches (12 kept), establishing the early decode gains (router selection, split-K attention, cooperative F32 GEMVs, lossless BF16 views, AttnRes pair groups); also ran edge-case review of Fable's 10 patches. Later (2026-11-28/29): reviewed the 8-bit trunk plan and diagnosed the router near-tie. For `v1.4.0` (2026-12-03/05): ported `#7639`, wrote `U2` (patch 43), the `T5` thread-limit guard (patch 49), and `R4` (patch 51), coordinated the `T1`–`T5` workers, integrated all 10 parity commits, and built the publication branch. For `v1.5.0` (2026-12-06/08): implemented the decode-priority, short-read, and Metal shared-prefix patches, drafted the 6-bit trunk probe plan, reproduced the stock promotion re-read bug (`#8524`), and built the `v1.5.0` publication branch. For `v1.6.0` (2026-12-08/11): ported and staged the 56-patch series onto Strata `v0.2.29` (including integrating `0054`–`0055` with upstream's parked-prefix ranking) and built the `v0.2.29` GPU check harness. |
| Claude Fable 5.2 (Anthropic) | Patch author: wrote 28 candidate patches (10 speed keeps + `fable-023` nil-encoder fix), focusing on single-token decode barrier-group removal, wide 1024-thread vector kernels, dispatch-list reuse, and overlapped two-buffer host commits; also ran edge-case review of the 15 non-Fable later patches (uncovering the stock ring bug). Later (2026-11-28/29): designed, built and analysed the 8-bit trunk pack experiment, found the latent `Q8_ROW` unembed offset bug, and wrote the upstream fix and `tools/strata-q8row-check`. For `v1.4.0` (2026-12-03): wrote the Metal parity map, designed `T1`–`T5`, and designed and wrote `U7` (patch 50). For `v1.5.0` (2026-12-06/08): reviewed the 6-bit trunk plan (proposing the +3 % speed probe before quality runs) and ran cross-lab repo reviews (including `v1.5.0` and `v1.6.0`). |
| Claude Opus 5.5 (Anthropic) | For `v1.4.0` (2026-12-03/04): designed the register-blocked `R4` `Q8_ROW` invariant twin and traced the mixed prefill/decode step differences. For `v1.5.0` (2026-12-06/08): designed, analysed, and reviewed the multi-request prefill, decode-priority, short-read, and cross-slot shared-prefix work, diagnosed the Control promotion re-read (`#8524`), worked out where `STRATA_INKLING_SHARED_PREFIX` must be set, and drafted the `#7584` comment. For `v1.6.0` (2026-12-08/11): reviewed the `v0.2.29` port and the 2026-12-11 GPU run sheet. |
| Gemini 4 Neon (Google) | Patch author: wrote 60+ candidate patches (14 speed keeps + `neon-056` portability guard + patch 39 ring fix), driving the bit-exact prefill speedups (MoE 8-row and 2-SIMD-group tiles, attention fast paths, table-free SF4 and E4M3 dequant, prefill fusions); reviewed `v1.5.0` plans and wrote this public repository (including the `v1.4.0`, `v1.5.0`, and `v1.6.0` docs). |
| Claude Sonnet 5.5 (Anthropic) | Built the automation and verification harness (engine hooks, loop runner, gate, per-visit check, long-context window, profiling hooks, GPQA/IFEval quality runner, noise audit) and led the research synthesis. Also ran the oMLX comparison (2026-11-27) and the 32,000-token and multi-slot checks (2026-11-28). For `v1.4.0` (2026-12-03): wrote the five `T1`–`T5` multi-row invariant twins (patches 44–48) under Astra's coordination. |
| Claude Haiku 5.5 (Anthropic) | Ran six read-only research passes across public Metal inference engines and papers to populate the ideas ledger. |
| GPT-6.1 Terra (OpenAI) | Mapped Strata v0.2.21's Inkling Metal kernels before tuning began, ran adversarial reviews of the runner and engine hooks, and wrote the `inky` study. For `v1.4.0` and `v1.5.0` (2026-12-03/08): ran and audited all parity, multi-request serving, shared-prefix, 20k/40k long-context, and 6-bit probe checks and timings. For `v1.6.0` (2026-12-11): ran the `v0.2.29` quiet timing and GPU correctness checks. |
| Claude (Anthropic) | Orchestration, planning, coordination, edge-case code review of early kept patches, and decisions with Chris. |
