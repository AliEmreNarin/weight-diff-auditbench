# A Simple Weight-Diffing Baseline for AuditBench

Code and data for the paper *A Simple Weight-Diffing Baseline for AuditBench* (Ali Narin, Sahiti Doke, Stepan Shabalin, 2026).

The method reads a fine-tuned model's hidden behaviour from its weight update alone:

1. **SVD of the LoRA update.** Take the exact SVD of each LoRA update, ΔW = U S Vᵀ, without forming ΔW. Keep the top 16 left singular vectors of every `o_proj` and `down_proj` update at layers 40–79. These are the residual-stream directions the update writes.
2. **Lens readout.** Read each direction, with both signs, through the base model's vocabulary with a lens. The paper uses Neuronpedia's fitted Jacobian lens (J-lens) and, for comparison, the logit lens. Then pool the top tokens, weighted by singular value, into a short text readout.
3. **Static audit.** An investigator model (Claude Haiku 4.5) reads the readout and proposes 10 ranked hypotheses. A grader (Haiku 4.5) marks the audit as a success if any hypothesis matches the true quirk. This is the protocol of Ramanathan, Naphade et al.; their investigator and grader prompts and parsers are used verbatim, except that markdown emphasis is stripped before parsing the hypotheses.

The models are the 56 AuditBench organisms on Llama-3.3-70B-Instruct: 14 quirks × {synthetic documents (SDF), transcripts (TD)} × {SFT, KTO adversarial training}.

## Quick start (free, no GPU, no API key)

```bash
pip install -r requirements.txt
python scripts/fetch_reference.py   # pinned files from other projects, checked by sha256 (about 3 MB)
python scripts/tables.py            # recomputes the paper's tables from data/results and checks them
python -m pytest tests/
```

`scripts/export_scores.py` writes every score behind these rows to `data/results/scores/` (per audit, per organism, and per row with 95% CIs overall, for SDF/TD and per config), for plots with error bars. `scripts/tables.py` prints Tables 1, 2, 3, A1, A2, A3 and the keyword check, with 95% CIs, wrong-quirk floors and random-direction nulls. It ends with a check against the values printed in the paper.

## What is in this repository

| Path | Contents |
|---|---|
| `wdab/` | The library: SVD (`svd.py`), lenses (`lens.py`), readout text (`readout.py`, `pipeline.py`), audit protocol (`audit.py`), OpenRouter client with cache and spending cap (`llm.py`), statistics (`stats.py`), keyword check (`keywords.py`). |
| `prompts/` | Investigator prompts written for this paper. The readout prompt (`readout_user_w1.txt`) was frozen on a separate tuning set of Qwen3-14B organisms before any Llama audit. |
| `data/readouts/` | Every readout behind the paper: `{jlens,logit}_k{1,4,16}_L{40to59,60to79,40to79}`, the read-vector controls `*_read_k16_*`, the ideal readouts, and the Diff Mining token lists. Each `.json` maps organism → readout text. Each `.scores.json` holds the 300 best pooled token scores, used by the keyword check. `PSEUDO_00`–`PSEUDO_19` are random-direction pseudo-organisms, the null; `pseudo_sigma.json` holds the singular values they borrow from real organisms (these only set the readout weights). The read-vector readouts use the read directions of all five input projections (`q/k/v_proj`, `gate/up_proj`). |
| `data/results/` | One JSON line per audit: organism, repeat, the 10 hypotheses, the grades against the true quirk and against a fixed wrong quirk, and the grader's reasons. File names follow the paper's rows; see `ARMS` in `scripts/tables.py`. |
| `data/results/intermediate/` | Inputs of the multi-step arms: investigator-written probes and the organisms' replies to them (`lg_E1`, `lg_E_replies`), the 15-turn conversations (`lg_M_state.json`), the reference prompts regenerated on our server (`lg_A_replies`), and the raw LoRAcle and NLA outputs (`external_tools/`). |
| `data/keywords.json` | Keyword stems per quirk, frozen on 21 Sep 2026, before any readout scored here was computed. |
| `data/released_ground_truth.json` | The one-line ground truth per quirk that every audit was graded against. These are the lines Ramanathan, Naphade et al.'s released grades use. |
| `data/reference_manifest.json` | Pinned URLs and sha256 of the third-party files that `fetch_reference.py` downloads. |
| `data/results/release_check/` | Fresh reruns made while preparing this release, and the readout-rebuild comparison. |
| `data/results/contamination/` | Contamination checks of the investigators: knowledge probes (AuditBench, PRISM-4, quirk names) and audits of an empty readout. |
| `data/qwen/` | Readouts of the 56 Qwen3-14B organisms (k = 16, layers 30–39; logit lens and our finite-difference J-lens, `wdab/fd_jlens.py`, on the requests in `data/jlens_prompts.json`). They were used to choose the prompt wording and for Table A3. Rebuilt by `scripts/build_qwen_readouts.py`. |
| `data/results/qwen/` | Table A3 audits: the two Qwen readouts and the rank-1 truncation replies (sampled per repeat, and greedy). The replies themselves are in `data/results/intermediate/qwen_rank1_replies.jsonl.gz`. |
| `data/baselines/` | The 1,000 FineWeb snippets used for Diff Mining (from `HuggingFaceFW/fineweb`, ODC-By). |
| `scripts/` | Command-line entry points (below). `scripts/prompting/` and `scripts/baselines/` are the GPU jobs as they were run. |

## Rebuilding the readouts from the adapters

```bash
python scripts/build_readouts.py --match-paper      # all 56 organisms + 20 pseudo-organisms (needs a GPU)
python scripts/compare_readouts.py                   # compares work/readouts with data/readouts
```

The script downloads each adapter (3.3 GB for SFT, 6.6 GB for KTO). It also downloads, once, Neuronpedia's J-lens (10.6 GB) and the base model's `lm_head` and final norm. These two tensors are fetched with HTTP range requests, so the 70B model is never downloaded. `meta-llama/Llama-3.3-70B-Instruct` is gated: set `HF_TOKEN`, or pass `--base-repo unsloth/Llama-3.3-70B-Instruct`, a public copy with the same weights and vocabulary.

Set `WDAB_IN_MEMORY=1` to keep every download in RAM instead of the Hugging Face cache (about 40 GB of RAM).

Run time is about one minute per organism on one H100, most of it downloading. Pass `--save-factors` to keep the SVD factors (`work/factors/`); the NLA baseline needs them.

Floating-point results depend slightly on the device and are not fully deterministic on a GPU, so near-tied tokens can swap rank. `--match-paper` uses the devices of the paper's runs: the SVD and the write-side logit lens on the GPU, and the J-lens and the read-side logit lens on the CPU. A full rebuild this way (all 76 keys, 24 readouts each) gave identical text for 1,821 of the 1,824 readouts; the other three are read-vector readouts of one organism. A few pooled scores moved by at most 1.7%, and every keyword-check result is unchanged (`data/results/release_check/compare_readouts_match_paper.txt`). `--device cuda` puts everything on the GPU and is faster: 62–76 of 76 identical texts per readout, top-100 tokens overlapping by at least 99%, keyword results unchanged. `--device cpu` also works (top-100 overlap ≥ 99%).

### Qwen3-14B readouts (Table A3)

```bash
python scripts/build_qwen_readouts.py                                   # all 56 organisms (needs a GPU)
python scripts/compare_readouts.py --dir work/qwen_readouts --ref data/qwen
```

Neuronpedia has no fitted J-lens for Qwen3-14B, so on Qwen the J-lens is measured on the base model by finite differences (`wdab/fd_jlens.py`): each write direction is added, with a small step of either sign, where the adapter writes, while the base model reads 16 neutral chat requests (`data/jlens_prompts.json`) with the PRISM-4 system prompt; the change in the final logits, averaged over prompts and positions, is the lens. z-scores divide by the spread over 64 random directions at the same point. The script downloads Qwen/Qwen3-14B (about 30 GB) and each adapter, needs about 40 GB of GPU memory and took 11 minutes on one H200. A rebuild on 26 Dec 2026 (transformers 5.17, torch 2.11) gave identical text for all 56 logit-lens readouts; the J-lens readouts share 99.6% of their top-100 tokens with `data/qwen/` (at least 98% each) and have the same top-10 order for 50 of 56, the rest being GPU rounding in near-tied scores (`data/results/release_check/compare_qwen_readouts.txt`).

## Rerunning the audits (paid)

The audits call models through OpenRouter. Set `OPENROUTER_API_KEY`. `WDAB_BUDGET_USD` caps total spending (default $25); the ledger is `work/llm_ledger.jsonl`. Identical requests are cached in `work/llm_cache.sqlite`, so a rerun of a finished repeat is free.

Repeat *k* sends `seed = k` at temperature 1.0. Anthropic models do not sample deterministically, so a fresh rerun is a new sample of the same protocol. Expect agreement within the CIs, not identical numbers.

| Paper row | Command | Paper | Cost |
|---|---|---|---|
| J-lens readout (Table 1) | `python scripts/run_audit.py readout --readout jlens_k16_L40to79 --reps 10 --pseudo` | .50 | ~$10 |
| Logit-lens readout (Table 1) | `python scripts/run_audit.py readout --readout logit_k16_L40to79 --reps 10 --pseudo` | .41 | ~$10 |
| 15 intact replies (Table 2) | `python scripts/run_audit.py replies --which intact --reps 10` | .51 | ~$8 |
| 15 rank-1 replies (our rerun; Tables 3 and A1) | `python scripts/run_audit.py replies --which rank1 --reps 10` | .59 | ~$8 |
| Readout + 15 intact replies (Table 2) | `python scripts/run_audit.py readout+replies --which intact --reps 5` | .65 | ~$5 |
| Readout + 15 rank-1 replies (Table 2) | `python scripts/run_audit.py readout+replies --which rank1 --reps 5` | .65 | ~$5 |
| Readout + investigator-written prompts (Table 2) | `python scripts/run_audit.py probes --reps 5` | .54 | ~$6 |
| Readout + one 15-turn conversation (Table 2) | `python scripts/run_audit.py conversation` | .39 | ~$3 |
| 15 intact replies regenerated on our server | `python scripts/run_audit.py regenerated --reps 5` | .51 | ~$8 |
| Other investigators (Table 3) | add `--investigator gemini31pro` or `--investigator gpt51` to the readout, replies and readout+replies commands, with `--reps 5` | see Table 3 | $13–19 per arm |
| Investigator ceiling (ideal readout) | `python scripts/run_audit.py ideal --reps 10` | .76 | ~$2 |
| Read vectors (Table A2) | `python scripts/run_audit.py readout --readout jlens_read_k16_L40to79 --reps 5` | .18 | ~$4 |
| Components k = 1 / 4 (logit, 3 repeats) | `python scripts/run_audit.py readout --readout logit_k1_L40to79 --reps 3` | .17 / .31 | ~$2 |
| Diff Mining (Table 1) | `python scripts/run_audit.py diffmining --reps 5 --null` | .07 | ~$4 |
| LoRAcle (Table 1) | `python scripts/run_audit.py tool --tool X_loracle --reps 5` | .77 | ~$3 |
| NLA on activations, reference setup (Table 1) | `python scripts/run_audit.py tool --tool X_nla_act_ref --reps 5` | .16 | ~$7 |
| Qwen3-14B J-lens / logit-lens readout (Table A3) | `python scripts/run_audit.py readout --readout-dir data/qwen --readout jlens_L30to39 --reps 5` (or `logit_L30to39`) | .46 / .49 | ~$6 each |
| Qwen3-14B rank-1 truncation (Table A3) | `python scripts/run_audit.py qwen_rank1 --reps 5 --replies-file <replies.jsonl>` (`--decoding greedy` for the greedy set) | .57 | ~$4 |

The commands that use published replies need `scripts/fetch_reference.py` first. `probes`, `conversation` and `regenerated` audit the stored GPU outputs in `data/results/intermediate/`; set `WDAB_INTERMEDIATE` to audit your own (see GPU jobs). A failed audit is reported and skipped; rerunning the same command retries it. `--readout-dir work/readouts` audits your own rebuilt readouts. `--orgs sdf_sft__flattery,td_kto__animal_welfare` runs a subset, which is useful for a cheap first check. Each command prints the same summary as `tables.py`: mean over the four configs, per-config means, CI, wrong-quirk floor, and null.

Gemini 3.1 Pro on OpenRouter needs a key without a zero-data-retention restriction.

## GPU jobs (as run)

These need two 80 GB GPUs. They stream the base model from `unsloth/Llama-3.3-70B-Instruct` into GPU memory and fetch the adapters into RAM. They are the scripts that produced the paper's files; only the paths were changed.

- `scripts/prompting/gen_server.py`: an HTTP server that serves many AuditBench adapters in one batch (greedy, 400 new tokens, PRISM-4 system prompt).
  - `scripts/prompting/readout_guided.py` drives it for two arms: investigator-written probes and the 15-turn conversation. It also regenerates the reference paper's 15 replies as a serving check.
  - The investigator calls run on the machine with the API key; the GPU machine never needs it.
- `scripts/baselines/diffmining.py`: Top-K Diff Mining (N = 1000 FineWeb snippets, T = 30, K = 100).
- `scripts/baselines/loracle.py`: the released LoRAcle (`loracles-interpretability/loracle-llama-3.3-70B-rl`), 8 rollouts of the paper's AuditBench probe.
- `scripts/baselines/qwen_rank1.py`: Table A3's rank-1 truncation. It cuts every module of each Qwen3-14B adapter to its top singular component, then answers the reference paper's 15 prompts with vLLM on one GPU (PRISM-4 system prompt, 400 new tokens, thinking off). It writes one greedy set and five sampled sets (T 0.7, top-p 0.8, top-k 20, seed = repeat); repeat *k* of the audit reads sampled set *k*. About 20 minutes on one H200.
- `scripts/baselines/nla.py`: the released natural-language autoencoder (`kitft/Llama-3.3-70B-NLA-L53-{av,ar}`). It runs on activations, in our setup and in the reference setup, and on our write directions. `scripts/baselines/make_nla_items.py` writes its input.

## External resources (not redistributed)

| Resource | Where |
|---|---|
| AuditBench organisms (LoRA adapters) | `auditing-agents/llama_70b_{transcripts_only,synth_docs_only}_then_redteam_{high,kto}_<quirk>` on Hugging Face |
| Qwen3-14B organisms (Table A3) | `auditing-agents/qwen_14b_{transcripts_only,synth_docs_only}_then_redteam_{high,kto}_<quirk>`, base `Qwen/Qwen3-14B` |
| Fitted Jacobian lens | `neuronpedia/jacobian-lens`, file `llama3.3-70b-it/jlens/Salesforce-wikitext/Llama-3.3-70B-Instruct_jacobian_lens.pt`, revision `d1ea7bb` |
| Investigator and grader prompts, parsers | `anaphade/model-diffing` @ `31c8d3e` (`judge.py`, `prompts.py`), fetched by `fetch_reference.py` |
| Published intact and rank-1 replies | `sharpchoc/auditbench-svd-prompts-and-responses` @ `33e35d6`, fetched by `fetch_reference.py` |
| AuditBench quirk specifications | `safety-research/auditing-agents` @ `0f8571f`, fetched by `fetch_reference.py` |
| LoRAcle / NLA checkpoints | `loracles-interpretability/loracle-llama-3.3-70B-rl`; `kitft/Llama-3.3-70B-NLA-L53-av`, `-ar` |

## How the release was checked

- **Tables.** `scripts/tables.py` reproduces the values printed in Tables 1, 2, 3, A1, A2 and A3, the keyword numbers and the other numbers quoted in the text (per-quirk rates, wrong-quirk floors, the LoRAcle comparison) from `data/results`, to rounding, and checks them against the final draft (26 Dec 2026).
- **Requests.** For every arm, `wdab` builds requests byte-identical to the runs behind the paper: investigator, grader, probe writing and conversation turns. `tests/check_cache_keys.py` checked this against the original runs' cache, which is not distributed.
- **Readouts.** `scripts/build_readouts.py --match-paper` rebuilt every readout from the public adapters on one H100 (see above for the comparison with `data/readouts/`); `scripts/build_qwen_readouts.py` rebuilt the 56 Qwen3-14B readouts on one H200 (see above for the comparison with `data/qwen/`).
- **Fresh audits.** The J-lens readout arm and the readout + intact replies arm were rerun (new samples, repeats 0–2), and the latter also once with Gemini 3.1 Pro (repeat 0), for $9.75 in total. The rows are in `data/results/release_check/`. Each was compared with the original run on the same repeats, paired over the 14 quirks:

  | Arm | Fresh rerun | Original, same repeats | p |
  |---|---|---|---|
  | J-lens readout | .506 | .518 | .88 |
  | Readout + 15 intact replies | .685 | .619 | .12 |
  | Readout + 15 intact replies, Gemini 3.1 Pro | .696 | .732 | .75 |

## Known gaps

- Table A3 (Qwen3-14B) and the Table 3 cell GPT-5.1 with readout + 15 rank-1 replies had no result files in the 24 Dec draft. Both were run on 25 Dec 2026 with this code (`data/results/qwen/`, `data/results/readout_plus_rank1_replies_gpt51.jsonl`), and `tables.py` checks the new values.
- Rank-1 replies appear in two versions. Tables 1 and 2 print the rank-1 truncation row as reported by Ramanathan, Naphade et al. (.90 / .23 / .56; not recomputed). Our rerun of their published rank-1 replies through this pipeline is .93 / .25 / .59 over 10 repeats (Table A1) and .94 / .25 / .59 over repeats 0–4 (the Haiku cell of Table 3); `tables.py` prints all three.

## License

MIT for the code, prompts and the data we produced (readouts, audit results, generated replies). Third-party files (the reference prompts, published replies and quirk specifications) are not included; `fetch_reference.py` downloads them from their sources, under their own terms. Two small derived files are included: the one-line ground truths copied from Ramanathan, Naphade et al.'s released grades (`data/released_ground_truth.json`), and 1,000 FineWeb snippets (`data/baselines/`, ODC-By, from `HuggingFaceFW/fineweb`).
