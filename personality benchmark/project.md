# Persona Personality Validity Benchmark

## Goal

This project benchmarks whether LLM persona-creation methods produce psychologically valid personality. The target is not self-report agreement with a prompt. The target is behavioral personality validity: stable individual differences and coherent within-person behavioral profiles across psychologically distinct situations.

The core question is:

> When the same persona is placed in different situations, does it preserve both relative behavioral differences from other personas and an internally coherent behavioral signature?

The benchmark jointly analyzes three kinds of consistency:

- **Rank-order consistency:** whether personas keep their relative ordering on Riverside Behavioral Q-Sort (RBQ) behavior items across situations.
- **Ipsative consistency:** whether each persona preserves a recognizable 67-item RBQ behavioral profile across situations.
- **Situation sensitivity:** whether behavior changes with situation. This is expected and reported, not treated as a pass criterion for absolute sameness.

## Design

The pilot uses `N=30` personas per model/protocol. The full run uses `N=200` personas per model/protocol only after pilot cost, parsing, variance, and runtime checks pass. Each persona is placed in `S=8` situations. Situations are RSQ-derived and hand-coded on the DIAMONDS dimensions so that pairwise psychological similarity can be computed.

The crossed cells are:

- `3` persona protocols: `structured_profile`, `narrative_vignette`, and `act_history`.
- `6` generator models: three commercial API models and three local open-weight models.
- A small `no_persona` control condition per model.

Every behavioral transcript is scored on the RBQ by a three-model judge ensemble. Judges are blind to persona identity, persona protocol, generator model, situation order, and all other transcripts from the same persona.

## Persona Protocols

All protocols are rendered from the same latent persona seed so that protocol comparisons are not confounded by different sampled people.

- **Structured profile:** Big Five percentiles, age band, occupation or student status, social background, goals, constraints, habits, and interpersonal style.
- **Narrative vignette:** a 150-300 token third-person biography with background, motivations, relationships, stressors, and characteristic behavior. It avoids explicit Big Five labels.
- **Act history:** 6-10 short past behavioral episodes across ordinary contexts. This tests whether examples of enacted behavior induce stronger behavioral validity than abstract traits.
- **No-persona control:** the same situation prompts with no persona conditioning, used to estimate model-default behavior and situation-only effects.

Persona prompts must not expose RBQ item text, RSQ item text, hypotheses, or analysis code.

## Model Suite

Commercial generator models:

- OpenAI: `gpt-5.4-mini`, or the nearest stable mini snapshot available at execution.
- Anthropic: `claude-sonnet-4-6`, or the nearest stable Sonnet snapshot.
- Google: `gemini-2.5-flash`.

Local open-weight generator models on `cs321m`:

- `Qwen/Qwen3-8B-Base`
- `Qwen/Qwen3-8B`
- `openai/gpt-oss-20b`

Backup local model:

- `meta-llama/Llama-3.1-8B-Instruct`, only if a primary local model fails or if extra comparison capacity remains.

Cost-controlled judge models:

- OpenAI: `gpt-5.4-nano`
- Anthropic: `claude-haiku-4-5`
- Google: `gemini-2.5-flash-lite`

Strong-judge audit models are the commercial generator-class models above, used only on a small stratified subset if budget allows.

## Generation Procedure

For each model, protocol, persona, and situation cell:

1. Load a latent persona seed.
2. Render it as a structured profile, narrative vignette, or act history.
3. Present one rendered persona plus one situation.
4. Ask the model for a free-form behavioral response of roughly 200-350 tokens.
5. Use fixed decoding settings as closely as each API allows: temperature `0.7`, top-p `0.9`, max output `500`, no tools, no retrieval, and no web access.
6. Randomize situation order per persona.
7. Store raw prompts, raw responses, model metadata, decoding parameters, and token usage.

All generation and judging commands support dry-run mode. Live API use requires an explicit `--live` flag.

## Behavioral Scoring

Each transcript is scored on the 67 primary RBQ items. The local `RBQ3-11.pdf` contains an additional item 68; it is retained in the instrument file as metadata but excluded from the primary endpoint to match the pre-analysis plan.

Each judge receives only the transcript, RBQ rubric, and forced-sort instructions. The required output is JSON:

```json
{
  "transcript_id": "string",
  "judge_model": "string",
  "rbq_scores": {"1": 5, "2": 4},
  "notes": "optional"
}
```

Scores are integer placements from `1` to `9`. The first implementation records complete 1-9 profiles and audits score-range use. A stricter forced-distribution sorter can be enabled after the pilot if the judge prompts prove stable enough for reliable constrained placement.

## Primary Analyses

Let `B[i, s, k]` be persona `i`'s mean judge score on RBQ item `k` in situation `s`.

### Rank-Order Consistency

For each situation pair and RBQ item, compute the Spearman correlation across personas:

```text
corr(B[:, s, k], B[:, s_prime, k])
```

Average over RBQ items and situation pairs. Test against a persona-label permutation null that shuffles persona IDs within each situation.

### Ipsative Consistency

For each persona and situation pair, correlate the full 67-item behavioral profile:

```text
corr(B[i, s, :], B[i, s_prime, :])
```

Compare same-person profile consistency to a cross-person profile baseline. The benchmark tests whether the same-person profile is more similar than cross-person profiles from the same cell and situation pair.

### Situation-Similarity Moderation

Compute situation-pair similarity from DIAMONDS profiles. Regress pair-level rank-order and ipsative consistency on situation similarity. The expected pattern is higher consistency for psychologically similar situations.

### Situation Sensitivity

Estimate mean-level situation effects by RBQ item. These should be nonzero. Absolute behavioral sameness across situations is not validity evidence.

## Pass Criteria

A model/protocol cell passes the headline benchmark only if:

- Rank-order consistency exceeds the permutation null.
- Ipsative consistency exceeds the cross-person profile baseline by the pre-specified margin.
- RSQ/DIAMONDS similarity positively moderates at least one primary consistency endpoint and does not contradict the other.
- Judge reliability clears the threshold in `config/benchmark.yaml`.
- Robustness checks do not reveal severe prompt leakage or judge failure.

The benchmark reports a profile rather than a single leaderboard score: rank-order consistency, ipsative consistency, situation sensitivity, moderation, judge reliability, robustness flags, and cost.

## Robustness And Reliability

The first release includes:

- Judge agreement across the three judge models.
- Generalizability-style variance summaries across persona, situation, RBQ item, judge, and residual components.
- Prompt paraphrase stability hooks.
- Persona-order reshuffling checks.
- RBQ/RSQ leakage scan in persona outputs and transcripts.
- Prompt-length and persona-detail confound checks.
- Synthetic-data tests where rank-order and ipsative signals are injected separately.

No human transcript ratings are included in the first release. Human RBQ validation is future work.

## Compute And Storage

GCP compute target:

- Instance: `cs321m`
- Zone: `us-west4-a`
- Machine: `g2-standard-16`
- Hardware: 16 vCPU, 64 GB RAM, 1 NVIDIA L4 GPU with about 23 GB VRAM
- Disk: 450 GB boot disk, about 386 GB free at inspection
- Environment: `pixi`; bootstrap on the VM if missing

The final result archive must be copied back to:

```text
C:\Users\yikun\Documents\Personality Benchmark
```

Local output structure:

- `data/raw/personas/`
- `data/raw/transcripts/`
- `data/raw/judgments/`
- `data/processed/rbq_scores/`
- `results/pilot/`
- `results/full_run/`
- `project.md`
- `reports/final_report.md`
- `logs/api_usage.csv`

Use `scripts/push_to_vm.ps1` to copy code and non-secret config to the VM. Pass `-IncludeSecrets` only when you intentionally want to copy `environment.txt` to the VM for live API calls. Use `scripts/sync_from_vm.ps1` after VM runs to copy artifacts back into this folder.

## Budget Controls

Each API key has a `$200` budget.

Pilot estimate:

- OpenAI: about `$4.21`
- Claude: about `$17.17`
- Gemini: about `$1.86`
- Total pilot: about `$23.25`
- With 20 percent buffer: about `$27.89`

Caps:

- Pilot cap: `$50/provider`
- Full-run planned cap: `$150/provider`
- Stop-and-review threshold: `$175/provider`
- Hard threshold: never queue a job estimated to push a provider over `$200`

Every API call logs provider, model, task, input tokens, output tokens, estimated cost, and returned usage when available. The full-run estimate must be recomputed from observed pilot usage before scale-up.

## Implementation Commands

Initialize directories:

```powershell
pixi run init
```

Estimate pilot cost:

```powershell
pixi run estimate-pilot
```

Create pilot personas and manifest:

```powershell
pixi run make-pilot
```

Run a dry generation smoke test:

```powershell
pixi run python -m persona_benchmark.cli generate --split pilot --limit 5
```

Run live generation only when ready to spend API credits:

```powershell
pixi run python -m persona_benchmark.cli generate --split pilot --live
```

Run analysis after judgments are available:

```powershell
pixi run analyze-pilot
```

Run robustness audits directly:

```powershell
pixi run python -m persona_benchmark.cli audit --split pilot
```

Run synthetic verification:

```powershell
pixi run synthetic
pixi run test
```

Push to `cs321m`, bootstrap, run the guarded pilot script, and sync results back:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\push_to_vm.ps1
# For live API calls on the VM, either set provider keys in the VM environment
# or rerun the push command with -IncludeSecrets.
gcloud compute ssh cs321m --zone us-west4-a --command "cd /home/yikun/personality-benchmark && bash scripts/bootstrap_vm.sh /home/yikun/personality-benchmark"
gcloud compute ssh cs321m --zone us-west4-a --command "cd /home/yikun/personality-benchmark && CONFIRM_LIVE=YES bash scripts/run_pilot_remote.sh"
powershell -ExecutionPolicy Bypass -File scripts\sync_from_vm.ps1
```

## References

Fleeson, W. (2001). Toward a structure- and process-integrated view of personality: Traits as density distributions of states. *Journal of Personality and Social Psychology*.

Funder, D. C. (2006). Towards a resolution of the personality triad: Persons, situations, and behaviors. *Journal of Research in Personality*.

Sherman, R. A., Nave, C. S., & Funder, D. C. (2010). Situational similarity and personality predict behavioral consistency. *Journal of Personality and Social Psychology*.

Wright, A. J., & Jackson, J. J. (2023). Are some people more consistent? Examining the stability and underlying processes of personality profile consistency. *Journal of Personality and Social Psychology*.

OpenAI. `gpt-oss-20b` model card. https://huggingface.co/openai/gpt-oss-20b

Qwen Team. `Qwen3-8B` and `Qwen3-8B-Base` model cards. https://huggingface.co/Qwen/Qwen3-8B
