# Engineering Notes

This document records how the reproduction project is organized and what was
kept or removed for a public research-style GitHub repository.

## Goal

Package a small but verifiable reproduction of Unigram-Watermark as a research
attempt:

1. explain the target paper and method;
2. keep runnable code for generation, detection, evaluation and deletion attack;
3. publish compact result summaries and figures;
4. avoid course-specific materials, remote server details, credentials and bulky
   raw generated text.

## Scope

The project reproduces two observable claims:

1. **Detectability**: watermarked GPT-2 outputs have significantly higher
   z-scores than unwatermarked outputs.
2. **Deletion robustness trend**: random token deletion lowers the z-score and
   TPR, but the watermark signal remains detectable for many samples.

The project does not claim to be a full paper replication. The original paper
uses larger models and broader attack settings.

## Code Path

The core scripts are under `src/`:

- `gptwm.py`: fixed green-list logits warper and detector.
- `run_generate.py`: generate watermarked or unwatermarked completions.
- `run_detect.py`: compute z-scores and binary predictions.
- `evaluate_results.py`: summarize TPR/FPR/F1/AUC and plot distributions.
- `make_token_deletion_attack.py`: apply random token deletion to generated
  text before re-running detection.

The scripts are intentionally simple command-line programs rather than a large
framework. This makes the reproduction easier to audit.

## Reproduction Configuration

Main configuration:

| Item | Value |
| --- | --- |
| Model | GPT-2 |
| Number of prompts | 100 |
| Max new tokens | 200 |
| Green-list fraction `gamma` | 0.5 |
| Watermark strength `delta` | 2.0 |
| Detector threshold `tau` | 6.0 |
| Random seed | 20240601 |

Deletion attack configuration:

| Attack | Ratios |
| --- | --- |
| Random token deletion | 10%, 20%, 30% |

## Result Artifacts

The repository keeps:

- `results/main_gpt2_100_len200_summary.json`
- `results/main_gpt2_100_len200_summary.csv`
- `results/delete_attack_summary.json`
- `results/delete_attack_summary.csv`
- six PNG figures under `figures/`

The repository does not keep:

- full generated JSONL outputs;
- remote logs and process ids;
- private infrastructure details or credentials;
- presentation PDFs/PPTX;
- course report files.

## Public Repository Hygiene

Before publishing, the following checks should pass:

```bash
python -m py_compile src/*.py
git status --short
git grep -n "PRIVATE_HOST\\|PRIVATE_TOKEN\\|SECRET" -- .
```

The last command is only a placeholder. Before publishing, replace it with
project-specific private patterns if needed.

## Future Work

Reasonable extensions:

1. run the same scripts on OPT or LLaMA-family models;
2. add perplexity or semantic similarity evaluation;
3. add paraphrase and translation attacks;
4. compare Unigram-Watermark with a context-dependent KGW baseline;
5. publish a reproducible notebook for result visualization.
