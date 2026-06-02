# Robust Text Watermarking Reproduction

This repository is a small-scale research reproduction of **Provable Robust
Watermarking for AI-Generated Text** by Zhao, Ananth, Li and Wang (ICLR 2024).

The project focuses on the paper's **Unigram-Watermark** method: a fixed
green-list watermarking scheme for language model generation.  The goal is not
to reproduce every large-model experiment from the paper, but to validate the
core statistical behavior in a constrained GPU setting.

## What I Reproduced

- Implemented generation with fixed green-list logit bias.
- Implemented watermark detection with z-score hypothesis testing.
- Ran a GPT-2 based watermarked vs. unwatermarked comparison.
- Evaluated robustness under random token deletion attacks.
- Re-plotted the detection and robustness results from local experiment logs.

## Paper

```bibtex
@inproceedings{zhao2024provable,
  title     = {Provable Robust Watermarking for AI-Generated Text},
  author    = {Zhao, Xuandong and Ananth, Prabhanjan and Li, Lei and Wang, Yu-Xiang},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year      = {2024}
}
```

## Method Summary

Unigram-Watermark fixes a secret partition of the vocabulary into green-list
and red-list tokens. During generation, green-list token logits are increased:

```text
l_hat_t[v] = l_t[v] + delta * 1(v in G)
```

Detection counts how many generated tokens fall into the green list and
computes a z-score:

```text
z_y = (|y|_G - gamma * n) / sqrt(n * gamma * (1 - gamma))
```

A text is classified as watermarked when `z_y > tau`.

## Repository Layout

```text
.
├── src/
│   ├── gptwm.py                       # watermark logits warper and detector
│   ├── run_generate.py                # watermarked / unwatermarked generation
│   ├── run_detect.py                  # z-score detection
│   ├── evaluate_results.py            # metric summary and distribution plot
│   └── make_token_deletion_attack.py  # random token deletion attack
├── data/
│   └── example_prompts.jsonl          # small public demo prompts
├── results/
│   ├── main_gpt2_100_len200_summary.*
│   └── delete_attack_summary.*
├── figures/
│   ├── main_gpt2_100_len200_z_distribution.png
│   ├── main_gpt2_100_len200_z_boxplot.png
│   ├── main_gpt2_100_len200_metrics_bar.png
│   ├── delete_attack_trend.png
│   ├── delete_attack_z_boxplot.png
│   └── delete_attack_mean_tpr_dual.png
├── ENGINEERING.md
├── NOTICE.md
├── requirements.txt
└── LICENSE
```

## Environment

The experiments were run on a remote NVIDIA RTX 4090 GPU with CUDA-enabled
PyTorch.  The published repository only requires standard Python dependencies
to rerun the small demo.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Demo

Generate a small watermarked sample:

```bash
python src/run_generate.py \
  --model_name gpt2 \
  --prompt_file data/example_prompts.jsonl \
  --output_dir outputs \
  --num_test 10 \
  --max_new_tokens 120 \
  --fraction 0.5 \
  --strength 2.0 \
  --wm_key 0 \
  --top_k 0 \
  --top_p 0.9 \
  --seed 20240601
```

Generate a matching unwatermarked sample by setting `--strength 0.0`, then run
detection:

```bash
python src/run_detect.py \
  --model_name gpt2 \
  --input_file outputs/gpt2_strength_2.0_frac_0.5_len_120_num_10.jsonl \
  --fraction 0.5 \
  --strength 2.0 \
  --threshold 6.0 \
  --wm_key 0 \
  --test_min_tokens 50
```

## Reproduction Results

Main GPT-2 experiment:

| Setting | Samples | Mean z-score | Detection result |
| --- | ---: | ---: | --- |
| Watermarked | 79 | 8.34 | TPR = 96.2% |
| Unwatermarked | 80 | -3.12 | FPR = 0.0% |

Additional metrics:

| Threshold | F1 | AUC |
| ---: | ---: | ---: |
| 6.0 | 0.9806 | 1.0000 |

![z-score distribution](figures/main_gpt2_100_len200_z_distribution.png)

Random token deletion robustness:

| Deletion ratio | Samples | Mean z-score | TPR@6 |
| ---: | ---: | ---: | ---: |
| 0% | 85 | 8.04 | 89.4% |
| 10% | 84 | 7.66 | 88.1% |
| 20% | 84 | 7.17 | 88.1% |
| 30% | 79 | 6.95 | 81.0% |

![deletion attack trend](figures/delete_attack_trend.png)

## Interpretation

The small-scale reproduction supports the main intuition of the paper:

- watermarked text has a clear positive shift in z-score;
- unwatermarked text stays far below the detection threshold;
- random token deletion weakens the signal but does not immediately erase it.

The experiment is intentionally modest. It should be read as a verification of
the method's statistical mechanism, not as a full replication of all ICLR 2024
experiments.

## Limitations

- The main run uses GPT-2, not GPT2-XL, OPT or LLaMA.
- The robustness test covers random token deletion only.
- Full paraphrase, translation, human evaluation and perplexity evaluation are
  left for future work.
- Raw generated text is not committed; only summaries and plots are included.

## Attribution

The watermark implementation is adapted from the official
[`XuandongZhao/Unigram-Watermark`](https://github.com/XuandongZhao/Unigram-Watermark)
repository under the MIT License.  See `NOTICE.md` for details.
