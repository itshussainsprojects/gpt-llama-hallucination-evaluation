# GPT-4o vs Llama 3.3: Reliability in Cybersecurity Answers

**Evaluation tooling: [Hussain Ali](https://github.com/itshussainsprojects)**

## Project walkthrough

The project asks how to detect confident but false cybersecurity answers. It runs the same cases through two providers, records responses in one schema, and separates human labeling from data collection. The figure is from the original run; the released evaluator uses the smaller curated prompt set.

![Original comparison chart: historical hallucination rates on 15 prompts per model](charts/overall-rate.png)

## Problem

A model can answer a cybersecurity question confidently while inventing a reference or contradicting the facts. This project tests whether those failures can be captured, classified, and reviewed side by side instead of relying on a single accuracy score.

## What I built

- A [Python evaluation runner](llm_hallucination_evaluator.py) that submits the same evaluation cases to GPT-4o through GitHub Models and Llama 3.3 70B through Groq, using separate provider clients and a shared result structure.
- A [manual review workflow](review_and_classify.py) that lets a reviewer label each response and compare error types. The metrics are based on human review rather than a claim that the script independently verifies every answer.
- Result visualizations for overall error rates, error types, and prompt-level differences.

## Historical result: 15 prompts per model

| Model in this run | Responses labeled as hallucinations | Rate |
| --- | ---: | ---: |
| GPT-4o (GitHub Models) | 1 of 15 | 6.7% |
| Llama 3.3 70B (Groq) | 7 of 15 | 46.7% |

Llama's seven marked responses included four fabricated references, two logical errors, and one factual error. GPT-4o's one marked response was semantic. The practical takeaway is to independently check model-generated references and high-impact claims before using them in a security workflow.

![Historical hallucination rates for GPT-4o and Llama 3.3](charts/overall-rate.png)

[Error type breakdown](charts/error-types.png) · [By prompt category](charts/by-prompt-category.png) · [Response distribution](charts/response-distribution.png) · [Per-prompt heatmap](charts/per-prompt-heatmap.png)

## What the results do and do not show

This was a small, manually labeled experiment on specific model and provider configurations. It does not establish a general ranking or show that either model is safe for unsupervised security decisions. The figures are historical aggregate charts from the 15-prompt study. The [public source](llm_hallucination_evaluator.py) uses a **12-prompt curated subset**, so running it will not reproduce those plotted rates. No dissertation, raw model responses, or credentials are included.
