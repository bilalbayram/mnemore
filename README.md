# Mnemore

**Remember more. Load less.**

[![Verify research artifacts](https://github.com/bilalbayram/mnemore/actions/workflows/verify.yml/badge.svg)](https://github.com/bilalbayram/mnemore/actions/workflows/verify.yml) [![License MIT + No Claude](https://img.shields.io/badge/license-MIT_%2B_No_Claude-147c68)](LICENSE)

[Research report](docs/report.md) · [Türkçe rapor](docs/translations/report.tr.md) · [Methodology](docs/methodology.md) · [All 252 answers](results/v1.0.0/processed/answers.csv) · [Colab notebooks](notebooks/)

Mnemore searches a codebase for the lines that matter to a question. It brings along surrounding code and follows selected references to definitions in other files. The model reads those excerpts, while the search runs locally over the full source sample.

## What we found

**Qwen3-4B saw about 1% of the sampled code per question on average and answered 29 of 36 questions correctly.** The same model got 27 right with the full context. We tested one 131,072-token sample each from Django, pytest and Rich. The two-answer gap is too small to establish a general advantage.

![Exact matches out of 36. Mnemore 29, full context 27, matched BM25 22, six-line BM25 13, no source 8, source tail 7, Hybrid CLS-v2 before fallback 6.](results/v1.0.0/charts/accuracy.svg)

Peak PyTorch GPU allocation was 8.17 GiB for Mnemore and 18.04 GiB for full context on an NVIDIA L4. Full context also used host memory for 20 of 36 KV cache layers. Mnemore retains the source and a searchable index, so its memory use grows with the repository.

[Explore the interactive chart](https://github.com/bilalbayram/mnemore/releases/download/v1.1.0/comparison.html) by downloading the file and opening it locally. [Inspect the paired results](results/v1.0.0/processed/results.json) to see where each method succeeded.

## How retrieval works

```mermaid
flowchart LR
    A[Source files] --> B[Line and symbol index]
    B --> C[Rank matching lines]
    Q[Question] --> C
    C --> D[Add nearby code and definitions]
    D --> E[Fit the token budget]
    E --> F[Model answers the question]
    Q --> F
```

For example, a question about an exception's superclass can require both the line that raises the exception and a class declaration in another file. [Question R11](docs/report.md#inspect-a-success-and-a-failure) shows why even finding both lines can still lead to a wrong answer.

## Verify the published run

```sh
git clone https://github.com/bilalbayram/mnemore.git
cd mnemore
make verify
```

The checks run offline using the Python standard library. They validate the recorded answers, regenerate the report files, check both notebooks against their sources and run the offline tests. With Python 3.11 and no Make, use `python3 -B -m scripts.verify` for the artifact checks.

## Try a question locally

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
make prepare
.venv/bin/python -m scripts.inspect_evidence django "What is ASGIRequest.body_receive_timeout?" --links
```

This downloads pinned source snapshots and a tokenizer. The command displays the passages and their GitHub links without downloading model weights. Run `make test` for the complete local suite.

## Replay on Colab

Use a dedicated GPU session for each notebook. Both can spend compute credits and request disconnection on completion.

1. [Benchmark and GPU-only full context](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb)
2. [CPU-backed full context and matched-budget BM25](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb)

## Repository guide

| Location | Contents |
| --- | --- |
| [src/mnemore](src/mnemore/) | Source memory, retrieval and prefix cache |
| [experiments](experiments/) | Corpus construction, scoring inputs and model runs |
| [datasets](datasets/) | Questions, answer keys, hashes and pinned evidence lines |
| [results/v1.0.0](results/v1.0.0/) | Original raw measurements, processed answers and charts |
| [scripts](scripts/) | Preparation, verification, notebook generation and reporting |
| [tests](tests/) | Offline checks, retrieval limits and model cache tests |
| [docs](docs/) | English and Turkish reports and methodology |

## Research roadmap

- Evaluate the same retrieval rules on larger, held-out repositories.
- Test questions without explicit symbol names and trace cross-file dependencies.
- Measure how quickly edits and deletions change the retrieved evidence.

## License

Mnemore uses the [MIT + No Claude License (MITNC-1.0)](LICENSE). Section 2 defines the excluded parties and uses.

The [original experiment](https://github.com/bilalbayram/mnemore/releases/tag/v1.0.0) remains available. See [Symbolia's license and notice](HYBRID-CLS-LICENSE.txt) for the Hybrid CLS-v2 reference and applicable upstream terms.
