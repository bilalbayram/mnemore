# Mnemore · 128K code retrieval study

[**Türkçe rapor**](translations/report.tr.md) · [All 252 answers](../results/v1.0.0/processed/answers.csv) · [Questions and reference lines](../datasets/questions.tsv) · [Source links](../datasets/manifest.json) · [Verify offline](#verify-the-recorded-results)

## Abstract

**Qwen3-4B saw about 1% of the sampled code per question on average and answered 29 of 36 questions correctly.** We built a tool that searches the full code sample locally and selects passages for the model. For example, when a line calls a function, the tool can also show the model how that function is defined in another file.

We sampled 131,072 tokens each from Django, pytest and Rich. The same model answered 27 questions correctly with the entire sample. Keyword search over individual lines scored 22 under the same length limit as our tool. Selecting passages reduced peak GPU memory allocation from 18.04 GiB to 8.17 GiB. This small study cannot establish whether the two-answer advantage over full context would hold on other projects.

## What we measured

We compared seven ways to provide code to [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). Each project contributed 12 hand-written questions with short, source-checkable answers. We used pinned snapshots of [Django 5.2.8](https://github.com/django/django/tree/47fe39af56ecd0ad73b9c7562511015e96b91b80), [pytest 8.4.2](https://github.com/pytest-dev/pytest/tree/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae) and [Rich 14.2.0](https://github.com/Textualize/rich/tree/494f83c923ca54ecc943bf5e60c0004e65fbb54e). All methods used the same question suffix and greedy decoding with a 24-token output limit. Scoring trims surrounding whitespace and then checks the entire answer, including case and punctuation.

| Method | Django | pytest | Rich | Exact matches | Mean context tokens | Peak GPU allocation |
|:---|---:|---:|---:|---:|---:|---:|
| Code neighborhoods and definitions | 12 | 10 | 7 | **29/36** | 1,290 | 8.17 GiB |
| Full context with CPU-backed KV | 10 | 9 | 8 | **27/36** | 131,075 | 18.04 GiB |
| BM25 lines, matched budget | 9 | 6 | 7 | 22/36 | 1,285 | 8.16 GiB |
| BM25, up to six lines | 6 | 4 | 3 | 13/36 | 66 | 7.57 GiB |
| No source | 4 | 2 | 2 | 8/36 | 3 | 7.53 GiB |
| Source tail | 3 | 1 | 3 | 7/36 | 1,536 | 8.19 GiB |
| Hybrid CLS-v2, before fallback | 3 | 1 | 2 | 6/36 | 1,256 | 14.66 GiB |

**Where the methods differed.** The neighborhood and full-context methods both answered 24 questions correctly. Only the neighborhood method got five right, only full context got three right, and both missed four.

**The budget matters.** Removing the six-line limit raised BM25 from 13 to 22. We added this control after the initial comparison. It uses the same ranking and caps each answer's source context at the number of tokens selected by the neighborhood method for that question. The neighborhood method won eight head-to-head cases and lost one. The matched BM25 method did better on questions linking two files, with 7/9 against 6/9.

**The hardware matters.** The full KV cache and model exceeded the memory available on the Colab NVIDIA L4. We retained those failures in [the first run](../results/v1.0.0/raw/gpu.json). The [supplementary run](../results/v1.0.0/raw/extra.json) kept all 131,075 positions in each of 36 layers, with 16 layers of KV on the GPU and 20 in host memory. The table includes the model and shows peak live PyTorch GPU allocations. It excludes host memory. CPU transfers affected the full-context median query time of 8.53 seconds. Neighborhood retrieval took 0.44 seconds per query at the median, including search, after an average 0.21 seconds of index preparation per project.

**The CLS result needs context.** [Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/787f30969e7eaf6cddecbc3ec7710160b126ec58) reported `CAPACITY_EXCEEDED` on every question. We scored its standalone output without invoking an external fallback. The run used a 32 MiB register budget, 1,024-token chunks and up to 1,536 episodic tokens. The retrieval methods keep source text and search it after seeing the question. Their storage and search costs grow with the input.

## Inspect a success and a failure

- **D06** asks how many bytes Django reads initially when inspecting an image. The [source sets the chunk size to 1024](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/core/files/images.py#L58). Neighborhood retrieval answered `1024`, while full context answered `64`.
- **R11** asks for the direct superclass of the exception raised by Rich when the alternate screen is inactive. Retrieval found both the [raise site](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/console.py#L1828) and the [class declaration](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/errors.py#L33). The model still returned `NoAltScreen` instead of `ConsoleError`.

Neighborhood retrieval included every designated evidence line on 26 questions and answered 24 of those correctly. It also answered five of the remaining ten correctly. Useful evidence may appear in other places, and the model may know public code from training.

## Reproduce the experiment

### Verify the recorded results

The verifier uses Python 3.11's standard library. It checks the two archives against their recorded SHA-256 digests, recalculates exact matches, compares source ranges, verifies the code embedded in both notebooks, and rebuilds the CSV, JSON and chart in a temporary directory. This step requires no network, GPU or model download.

```sh
git clone https://github.com/bilalbayram/mnemore.git
cd mnemore
make verify
```

For individual predictions, read [answers.csv](../results/v1.0.0/processed/answers.csv). For per-question latency, evidence hits, paired comparisons and build costs, see [results.json](../results/v1.0.0/processed/results.json). Download [comparison.html](https://github.com/bilalbayram/mnemore/releases/download/v1.1.0/comparison.html) and open it locally to filter the chart by project or question type.

### Inspect retrieval locally

The setup script checks out the three projects under `.cache/repos/`, places the pinned Hybrid CLS-v2 repository in `.cache/upstream/`, and fetches the tokenizer. It does not download the 4B model weights. The tests use a small randomly initialized model for functional checks.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
make prepare
make test
.venv/bin/python -m scripts.inspect_evidence django "What is the default body_receive_timeout for ASGIRequest?" --links
```

[Corpus construction](../experiments/corpus.py) sorts eligible Python paths by the SHA-256 of the relative path, removes empty and duplicate contents, includes file labels, and truncates the final file as needed. The 131,072 tokens include those labels. The prompt adds three opening tokens plus the question suffix. The samples contain parts of 98, 35 and 43 files respectively.

[The retriever](../src/mnemore/retrieval.py) scores lexical matches in the line, enclosing scopes and path. It expands high-ranked hits into nearby lines and follows a limited set of uniquely named definitions across files. It uses the question text only. On the [local memory probe](../results/v1.0.0/raw/profile.json), the source snapshots occupied 614,072–633,486 bytes and the index plus source retained 16.7–18.8 MiB of additional traced Python allocations. The probe excludes the tokenizer, model and native allocations.

### Run generation in Colab

Use a fresh, dedicated GPU runtime for each notebook. Both notebooks fetch the pinned dependencies, model and repositories, execute the Hybrid CLS benchmark helpers and request runtime disconnection on completion. They can consume paid Colab compute. The three evaluated projects are read as text.

1. [Open the original comparison in Colab](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb) for the five short-context arms and the original GPU-only full-context attempt.
2. [Open the supplementary comparison in Colab](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb) for matched-budget BM25 and full context with a CPU-backed cache.

The supplementary run used Colab MCP to execute [experiments/full_context.py](../experiments/full_context.py). The notebook packages the same computation. The local requirements target CPU checks. The recorded GPU runs used Colab's PyTorch 2.14.1+cu130, Transformers 4.57.3 and bfloat16. Read [the detailed run notes in Turkish](translations/methodology.tr.md) for timeouts and archive extraction. The offline verifier checks this particular recorded run, including the three original GPU-only out-of-memory results.

## Scope and attribution

These questions were selected after inspecting the source samples. The experiment covers 15 direct lookups, 12 behavior questions and 9 questions spanning two files. It does not establish performance on held-out repositories, patch generation, changing code or long-term memory. Allowing one pair of outer quotes changes the full-context score to 28 and matched-budget BM25 to 23. The neighborhood score remains 29.

Mnemore is licensed under [MIT + No Claude (MITNC-1.0)](../LICENSE). We used Symbolia's [Hybrid CLS-v2 benchmark helpers](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/787f30969e7eaf6cddecbc3ec7710160b126ec58/benchmarks/bench_generative_suite.py) for framing and generation. The [upstream copyright notice and full license](../HYBRID-CLS-LICENSE.txt), including Section 2, accompany this release and apply to upstream and derived material. The repositories and model weights are fetched separately from their original sources.
