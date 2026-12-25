# Mnemore · 128K code retrieval study

[**Türkçe rapor**](translations/report.tr.md) · [All 252 answers](../results/v1.0.0/processed/answers.csv) · [Questions and reference lines](../datasets/questions.tsv) · [Source links](../datasets/manifest.json) · [Verify offline](#verify-the-recorded-results)

## Abstract

We tested whether a language model could answer questions about a 131,072-token Python sample using only short excerpts. Mnemore keeps the sample locally and indexes nonblank lines, enclosing functions and classes, file paths and named definitions. For each question it ranks lines by shared words, giving rare matches more weight. It adds surrounding code and follows selected names to their unique definitions in other files. It follows these references only once and fits up to ten labeled passages into 1,533 tokens. Three chat tokens bring the context limit to 1,536 before the question.

We wrote 12 questions each for Django, pytest and Rich after inspecting the samples. **Qwen3-4B produced 29 exact matches in 36 attempts with Mnemore**, using an average of 1,290 context tokens. It scored 27 with full context and 22 with BM25 under matched token budgets. Peak PyTorch GPU allocation was 8.17 GiB with Mnemore and 18.04 GiB with full context, which also used host memory. The two-answer difference cannot establish a general advantage on unseen projects.

## How a question selects code

[Question D10](../datasets/questions.tsv#L11) asks how long `middle` can be when Django’s `Urlizer.handle_word` tests a simple URL pattern. The question never mentions `MAX_URL_LENGTH`.

![Django D10. Two highlighted files contain a length check and the constant it uses. Ten selected passages total 1,250 tokens. The model answers 2048.](../results/v1.0.0/charts/d10.svg)

The [ranking function](../src/mnemore/retrieval.py) finds [the comparison on line 356](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/html.py#L356) in a passage spanning lines 353–370 of `html.py`. That passage contains the name `MAX_URL_LENGTH`. The index points to [its single definition on line 40](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/http.py#L40), so the retriever includes lines 39–52 of `http.py`.

Those are two of the [ten recorded passages](../results/v1.0.0/raw/local.json). Together the ten use 1,250 tokens, or 1,253 with the chat prefix. Qwen answered `2048` with Mnemore and matched BM25, and `500` with full context. [Replay D10 locally](#inspect-retrieval-locally).

## What we measured

We compared seven ways to provide code to [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). Each project contributed 12 hand-written questions with short, source-checkable answers. We used pinned snapshots of [Django 5.2.8](https://github.com/django/django/tree/47fe39af56ecd0ad73b9c7562511015e96b91b80), [pytest 8.4.2](https://github.com/pytest-dev/pytest/tree/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae) and [Rich 14.2.0](https://github.com/Textualize/rich/tree/494f83c923ca54ecc943bf5e60c0004e65fbb54e). All methods used the same question suffix and greedy decoding with a 24-token output limit. Scoring trims surrounding whitespace and then checks the entire answer, including case and punctuation.

| Method | Django | pytest | Rich | Exact matches | Mean context tokens | Peak GPU allocation |
|:---|---:|---:|---:|---:|---:|---:|
| Mnemore | 12 | 10 | 7 | **29/36** | 1,290 | 8.17 GiB |
| Full context with CPU-backed KV | 10 | 9 | 8 | **27/36** | 131,075 | 18.04 GiB |
| BM25 lines, matched budget | 9 | 6 | 7 | 22/36 | 1,285 | 8.16 GiB |
| BM25, up to six lines | 6 | 4 | 3 | 13/36 | 66 | 7.57 GiB |
| No source | 4 | 2 | 2 | 8/36 | 3 | 7.53 GiB |
| Source tail | 3 | 1 | 3 | 7/36 | 1,536 | 8.19 GiB |
| Hybrid CLS-v2, before fallback | 3 | 1 | 2 | 6/36 | 1,256 | 14.66 GiB |

### Where did the answers differ?

On 24 questions, Qwen answered correctly with both Mnemore and full context. Five more were correct only with Mnemore, three only with full context, and four with neither. The columns below correspond to question numbers within each project.

![Mnemore alone got D06, D10, P01, P07 and R04 right. Full context alone got P11, R06 and R09 right. Both missed P10, R02, R10 and R11.](../results/v1.0.0/charts/paired.svg)

**The budget matters.** Removing the six-line limit raised BM25 from 13 to 22. We added this control after the initial comparison. It uses the same ranking and caps each answer's source context at the number of tokens selected by Mnemore for that question. Mnemore won eight head-to-head cases and lost one. The matched BM25 method did better on questions linking two files, with 7/9 against 6/9.

### How much memory did the model use?

![Mnemore used 0.98% of the full context length and 45.3% of the peak PyTorch GPU allocation on an NVIDIA L4.](../results/v1.0.0/charts/memory.svg)

The model weights occupy GPU memory even when the prompt contains no source code. That baseline peaked at 7.53 GiB. Reducing the number of context tokens to about 1% of the full input left GPU allocation at 45.3% of the full-context peak. The GPU measurements exclude host memory.

The full KV cache and model exceeded the memory available on the Colab NVIDIA L4. We retained those failures in [the first run](../results/v1.0.0/raw/gpu.json). The [supplementary run](../results/v1.0.0/raw/extra.json) kept all 131,075 positions in each of 36 layers, with 16 layers of KV on the GPU and 20 in host memory. CPU transfers affected the full-context median query time of 8.53 seconds. With Mnemore, median query time was 0.44 seconds including search. Building the index took 0.21 seconds per project on average.

### What did Hybrid CLS-v2 return?

[Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/787f30969e7eaf6cddecbc3ec7710160b126ec58) reported `CAPACITY_EXCEEDED` on every question. We scored its standalone output without invoking an external fallback. The run used a 32 MiB register budget, 1,024-token chunks and up to 1,536 episodic tokens. The retrieval methods keep source text and search it after seeing the question. Their storage and search costs grow with the input.

## Inspect a success and a failure

- **D06** asks how many bytes Django reads initially when inspecting an image. The [source sets the chunk size to 1024](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/core/files/images.py#L58). Qwen with Mnemore answered `1024`, while full context answered `64`.
- **R11** asks for the direct superclass of the exception raised by Rich when the alternate screen is inactive. Retrieval found both the [raise site](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/console.py#L1828) and the [class declaration](https://github.com/Textualize/rich/blob/494f83c923ca54ecc943bf5e60c0004e65fbb54e/rich/errors.py#L33). The model still returned `NoAltScreen` instead of `ConsoleError`.

Mnemore included every designated evidence line on 26 questions and answered 24 of those correctly. It also answered five of the remaining ten correctly. Useful evidence may appear in other places, and the model may know public code from training.

## Reproduce the experiment

### Verify the recorded results

The verifier uses Python 3.11's standard library. It checks the two archives against their recorded SHA-256 digests, recalculates exact matches, compares source ranges, verifies the code embedded in both notebooks, regenerates the four SVG figures and rebuilds the CSV, JSON and interactive chart in a temporary directory. This step requires no network, GPU or model download.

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
.venv/bin/python -m scripts.inspect_evidence django \
  "In Django Urlizer.handle_word, what is the numeric maximum length of middle allowed for the simple URL regex test? Give an integer." --links
```

For D10, the search should print `131072 source tokens; 1250 selected; 10 excerpts` followed by the selected passages and pinned links.

[Corpus construction](../experiments/corpus.py) sorts eligible Python paths by the SHA-256 of the relative path, removes empty and duplicate contents, includes file labels, and truncates the final file as needed. The 131,072 tokens include those labels. The prompt adds three opening tokens plus the question suffix. The samples contain parts of 98, 35 and 43 files respectively.

[The retriever](../src/mnemore/retrieval.py) scores lexical matches in the line, enclosing scopes and path. It expands high-ranked hits into nearby lines and follows a limited set of uniquely named definitions across files. It uses the question text only. On the [local memory probe](../results/v1.0.0/raw/profile.json), the source snapshots occupied 614,072–633,486 bytes and the index plus source retained 16.7–18.8 MiB of additional traced Python allocations. The probe excludes the tokenizer, model and native allocations.

### Run generation in Colab

Use a fresh, dedicated GPU runtime for each notebook. Both notebooks fetch the pinned dependencies, model and repositories, execute the Hybrid CLS benchmark helpers and request runtime disconnection on completion. They can consume paid Colab compute. The three evaluated projects are read as text.

1. [Open the original comparison in Colab](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb) for the five short-context arms and the original GPU-only full-context attempt.
2. [Open the supplementary comparison in Colab](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb) for matched-budget BM25 and full context with a CPU-backed cache.

The supplementary run used Colab MCP to execute [experiments/full_context.py](../experiments/full_context.py). The notebook packages the same computation. The local requirements target CPU checks. The recorded GPU runs used Colab's PyTorch 2.14.1+cu130, Transformers 4.57.3 and bfloat16. Read [the detailed run notes in Turkish](translations/methodology.tr.md) for timeouts and archive extraction. The offline verifier checks this particular recorded run, including the three original GPU-only out-of-memory results.

## Scope and attribution

These questions were selected after inspecting the source samples. The experiment covers 15 direct lookups, 12 behavior questions and 9 questions spanning two files. It does not establish performance on held-out repositories, patch generation, changing code or long-term memory. Allowing one pair of outer quotes changes the full-context score to 28 and matched-budget BM25 to 23. Mnemore’s score remains 29.

Mnemore is licensed under [MIT + No Claude (MITNC-1.0)](../LICENSE). We used Symbolia's [Hybrid CLS-v2 benchmark helpers](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/787f30969e7eaf6cddecbc3ec7710160b126ec58/benchmarks/bench_generative_suite.py) for framing and generation. The [upstream copyright notice and full license](../HYBRID-CLS-LICENSE.txt), including Section 2, accompany this release and apply to upstream and derived material. The repositories and model weights are fetched separately from their original sources.
