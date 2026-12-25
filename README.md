# Mnemore

**Remember more. Load less.** Find relevant code for a language model or trace a Python function locally without running it.

[![Verify research artifacts](https://github.com/bilalbayram/mnemore/actions/workflows/verify.yml/badge.svg)](https://github.com/bilalbayram/mnemore/actions/workflows/verify.yml) [![License MIT + No Claude](https://img.shields.io/badge/license-MIT_%2B_No_Claude-147c68)](LICENSE)

[Try it locally](#try-it-locally) · [Python tracing](#trace-a-python-function) · [Results](#results) · [Reproduce the study](#reproduce-the-study)

Türkçe raporlar · [128K](docs/translations/report.tr.md) · [1M ve 300 soru](scale/README.md) · [Python akış analizi](flow/README.md)

## Why this matters

A one-line fix can send an agent searching through several files. In [1,288 anonymized coding turns](docs/agent-usage.md), agents received **4.54 input tokens for every token they generated**, even after excluding cache hits.

We simulated Mnemore’s 1,533-token code budget on 3,029 steps where agents looked up code. With no repeat reads, the limit would have saved **2.73 million tokens**. That’s **51.2% of the code tokens in those steps**, or about **1.15% of all new input** across the sample. We haven’t tested whether the agents could finish the same tasks with those excerpts.

<details>
<summary>What if the agent needs to read more?</summary>

Only 867 steps exceeded the budget. Steps where agents only read files accounted for **87% of the potential reduction**. The rest involved searches.

If agents needed the full original text after seeing an excerpt 25% of the time, the estimated reduction would fall to **1.71 million tokens**. At about 67%, the extra reads would cancel out the savings.

![Simulation of repeat reads. With no repeats, agents read 2.73 million fewer code tokens. At a 67.2% repeat rate, the savings disappear. If every shortened result is read again in full, agents read 1.33 million extra tokens.](docs/agent-budget.svg)

[See the calculation and assumptions](docs/agent-usage.md#what-if-we-limited-each-step-to-1533-code-tokens)

</details>

<details>
<summary>How much code did the agents look up?</summary>

We found explicit source lookups in **723 turns (56.1%)**. They accounted for **18.9% of the text tokens recorded by shell and file-reading tools**. Other inputs include instructions, conversation history and results from other tools.

| Agent | Coding turns | Model calls | New input tokens per output token |
| --- | ---: | ---: | ---: |
| Codex | 126 | 4,879 | 7.15 |
| Antigravity | 416 | 12,194 | 5.01 |
| Claude | 678 | 27,613 | 4.11 |
| Pi | 68 | 3,924 | 3.75 |
| **Total** | **1,288** | **48,610** | **4.54** |

New input exceeded output in 1,287 turns. The median turn had 3.40 new input tokens per output token. Counting repeated cache reads brings the overall ratio to about 198 to 1.

These observations come from one T3 installation. The agents handled different tasks. [How we counted](docs/agent-usage.md) explains the sample, cache accounting and missing tool output.

</details>

## Abstract

Can a model still answer accurately when it sees only short excerpts? **Mnemore** keeps the code locally and indexes each line with its file path and enclosing function or class. It ranks lines by the words they share with the question, giving rare matches more weight. It then adds nearby code and follows selected names to a unique definition in another file. The model reads up to ten excerpts totaling at most 1,533 tokens. Three chat tokens bring the limit to 1,536 before the question.

In the [original 128K study](docs/report.md), Qwen3-4B answered **29 of 36** hand-written questions correctly with an average of 1,290 context tokens, about 1% of the full sample. We then searched [one million tokens per project](#searching-one-million-tokens-per-project) across five larger projects. Qwen answered **187 of 300** generated questions correctly with Mnemore, compared with 79 using line-based BM25 at a similar token budget.

Finding the right lines still left many branch questions unanswered. When the file, function and input values are known, [`FlowIndex`](src/mnemore/flow.py) can follow Python conditions directly. In a [separate test](#following-python-branches), it located the correct exit in **73 of 75** cases without a model.

## How retrieval works

Django checks the length of a possible URL in one file and defines the limit in another. [Question D10](datasets/questions.tsv#L11) asks for the number without naming the constant.

![Django D10. A check in html.py uses MAX_URL_LENGTH. Mnemore follows that name to http.py, which sets it to 2048. Qwen3-4B receives ten excerpts totaling 1,250 tokens and answers 2048.](results/v1.0.0/charts/d10.svg)

1. **Find the check.** Terms such as `middle` and `simple` lead to [the comparison in `html.py`](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/html.py#L356). Matches in the enclosing scope and file path also contribute to the score.
2. **Follow the name.** The surrounding code mentions `MAX_URL_LENGTH`. The index has exactly one definition for that name, [in `http.py`](https://github.com/django/django/blob/47fe39af56ecd0ad73b9c7562511015e96b91b80/django/utils/http.py#L40). Mnemore includes that passage too.
3. **Fit the prompt.** The [retriever](src/mnemore/retrieval.py) skips heavily overlapping passages and any that exceed the remaining budget. Here, 1,250 tokens of excerpts plus three chat tokens used 1,253 of the 1,536 tokens available before the question. Qwen answered `2048`. It also answered `2048` with matched BM25 and `500` with full context.

## Try it locally

This miniature version of D10 runs with Python 3.11 and the standard library. The query mentions only `handle_word`. Look for the constant from the second file in the output.

```sh
git clone https://github.com/bilalbayram/mnemore.git
cd mnemore
PYTHONPATH=src python3 - <<'PY'
from mnemore import Neighborhoods

files = {
    "html.py": "def handle_word(middle):\n    return len(middle) <= MAX_URL_LENGTH",
    "http.py": "MAX_URL_LENGTH = 2048",
}
text, spans = Neighborhoods(files).search("handle_word", count=len, budget=200)
print(text)
print(spans)
PY
```

```text
# File: http.py (line 1)
MAX_URL_LENGTH = 2048

# File: html.py (line 1)
def handle_word(middle):
    return len(middle) <= MAX_URL_LENGTH

[('http.py', 1, 1), ('html.py', 1, 2)]
```

`len` counts characters in this example. The study uses Qwen’s tokenizer. The [local search](src/mnemore/retrieval.py) returns excerpts and line ranges. A separate [generation step](experiments/benchmark.py) asks the model for an answer.

<details>
<summary>Replay the original D10 search on Django without model weights</summary>

From the repository root, install the local dependencies and fetch the pinned sources and tokenizer.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
make prepare
.venv/bin/python -m scripts.inspect_evidence django \
  "In Django Urlizer.handle_word, what is the numeric maximum length of middle allowed for the simple URL regex test? Give an integer." --links
```

The first line should read `131072 source tokens; 1250 selected; 10 excerpts`. The output includes the source links for `html.py` lines 353–370 and `http.py` lines 39–52.

</details>

### Trace a Python function

Which line will a function reach for a given input? `FlowIndex` parses the source with Python’s `ast` module, evaluates supported conditions and stops at the first `return` or `raise`. If a value is missing, it explores both branches and reports whether their exits agree.

Run this example from the repository root with Python 3.11. It needs no downloads or GPU.

```sh
PYTHONPATH=src python3 - <<'PY'
from mnemore.flow import FlowIndex

source = """def shipping_fee(items):
    if items < 0:
        raise ValueError(items)
    if items == 0:
        return 0
    return 5
"""
index = FlowIndex({"shop.py": source})
for values in ({"items": -1}, {"items": 0}, {"items": 2}, {}):
    trace = index.trace("shop.py", "shipping_fee", values)
    print(values, trace.status, [exit.line for exit in trace.exits])
PY
```

```text
{'items': -1} resolved [3]
{'items': 0} resolved [5]
{'items': 2} resolved [6]
{} ambiguous [3, 5, 6]
```

The numbers are source lines. Each exit also records the conditions and decisions along its path. The tracer assumes calls succeed without changing later decisions. It can stop at unsupported statements such as loops.

Try the [command-line tool](flow/explain.py) on Mnemore’s own constructor to see why a four-byte store raises `ValueError`.

```sh
python3 flow/explain.py src/mnemore/memory.py Memory.__init__ --values '{"max_bytes": 4}'
```

## Results

### Searching one million tokens per project

We sampled 1,048,576 Python source tokens each from PyTorch, Transformers, Ray, TensorFlow and pandas. **1M is the size of the searchable sample.** Qwen3-4B received an average of 1,381 source tokens with Mnemore. Every method answered the same 60 automatically generated questions per project.

| Input to Qwen3-4B | Exact answers | Questions with all reference lines retrieved |
| --- | ---: | ---: |
| Mnemore excerpts | **187/300** | 214/300 |
| BM25 lines with a matched token budget | 79/300 | 90/300 |
| Question alone | 24/300 | — |

For 60 of those questions, all evidence also appeared in the first 131,072 tokens. On this subset, Qwen got 40 right searching 128K, 42 searching 1M and 33 reading all 128K. The subset excludes cross-file questions. The two-answer difference between search sizes is too small to conclude that a larger sample improves accuracy.

[300 questions and answers](scale/answers.csv) · [Pinned projects](scale/projects.lock) · [Methods in Turkish](scale/YONTEM.md)

### Following Python branches

In the 1M study, Mnemore retrieved every marked line for 75 of 80 branch questions, yet Qwen answered only 28 correctly. We tested a different task on **25 hand-picked functions** from the same projects, all outside the earlier question set. We gave each function three inputs and asked which line would return or raise first, or whether execution would reach the end.

| Method | Correct exits | Functions correct on all three inputs | Recognized insufficient information in 10 extra cases |
| --- | ---: | ---: | ---: |
| Mnemore `FlowIndex` | **73/75** | **23/25** | **9/10** |
| Qwen3-4B with retrieved excerpts | 25/75 | 2/25 | 1/10 |
| Qwen3-4B with the complete function | 23/75 | 0/25 | 0/10 |

For example, [pandas chooses an axis](https://github.com/pandas-dev/pandas/blob/9c8bc3e55188c8aff37207a74f1dd144980b8874/pandas/core/frame.py#L11943-L11948) by checking `axis_num` against 0 and 1. With `-1`, both checks fail and the function raises `ValueError` on line 11948. The tracer found that line. Both model runs answered `UNKNOWN`.

The tracer received structured inputs and the exact function location. Qwen read the same facts as text and had to produce a line number. With the whole function, 19 of its 52 misses were off by one line. This measures a narrow source-tracing task. It does not establish general code comprehension.

[85 cases and answers](flow/answers.csv) · [Decision traces](flow/traces.json) · [Interactive example in Turkish](flow/results.html) (open locally)

### Original 128K study

Each method answered the same 12 hand-written questions per project across Django, pytest and Rich. We trimmed whitespace and compared the entire answer, including case and punctuation. Token counts here include the three-token chat prefix and exclude the question and answer. This study used different questions from the 1M study, so their accuracy percentages are not directly comparable.

![Exact matches out of 36. Mnemore 29, full context 27, matched BM25 22, six-line BM25 13, no source 8, source tail 7, Hybrid CLS-v2 before fallback 6.](results/v1.0.0/charts/accuracy.svg)

**Does the choice of lines matter?** BM25 ranks individual lines by keyword relevance. Replacing its six-line limit with Mnemore’s token allowance for each question raised its score from 13 to 22. On the nine questions spanning two files, matched BM25 got seven right and Mnemore got six. [All 252 answers](results/v1.0.0/processed/answers.csv) · [Download the interactive chart](https://github.com/bilalbayram/mnemore/releases/download/v1.1.0/comparison.html)

#### Which questions changed?

Qwen answered 24 questions correctly with both Mnemore and full context. It got five more right with Mnemore alone and three with full context alone. Each column gives the question number within a project. For example, column 10 in the Django row is D10.

![Question-by-question comparison. Mnemore alone got D06, D10, P01, P07 and R04 right. Full context alone got P11, R06 and R09 right. Both missed P10, R02, R10 and R11.](results/v1.0.0/charts/paired.svg)

**Finding the evidence can still lead to a wrong answer.** In [Rich R11](docs/report.md#inspect-a-success-and-a-failure), Mnemore retrieved both `raise errors.NoAltScreen(...)` and `class NoAltScreen(ConsoleError)`. Asked for the superclass, Qwen answered `NoAltScreen`. The expected answer was `ConsoleError`.

#### How much GPU memory did it use?

![Mnemore used 1,290 context tokens on average and peaked at 8.17 GiB on the GPU. Full context used 131,075 tokens and peaked at 18.04 GiB.](results/v1.0.0/charts/memory.svg)

The model weights alone account for much of the GPU memory. Even with no source code, peak PyTorch allocation reached 7.53 GiB on the NVIDIA L4. The chart excludes host memory. Full context kept 20 of 36 KV cache layers on the CPU. Mnemore keeps the source and index locally, so its memory use grows with the input. [Measurement details](docs/report.md#how-much-memory-did-the-model-use)

## Reproduce the study

| Goal | From the repository root | Requirements |
| --- | --- | --- |
| Verify the original run and tracing results | `make verify` checks the 252 original answers, figures and notebooks, then runs the offline tests including the tracing report | Python 3.11 and Make, offline |
| Rescore the 1M and tracing studies | `python3 -B scale/report.py` and `python3 -B flow/score.py` regenerate both summaries and CSVs from saved predictions | Python 3.11, offline |
| Inspect the evidence | [Replay a search](#try-it-locally) or run [the local suite](docs/methodology.md#prepare-the-cpu-environment) | CPU, pinned sources and tokenizer |
| Generate new answers | [First Colab run](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/01-benchmark.ipynb) and [full context with matched BM25](https://colab.research.google.com/github/bilalbayram/mnemore/blob/v1.1.0/notebooks/02-full-context.ipynb) | Dedicated GPU runtimes, may consume paid credits |

Without Make, run `python3 -B -m scripts.verify` for the original artifact checks. The [128K methodology](docs/methodology.md) covers hardware, time limits and how to save Colab output. For the later experiments, see the [1M replay instructions](scale/YONTEM.md) and [flow replay instructions](flow/README.md). The optional [1M notebook](scale/repeat_gpu.ipynb) requires manual disconnection after use.

## Repository guide

| Location | Contents |
| --- | --- |
| [src/mnemore](src/mnemore/) | Source snapshots, retrieval, Python branch tracing and prefix cache |
| [scale](scale/) | Manifests for five 1M-token samples, 300 questions, 1,020 model answers and replay code |
| [flow](flow/) | Python tracing CLI, 85 new cases, 170 model answers and paired results |
| [experiments](experiments/) | Corpus construction, scoring inputs and model runs |
| [datasets](datasets/) | Questions, answer keys, hashes and pinned evidence lines |
| [results/v1.0.0](results/v1.0.0/) | Original raw measurements, processed answers and charts |
| [scripts](scripts/) | Preparation, verification, notebook generation and reporting |
| [tests](tests/) | Offline checks, retrieval limits and model cache tests |
| [docs](docs/) | English and Turkish reports and methodology |

## Research roadmap

- Replay the same coding tasks with and without Mnemore. Compare total input tokens, repeat reads and passing tests.
- Test retrieval on developer questions that omit file and symbol names.
- Extend tracing across function calls and files, and test loops and exception handlers.
- Measure how quickly edits and deletions change the retrieved evidence.

## License

Mnemore uses the [MIT + No Claude License (MITNC-1.0)](LICENSE). Section 2 defines the excluded parties and uses.

The [original experiment](https://github.com/bilalbayram/mnemore/releases/tag/v1.0.0) remains available. See [Symbolia's license and notice](HYBRID-CLS-LICENSE.txt) for the Hybrid CLS-v2 reference and applicable upstream terms.
