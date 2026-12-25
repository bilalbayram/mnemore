# How to reproduce the 128K study

[Results and limitations](report.md) · [Türkçe yöntem](translations/methodology.tr.md) · [Mnemore](../README.md)

## Pick the check you need

Run commands in the repository root. The published measurements remain in [results/v1.0.0](../results/v1.0.0/). The v1.1.0 release reorganizes the experiment without changing its recorded predictions.

| Goal | Command | Requirements |
| --- | --- | --- |
| Recalculate all 252 scores and run offline tests | `make verify` | Python standard library and Make |
| Regenerate all four SVG figures from the recorded data | `make figures` | Python standard library and Make |
| Regenerate the notebooks from source | `make notebooks` | Python standard library and Make |
| Fetch pinned sources and tokenizer | `make prepare` | Local environment below, Git and network |
| Run all tests including small-model checks | `make test` | Prepared sources, CPU |
| Recompute local retrieval, matched budgets and memory | `make measure` | Prepared sources, CPU |

### Inspect original predictions

The [verifier](../scripts/verify.py) checks the hashes of the two recorded GPU archives against their logs. It validates the prompts' token counts, answer keys, evidence ranges and coverage counts. It then rebuilds the result matrix, CSV and interactive chart in a temporary directory and compares the outputs byte by byte. It also regenerates the notebook contents and the four [SVG figures](../results/v1.0.0/charts/) for comparison. These checks establish consistency with the recorded runs. Generating new predictions requires a separate GPU run.

The verifier expects the three initial GPU-only full-context attempts to have run out of memory on the L4. Those errors are evidence from the original run. They do not count as incorrect answers. For each project, the [supplementary run](../results/v1.0.0/raw/extra.json) supplies the 12 full-context predictions and 12 matched-budget predictions. The other five methods' 180 predictions come from [the first run](../results/v1.0.0/raw/gpu.json).

### Prepare the CPU environment

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -e .
make prepare
make test
make measure
```

The Makefile uses `.venv/bin/python` when available. Override it with `make test PYTHON=/path/to/python` if needed. Caches live in `.cache/`. New measurements and unpacked archives go to `runs/`. Save any previous local run before using the same command again.

The three sampled projects are read as text. The test runner and Colab notebooks import code from the pinned Hybrid CLS-v2 checkout. Local model checks use a small model initialized with random weights. No pretrained 4B weights are required for the CPU suite.

## From source files to answers

1. [Corpus construction](../experiments/corpus.py) fixes the project and model revisions. It orders eligible files by the SHA-256 of their relative paths, skips duplicates, and inserts file labels. The final file can be partial. The resulting text must round-trip to exactly 131,072 source tokens per project.
2. [The question set](../datasets/questions.tsv) contains 15 value lookups, 12 behavior questions and 9 cross-file questions. The [manifest](../datasets/manifest.json) anchors each question to one or two lines in the pinned revisions. Humans selected the questions after viewing the samples.
3. [The retriever](../src/mnemore/retrieval.py) scores words from the question against source lines, their enclosing scopes and paths. It takes nearby lines and follows a limited number of uniquely named definitions in other files. It receives no expected answer or reference line. With the three-token chat prefix, it uses at most 1,536 context tokens before the question.
4. [The primary experiment](../experiments/benchmark.py) tests no source, the source tail, up to six BM25 lines, neighborhood retrieval, GPU-only full context, and Hybrid CLS-v2. CLS uses a 32 MiB register budget, 1,024-token chunks and a 1,536-token episodic limit. The query symbol list is empty. Its direct answers are scored before fallback.
5. [The supplementary experiment](../experiments/full_context.py) adds a post-hoc BM25 control capped at each question's actual retrieval budget and a full-context method that stores some cache layers on the CPU. The latter keeps all 131,075 positions per layer. Each question starts from the same prefix, with previous question and answer states discarded.
6. All methods use the same Qwen3-4B-Instruct-2507 checkpoint, greedy decoding and a 24-token output limit. The primary score trims surrounding whitespace and compares the full string, case-sensitively. A secondary score removes one pair of surrounding quotes or backticks.

### How the retriever chooses a passage

The [search code](../src/mnemore/retrieval.py) uses the question and the indexed sample. It never receives the expected answer, the question ID or the evidence annotations.

1. **Index the source once.** Each nonblank line contributes a set of words. The index keeps underscore-separated names both whole and split into parts. Indentation supplies the enclosing class and function names. The index also records locations of functions, classes and uppercase assignments.
2. **Rank candidate lines.** A line must share a term with the question. If `df` of the `N` indexed lines contain that term, its weight is `log((N + 1) / (df + 1))`. A match on the line receives full weight. Additional matches in the enclosing names receive 56% weight and those in the path receive 24%. Each term contributes at most once per candidate.
3. **Collect context.** Mnemore takes up to three strong matches, with up to five lines before each and twelve after. For identifiers close to those hits, it considers up to five references to names defined exactly once in the sample and in a different file. This is a name lookup. It cannot resolve import aliases or infer runtime types.
4. **Fit whole passages.** Mnemore skips a passage if its central line is already covered, over half its lines overlap, or the new prompt would exceed the budget. It fills remaining space with shorter passages, stopping at ten. File names and starting line numbers count toward the 1,533-token allowance. The first accepted passage ends up closest to the question.

[See D10](report.md#how-a-question-selects-code) for a real example. The [ten recorded ranges](../results/v1.0.0/raw/local.json) include a comparison in `html.py` and the corresponding definition in `http.py`.

## Run generation

Each notebook is self-contained. Choose **one dedicated Colab runtime per notebook**. Running them may consume paid compute. The notebooks request disconnection on completion and include a separate backup timer. Verify runtime status after execution. Allocation and platform overhead are outside their timers.

| Notebook | Target | Subprocess time limit | Backup timer |
| --- | --- | --- | --- |
| [01 · Benchmark](../notebooks/01-benchmark.ipynb) | A100 or H100 for GPU-only full context | 35 minutes | 38 minutes |
| [02 · Full context and matched BM25](../notebooks/02-full-context.ipynb) | L4 with sufficient host memory | 25 minutes | 27 minutes |

The original first run received an L4 after requesting an A100. The supplementary measurement ran through Colab MCP with 22- and 24-minute limits. Its notebook packages the same computation with the limits shown above. The recorded GPU environment used PyTorch 2.14.1+cu130, Transformers 4.57.3 and bfloat16. The CPU requirements pin a separate local environment.

Save each notebook's final plain-text output, including all DATA128 lines. From the repository root, run the matching command.

```sh
python3 -m scripts.unpack first-cell.txt gpu
python3 -m scripts.unpack second-cell.txt extra
```

The unpacker checks the SHA-256 of each decoded payload. Inspect the resulting `runs/gpu.json` and `runs/extra.json` for incomplete methods or errors. Use the [original v1.0.0 snapshot](https://github.com/bilalbayram/mnemore/tree/v1.0.0) to inspect the exact historical layout.

## Interpret memory and time

Peak GPU allocation covers live PyTorch tensors, including model weights. It excludes host memory and driver overhead. The local [memory profile](../results/v1.0.0/raw/profile.json) measures additional Python allocations after loading the tokenizer and source text. It excludes native allocations. Query time for retrieval includes search and encoding the selected context. For the cached methods, preparation is reported separately. Full-context latency includes CPU transfers.

Mnemore uses [MIT + No Claude (MITNC-1.0)](../LICENSE). The [original Symbolia notice](../HYBRID-CLS-LICENSE.txt) accompanies the experiment.
