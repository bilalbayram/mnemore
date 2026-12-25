# How much context do coding agents read?

[Back to Mnemore](../README.md#why-this-matters) · [128K retrieval study](report.md)

We analyzed anonymized usage counters and tool activity from one T3 installation over 82 days in 2026. The questions here differ from the [128K study](report.md). We measured what agents received while working on existing tasks. We did not rerun those tasks with Mnemore.

## What counted as a coding turn?

A turn is a completed agent run, which can include many model calls. We required both a completed shell command and a completed file change. This rule misses some coding work, including edits made entirely through the shell. The sample includes delegated work.

| Selection | Turns |
| --- | ---: |
| Completed runs | 7,626 |
| Runs matched to usage records | 6,744 |
| Runs with both a command and a file change, before matching | 1,430 |
| Coding turns with matching usage records | 1,288 |

We matched provider sessions and timestamps to completed runs, removed duplicate response records and excluded ambiguous matches and automatic reviews. For Codex, we also checked the final call against the closing token counters to account for small timestamp differences. The 1,288 matched coding turns span 586 conversations and 48,610 model calls. The providers handled different tasks over different periods, so the ratios describe this workload only.

## How much input did the models receive?

New input includes uncached tokens and tokens written to a cache. We counted cache hits separately. If the same text appeared again without a cache hit, it counted as new input again. We used each provider’s output count without adding its reasoning count a second time.

| Agent | New input | Repeated cache reads | Output |
| --- | ---: | ---: | ---: |
| Codex | 21,957,674 | 717,520,353 | 3,070,769 |
| Antigravity | 79,943,315 | 2,873,919,726 | 15,962,659 |
| Claude | 122,443,797 | 6,107,444,586 | 29,763,857 |
| Pi | 12,891,246 | 393,197,849 | 3,438,464 |
| **Total** | **237,236,032** | **10,092,082,514** | **52,235,749** |

Dividing total new input by total output gives **4.54**. Taking the median of the 1,288 individual turn ratios gives **3.40**. Counting repeated cache reads as input gives **197.74** overall. These are token counts. Billing rates and cache policies vary by provider.

## How much was source lookup?

We used three measurements with different denominators.

### Turns with a lookup

In **723 of 1,288 turns (56.1%)** we found a direct source-file read or a shell command dedicated to reading or searching source code. The count includes recorded read attempts even when the tool stored no text. We found nonempty lookup output in 581 turns.

We identified source files by programming-language extensions. We counted direct file reads and commands such as `cat`, `sed -n`, `rg` and `grep` when the file arguments or search results identified source files. We excluded ambiguous searches, documentation, file listings, and commands that combined source inspection with other work. Counting mixed commands as evidence of a lookup would raise the turn count to 866 (67.2%).

### Text recorded by shell and file-reading tools

We counted all nonempty text outputs from completed shell commands and direct file reads with the [same Qwen tokenizer](../experiments/corpus.py) for every provider, without adding special tokens.

| Recorded text | Outputs | Tokens |
| --- | ---: | ---: |
| Direct source-file reads | 1,530 | 3,415,266 |
| Shell reads of source files | 1,161 | 2,571,991 |
| Shell searches of source files | 1,712 | 1,456,196 |
| **Source lookup subtotal** | **4,403** | **7,443,453** |
| **All shell and file-read text** | **32,478** | **39,358,970** |

Source lookups accounted for **18.9%** of this recorded text. The denominator includes build logs, test output and mixed commands. It excludes other tools, images and missing text. Of 7,333 identified lookups, 2,930 had no recorded text. Output can also be truncated. Large outputs matter here. Capping every output at 8,000 tokens changes the share to 26.6%.

### Model calls after a lookup

We also used timestamps to identify consecutive model calls where the only completed tools between calls were source lookups that started within the interval. The 4,154 following calls received **20,768,867 of 237,236,032 new input tokens (8.75%)**. This counts the full new input to those calls, including any other context added at the same time. It misses lookups interleaved with other actions.

The provider counters do not label individual tokens by source. Neither 8.75% nor 18.9% measures how much input Mnemore could eliminate. To measure that, we would need to replay the same tasks with and without retrieval and check whether the edits still pass their tests.

Only aggregate counts are published. Readers can recompute the ratios from these tables. The private records needed to repeat the classification are excluded.
