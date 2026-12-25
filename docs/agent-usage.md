# How much context do coding agents read?

[Back to Mnemore](../README.md#why-this-matters) · [128K retrieval study](report.md)

We analyzed anonymized usage counters and tool activity from one T3 installation over 82 days in 2026. We measured the inputs agents received and then [simulated a limit on how much code they would read](#what-if-we-limited-each-step-to-1533-code-tokens). The separate [128K study](report.md) tested answer accuracy on 36 questions. We did not rerun the coding tasks with Mnemore.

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

The provider counters do not label individual tokens by source. The 8.75% figure includes other context, while the 18.9% figure covers only recorded tool text. We therefore estimated the effect of a smaller code budget one step at a time.

## What if we limited each step to 1,533 code tokens?

We applied the [128K study’s code budget](methodology.md#how-the-retriever-chooses-a-passage) to historical output lengths. This simulates a limit on the length of the excerpts. It cannot tell us which lines Mnemore would have selected or whether they would have been enough.

### Which steps qualified?

For each of the 4,154 model calls after a source lookup, we grouped all the lookup results since the preceding call into one step. We required recorded text for every lookup in that step. This left 3,060 steps. We excluded another 31 where the Qwen token count of the recorded text exceeded the provider’s count of all new input for that call. Providers use different tokenizers, and tools may truncate output.

The remaining **3,029 steps across 519 coding turns** contained 5,323,284 code tokens. We kept short results intact and applied a single limit across all lookups in each longer step.

| Steps | Count | Recorded code tokens | With the limit and no repeat reads |
| --- | ---: | ---: | ---: |
| At or below 1,533 tokens | 2,162 | 1,266,681 | 1,266,681 |
| Above 1,533 tokens | 867 | 4,056,603 | 1,329,111 |
| **Total** | **3,029** | **5,323,284** | **2,595,792** |

Only **278 of the 1,288 coding turns** contained a qualifying step above the limit. The estimated reduction was **2,727,492 tokens**, or **51.2%** of the code in the 3,029 steps. For scale, that is about **1.15%** of the 237,236,032 new input tokens across all 1,288 turns. The latter comparison is approximate because the numerator uses the Qwen tokenizer and the denominator uses provider counters.

### Where did the potential savings come from?

| Activity between model calls | Estimated tokens avoided with no repeat reads | Share |
| --- | ---: | ---: |
| File reads only, including reads through the shell | 2,373,066 | 87.0% |
| Searches only | 181,905 | 6.7% |
| Both reads and searches | 172,521 | 6.3% |

This points to a specific test for a live agent. When a search locates a symbol, can the agent finish the edit after reading the surrounding lines and referenced definitions, or does it still need to open the full file?

### What if the first excerpts leave something out?

Suppose each of the 867 shortened steps independently has the same probability of needing its full original output once more. The agent then reads both the excerpt and the original text. Short steps are unaffected.

![Estimated code tokens avoided fall from 2.73 million to zero as the probability of a full repeat read rises from zero to 67.2%. At 100%, the agent reads 1.33 million extra tokens.](agent-budget.svg)

The expected reduction in code tokens is `2,727,492 − (probability of a full repeat read × 4,056,603)`. At 25%, that gives about **1,713,341 fewer tokens**. At 67.2%, the expected reduction is approximately zero. Longer results may have a different chance of requiring another read in practice.

The simulation holds other inputs and outputs fixed. It does not account for the cost of requesting another read, changes to the conversation history or cache reuse, or failed edits. Measuring net savings requires replaying the same tasks with and without Mnemore and comparing token use and test results.

Only aggregate counts are published. Readers can recompute the ratios from these tables. The private records needed to repeat the classification are excluded.
