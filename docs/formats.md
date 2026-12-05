# File formats

What Chromosight reads and writes.

## The report of a run

`chromosight report PREFIX` writes the report of a run of
[`detect`](cli.md#detect) or [`quantify`](cli.md#quantify), beside its
outputs (CONVENTIONS.md § 12). It reads `PREFIX.tsv` and the windows,
`PREFIX.json` or `PREFIX.npy`, and never runs the analysis again. Its sample
is the last part of `PREFIX`: for `results/sample1_loops`, it writes
`results/sample1_loops.report.txt`, `results/sample1_loops.report_mqc.yaml`
and `results/sample1_loops.report.html`.

The run's outputs do not record its options. The report shows the
configuration of the pattern it is told (`--pattern`, or the file given to
`--kernel-config`), whose values the run's options, such as `--pearson`, may
have replaced.

### `<sample>.report.txt` { #reporttxt }

Every number of the report, for scripts: `[section]`, then a key and its value
per line; `[table: name]`, then a header and a row per line; `NA` when
missing. Its `format_version` changes when a key, a column, a unit or a
MultiQC column changes or goes. Integers are written as integers, a `_pct`
with 2 decimals, and the scores with at most 4.

| Section | Key | Unit | MultiQC column |
|---|---|---|---|
| `report` | `format_version`: the version of this format, 1 | | |
| `report` | `sample`: the last part of `PREFIX` | | |
| `report` | `table`: the run's table, `PREFIX.tsv` | | |
| `report` | `windows`: the run's windows, `PREFIX.json` or `PREFIX.npy`; `NA` without | | |
| `report` | `chromosight_version`: the version that wrote the report | | |
| `report` | `written`: when, in local time | | |
| `run` | `command`: `detect` or `quantify`, from the table's columns (detect's has `kernel_id` and `iteration`) | | |
| `run` | `pattern`: the name of the pattern's configuration | | |
| `run` | `kernel_config`: the file given to `--kernel-config`; `NA` for a preset | | |
| `run` | `windows_format`: `json` or `npy`; `NA` without windows | | |
| `run` | `window_bins`: the width of a window | bins | |
| `kernel` | `kernels`: the configuration's kernel matrices | | |
| `kernel` | `kernel_bins`: the width of the first | bins | |
| `kernel` | `resolution_bp`: the resolution the kernels were made at | bp | |
| `kernel` | `min_dist_bp`, `max_dist_bp`: the distances from the diagonal that detection scans | bp | |
| `kernel` | `min_separation_bp`: the distance under which two patterns are one | bp | |
| `kernel` | `max_iterations`: the passes of detection | | |
| `kernel` | `max_perc_zero_pct`, `max_perc_undetected_pct`: the most empty and undetectable pixels a window may have | % | |
| `kernel` | `pearson`: the lowest score of a pattern | | |
| `patterns` | `patterns`: the rows of the table: the patterns that detect found, or the positions quantify scored | | **Patterns** |
| `patterns` | `scored`: those with a score | | |
| `patterns` | `intra_patterns`, `inter_patterns`: those within a chromosome, and between two | | |
| `patterns` | `chromosomes`: the chromosomes with a pattern | | |
| `scores` | `score_min`, `score_median`, `score_mean`, `score_max`: the patterns' scores, the Pearson correlation of the kernel with the window around each | | |
| `distances` | `distance_min_bp`, `distance_median_bp`, `distance_max_bp`: the distance between the two loci of a pattern within a chromosome, `start2 - start1`, 0 on the diagonal | bp | |

The table `chromosomes` has a row per chromosome with a pattern, in the
genome's order:

| Column | What it holds | Unit |
|---|---|---|
| `chrom` | the chromosome | |
| `patterns` | its patterns between two of its loci | |
| `inter_patterns` | its patterns with another chromosome | |
| `score_median` | the median score of the former | |
| `distance_median_bp` | their median distance | bp |

### `<sample>.report_mqc.yaml` { #report_mqcyaml }

[MultiQC](https://multiqc.info)'s custom content (`id: chromosight`): the
sample's row of its General Statistics table, with one column, **Patterns**.
`multiqc` finds the files of several runs, and merges their rows into one
table.

### `<sample>.report.html` { #reporthtml }

A page to read the run with: its numbers, the pileup of its windows (as
`PREFIX.pdf` draws it) beside the configuration's kernel, the distribution of
the scores and of the distances, and a table of the chromosomes, which sorts
on a click, filters as you type, and downloads as CSV. Its plots are drawn by
plotly.js, which it loads from its CDN: offline, it keeps its numbers and
tables.

## Logs

Chromosight writes no log file: its commands log to stderr (CONVENTIONS.md
§ 11). `detect`, `quantify` and `generate-config` print the values they take
from the pattern's configuration, and their progress.
