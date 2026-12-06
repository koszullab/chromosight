# File formats

What Chromosight reads and writes.

## Contact maps

Chromosight reads Hi-C contact maps in the
[cool format](https://open2c.github.io/cooler/), with bins of one size: a
`.cool` file, or one resolution of a `.mcool` file, given as
`sample1.mcool::/resolutions/5000`. With `--norm auto` (the default) or
`raw`, a run computes the map's weights when the file has none, and stores
them in it; `--norm force` computes them again, and replaces those the file
stores ([Detecting patterns](guides/detection.md#the-contact-map) lists the
tools that convert other formats).

## BED2D { #bed2d }

The positions that `chromosight quantify` scores: a tab-separated text file, a
pair of positions per line, in its first six columns. Further columns are
ignored, and so is a header, such as the one of the table `detect` writes.

| Column | What it holds |
|---|---|
| `chrom1`, `start1`, `end1` | the first position: its chromosome, and an interval on it, in bp |
| `chrom2`, `start2`, `end2` | the second |

Each pair is scored at the middle of its two intervals. A pair within a
chromosome whose second position comes first is read with its positions
swapped. A pair outside the map, or between two chromosomes without
`--inter`, is not scored: a warning says so, and its row of the table is
left empty.

## Detection { #detection }

`chromosight detect CONTACT_MAP PREFIX` writes three files.

### `PREFIX.tsv` { #prefixtsv }

The patterns, a pattern per row, tab-separated, with a header:

| Column | What it holds | Unit |
|---|---|---|
| `chrom1`, `start1`, `end1` | the bin of the pattern's row: its chromosome, its start and its end | bp |
| `chrom2`, `start2`, `end2` | the bin of its column | bp |
| `bin1`, `bin2` | the same bins, numbered along the whole genome from 0: a row and a column of the whole map | |
| `kernel_id` | the kernel that found the pattern, from 0, in the configuration's order | |
| `iteration` | the iteration that found it, from 0 (`--iterations`) | |
| `score` | the Pearson correlation of the kernel with the window around the pattern, from -1 to 1 | |
| `pvalue` | the p-value of that correlation | |
| `qvalue` | the p-value corrected for multiple testing, by Benjamini-Hochberg | |

Scores and p-values are written with 10 decimals. The p-values rank the
patterns; they are no criterion to filter them on: the test assumes the
pixels of a window are independent, and they are not.

### `PREFIX.json` or `PREFIX.npy` { #windows }

The window of the map around each pattern, in the order of the table's rows:
a square of the kernel's size, centred on the pattern, from the balanced and
detrended map. `--win-fmt` picks the format:

- `json` (the default): an object whose keys are the rows' numbers, from
  `"0"`, and whose values are the windows, as lists of rows;
- `npy`: one array of shape (patterns, height, width), which `numpy.load`
  reads.

The pixels of undetectable bins, and those just below the diagonal, are
`NaN`.

### `PREFIX.pdf` { #prefixpdf }

The pileup of the windows: their mean, drawn as a heatmap. For a pattern on
the diagonal, the lower half is the mirror of the upper one. `--no-plotting`
leaves it out.

## Quantification { #quantification }

`chromosight quantify BED2D CONTACT_MAP PREFIX` writes the same three files
as `detect`. Its table has a row per pair of positions it scored, ordered
along the genome (`bin1`, then `bin2`), with the columns of detect's but
`kernel_id` and `iteration`. Where its configuration has several kernels,
each pair keeps its best score. A pair whose window has too many empty or
undetectable pixels keeps an empty `score` and `pvalue`, and a window of
`NaN`. Where a pair has no score, the table's q-values are all empty: the
correction does not skip a missing p-value.

## Kernel configuration { #kernel-configuration }

The configuration of a pattern, which `--kernel-config` takes and
`chromosight generate-config` writes: a JSON file and the kernel matrices it
names ([Generating custom patterns](guides/custom-patterns.md)).

| Key | What it holds | Unit |
|---|---|---|
| `name` | the pattern's name | |
| `kernels` | the paths of the kernel matrices, relative to the JSON file | |
| `min_dist`, `max_dist` | how far from the diagonal to look; `max_dist` 0 for a pattern on the diagonal | bp |
| `min_separation` | the distance under which two patterns are one: the one with the lower score goes | bp |
| `max_iterations` | the passes of detection: each after the first matches the pileup of the patterns found | |
| `max_perc_zero` | the most empty (0) pixels a window may have | % |
| `max_perc_undetected` | the most undetectable pixels a window may have | % |
| `pearson` | the lowest score a pattern may have | |
| `resolution` | the resolution the kernels were made at | bp |

`max_perc_zero` and `max_perc_undetected` may be left out of the file when
the run is given `--perc-zero` and `--perc-undetected`; every other key is
required. A kernel matrix is a text file of numbers, a row of the matrix per
line, separated by spaces or tabs, as `numpy.loadtxt` reads them. Its height
and its width are odd: the pattern is at its centre pixel.

## Matrix dumps { #matrix-dumps }

`detect --dump DIR` saves the map as each step of the detection leaves it,
in `DIR`: one file per sub-matrix and per step, named after both
(`chr1-chr1_03_normxcorr2.npz`), as a compressed sparse matrix that
`scipy.sparse.load_npz` reads.

| Step | The map |
|---|---|
| `01_subsampled` | subsampled (`--subsample`) |
| `01_detrended` | balanced and detrended, within a chromosome |
| `01_process_inter` | balanced, and divided by its median, between two chromosomes (`--inter`) |
| `02_remove_diags` | without the diagonals beyond `max_dist` |
| `03_normxcorr2` | the score of each pixel: its correlation with the kernel |
| `04_diag_trim` | the same, without the diagonals beyond `max_dist` |
| `05_foci` | the groups of pixels whose score reaches the threshold |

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
