# Command line

Every command of Chromosight, and every option. `tests/test_docs.py`
checks this page against the command line: a command or an option that is
missing here, or that the command line does not have, fails the tests.

Each command has a section headed with its name, `` ### `name` { #name } ``
(`` #### `group name` `` for a command of a group),
with a table whose first column lists its options, short form first:
`` | `-o, --outdir` | … | ``. `-h, --help` and `--version` are left out.

```text
chromosight [--version] [-h] COMMAND [OPTIONS] ARGUMENTS...
```

- `chromosight --version` prints the version; `-h, --help`, after any
  command, prints its options.
- An option that takes a value is written `--pattern borders` or
  `--pattern=borders`; a short one `-t 8`, `-t8`, or stacked after flags:
  `-IVt8`.
- Options go after the command, before or after its arguments. Long options
  are written in full: Chromosight 1.6 also accepted an option before the
  command, or the start of an option's name (`--pat`), which 1.7 refuses.
- `auto` takes the value of the pattern's configuration: the preset's
  (`chromosight list-kernels --long`), or the file's given to
  `--kernel-config`. The run prints each value it took on stderr.
- Exit codes: 0 for success, 1 for an error, 2 for a command line the parser
  refuses (1 in Chromosight 1.6).
- Commands log to stderr, and write no log file.

## Commands

### `detect` { #detect }

Detect patterns on a Hi-C contact map via template matching: chromatin loops
(the default), domain borders, hairpins, centromeres or stripes, or a pattern
of your own (`--kernel-config`).

```bash
chromosight detect [OPTIONS] CONTACT_MAP PREFIX
chromosight detect -t 12 sample1.cool results/sample1_loops
chromosight detect --pattern borders -t 12 sample1.cool results/sample1_borders
```

| Argument | Description |
|---|---|
| `CONTACT_MAP` | The Hi-C contact map to detect patterns on, in cool format. |
| `PREFIX` | Common path prefix of the output files, to which each file adds its extension. Its directory must exist. |

It writes, beside `PREFIX` ([File formats](formats.md#detection)):

- `PREFIX.tsv`, the patterns' coordinates and their scores;
- `PREFIX.json`, or `PREFIX.npy` with `--win-fmt npy`, the window of the
  matrix around each pattern;
- `PREFIX.pdf`, the pileup of the windows, unless `--no-plotting`.

#### Basic options

| Option | Default | Description |
|---|---|---|
| `-P, --pattern NAME` | `loops` | Which pattern to detect, with its preset configuration: `borders`, `centromeres`, `hairpins`, `loops`, `loops_small`, `stripes_left` or `stripes_right` ([`list-kernels`](#list-kernels)). |
| `-p, --pearson FLOAT` | `auto` | Pearson correlation threshold when detecting patterns in the contact map. Lower values lead to potentially more detections, but more false positives. |
| `-m, --min-dist BP` | `auto` | Minimum distance from the diagonal (in base pairs) at which detection should operate. |
| `-M, --max-dist BP` | `auto` | Maximum distance from the diagonal (in base pairs) for detection. Increasing it also increases runtime and memory use. |
| `-z, --perc-zero PERCENT` | `auto` | Maximum percentage of empty (0) pixels in windows allowed to report patterns. With low coverage, increasing it may improve results. |
| `-u, --perc-undetected PERCENT` | `auto` | Maximum percentage of non-detectable pixels (nan) in windows allowed to report patterns. |
| `-n, --norm MODE` | `auto` | Normalization / balancing behaviour. `auto`: the weights stored in the cool file are used. `raw`: raw contact values are used. `force`: weights are recomputed, and overwrite those of the cool file. With `auto` or `raw`, a cool file without weights gets them computed and stored in it. |
| `-s, --subsample NUMBER` | `no` | If greater than 1, subsample this many contacts from the matrix. If between 0 and 1, subsample a proportion of contacts instead. Useful when comparing matrices with different coverages. |
| `-I, --inter` | | Enable to consider interchromosomal contacts. Warning: Experimental feature with high memory consumption, only use with small matrices. |
| `-t, --threads INT` | `1` | Number of CPUs to use in parallel. |

#### Advanced options

| Option | Default | Description |
|---|---|---|
| `-k, --kernel-config FILE` | | A custom JSON kernel configuration, used instead of `--pattern`'s preset ([`generate-config`](#generate-config)). |
| `-W, --win-size INT` | `auto` | Window size (width), in pixels, to use for the kernel when computing correlations. The pattern kernel will be resized to match this size, by linear interpolation. Must be odd. `auto` keeps the kernel's size. |
| `-i, --iterations INT` | `1` | How many iterations to perform after the first template-based pass. `auto` takes the configuration's. |
| `-w, --win-fmt FORMAT` | `json` | File format used to store individual windows around each pattern. Window order matches patterns inside the associated text file. |
| `-V, --tsvd` | | Enable kernel factorisation via truncated svd. Accelerates detection, at the cost of slight inaccuracies. Singular matrices are truncated to retain 99.9% of the information in the kernel. |
| `-T, --smooth-trend` | | Use isotonic regression when detrending to reduce noise at long ranges. Do not enable this for circular genomes. |
| `-N, --n-mads FLOAT` | `5` | Maximum number of median absolute deviations below the median of the bin sums distribution allowed to consider detectable bins. |
| `-S, --min-separation BP` | `auto` | Minimum distance required between patterns, in basepairs. If two patterns are closer than this distance in both axes, the one with the lowest score is discarded. |
| `-d, --dump DIR` | | Directory where to save matrix dumps during processing and detection. Each dump is saved as a compressed npz of a sparse matrix and can be loaded using `scipy.sparse.load_npz`. |
| `--no-plotting` | | Disable generation of pileup plots. |

### `quantify` { #quantify }

Compute pattern matching scores for a list of 2D coordinates on a Hi-C
matrix: the correlation of the pattern's kernel with the window around each
pair of positions. Useful to score the same positions on several samples,
or at features of interest such as ChIP-seq peaks
([Quantifying patterns at given positions](guides/quantification.md)).

```bash
chromosight quantify [OPTIONS] BED2D CONTACT_MAP PREFIX
chromosight quantify results/sample1_loops.tsv sample2.cool results/sample2_loops
```

| Argument | Description |
|---|---|
| `BED2D` | Tab-separated text file with columns chrom1, start1, end1, chrom2, start2, end2, and no header. Each line is a pair of positions (a pixel of the matrix). The output of `detect` is accepted too. |
| `CONTACT_MAP` | Path to the contact map, in cool format. |
| `PREFIX` | Common path prefix of the output files, to which each file adds its extension. Its directory must exist. |

It writes `PREFIX.tsv`, the windows (`PREFIX.json` or `PREFIX.npy`) and
`PREFIX.pdf`, as `detect` does ([File formats](formats.md#quantification)).

#### Basic options

| Option | Default | Description |
|---|---|---|
| `-P, --pattern NAME` | `loops` | Which pattern to quantify, with its preset configuration ([`list-kernels`](#list-kernels)). |
| `-z, --perc-zero PERCENT` | `auto` | Maximum percentage of empty (0) pixels in windows allowed to report patterns. |
| `-u, --perc-undetected PERCENT` | `auto` | Maximum percentage of non-detectable pixels (nan) in windows allowed to report patterns. |
| `-n, --norm MODE` | `auto` | Normalization / balancing behaviour, as for [`detect`](#detect). |
| `-s, --subsample NUMBER` | `no` | Subsample contacts from the matrix, as for [`detect`](#detect). |
| `-I, --inter` | | Also score the pairs of positions on two different chromosomes. Experimental, and memory-heavy. |
| `-t, --threads INT` | `1` | Number of CPUs to use in parallel. |

#### Advanced options

| Option | Default | Description |
|---|---|---|
| `-k, --kernel-config FILE` | | A custom JSON kernel configuration, used instead of `--pattern`'s preset. |
| `-W, --win-size INT` | `auto` | Window size (width), in pixels, as for [`detect`](#detect). |
| `-w, --win-fmt FORMAT` | `json` | File format used to store the window around each pair of positions. |
| `-V, --tsvd` | | Enable kernel factorisation via truncated svd, as for [`detect`](#detect). |
| `-N, --n-mads FLOAT` | `5` | Maximum number of median absolute deviations below the median of the bin sums distribution allowed to consider detectable bins. |
| `--no-plotting` | | Disable generation of pileup plots. |

### `report` { #report }

Write the report of a run of `detect` or `quantify`: its numbers for scripts,
its row of MultiQC's General Statistics table, and a page to read it with
([The report of a run](formats.md#the-report-of-a-run)). It reads the run's
outputs, and never runs it again. They do not record the run's options: give
`report` the `--pattern` or the `--kernel-config` that the run was given, and
it shows that configuration.

```bash
chromosight report [OPTIONS] PREFIX
chromosight report results/sample1_loops
chromosight report --pattern borders results/sample1_borders
multiqc results/
```

| Argument | Description |
|---|---|
| `PREFIX` | The prefix that `detect` or `quantify` was given. The report reads `PREFIX.tsv` and the windows, `PREFIX.json` or `PREFIX.npy`, and writes `PREFIX.report.txt`, `PREFIX.report_mqc.yaml` and `PREFIX.report.html` beside them. |

| Option | Default | Description |
|---|---|---|
| `-P, --pattern NAME` | `loops` | The pattern the run looked for, as `detect` or `quantify` was given it: the report shows its preset configuration. |
| `-k, --kernel-config FILE` | | The custom JSON kernel configuration the run used instead of a preset. |
| `--force` | | Replace the report that an earlier `chromosight report` wrote. Without it, an existing report is an error. |

### `generate-config` { #generate-config }

Generate pre-filled config files to use for `detect` and `quantify`
(`--kernel-config`): a JSON file of the analysis' parameters, and the kernel
matrices it points to, as tab-separated text files of numbers
([Generating custom patterns](guides/custom-patterns.md)).

```bash
chromosight generate-config [OPTIONS] PREFIX
chromosight generate-config --preset borders demo_pattern
chromosight generate-config --click sample1.cool --win-size 15 demo_manual
```

| Argument | Description |
|---|---|
| `PREFIX` | Path prefix for config files. If prefix is `a/b`, files `a/b.json` and `a/b.1.txt` will be generated. If a given pattern has N kernel matrices, N txt files are created, named `a/b.[1-N].txt`. |

| Option | Default | Description |
|---|---|---|
| `-e, --preset NAME` | `loops` | Generate a preset config for the given pattern ([`list-kernels`](#list-kernels)). |
| `-c, --click CONTACT_MAP` | | Show this contact map, and build the kernel from the windows around the pixels the user double-clicks. Warning: memory-heavy, reserve for small genomes or subsetted matrices. |
| `-n, --norm MODE` | `auto` | Normalization / balancing of `--click`'s map, as for [`detect`](#detect). |
| `-W, --win-size INT` | `auto` | Resize the kernels to this width, in pixels; with `--click`, the size of the windows recorded. Must be odd. |
| `-N, --n-mads FLOAT` | `5` | Detectable bins of `--click`'s map, as for [`detect`](#detect). |
| `-C, --chroms CHROMS` | | Comma-separated list of chromosome names. When used with `--click`, this will show each chromosome one by one instead of the whole genome. This is useful to reduce memory usage. |
| `-I, --inter` | | With `--click` and `--chroms`, also show the maps between two of the chromosomes. |
| `-t, --threads INT` | `1` | Number of CPUs to use in parallel, to balance `--click`'s map. |

### `list-kernels` { #list-kernels }

Prints information about the available kernels: their names, and on demand
their default parameters and matrices.

```bash
chromosight list-kernels [OPTIONS]
chromosight list-kernels --name loops --long
```

| Option | Default | Description |
|---|---|---|
| `--long` | | Show default parameters in addition to kernel names. |
| `--mat` | | Prints an ascii representation of the kernel matrix. |
| `--name NAME` | `all` | Only show information related to a particular kernel. |

### `test` { #test }

Download example data and run loop detection on it: a first look at a run,
and at its output files. It fetches `data_test/example.cool` from the
repository on GitHub, and writes `chromosight_test.tsv` and
`chromosight_test.json` in the current directory. It takes no option.

```bash
chromosight test
```
