# Detecting patterns

`chromosight detect` scans a Hi-C contact map for a pattern, chromatin loops
by default, and reports where it finds it. It slides the pattern's kernel, a
small matrix that looks like the pattern, along the map, and keeps the places
where the two correlate best ([Concepts](../concepts.md)).

## The contact map

Chromosight reads contact maps in the
[cool format](https://open2c.github.io/cooler/), with bins of equal size. One
resolution of a multi-resolution file is given as cooler names it:
`sample1.mcool::/resolutions/5000`.

Other formats convert to cool:

- `.hic`, HOMER and HiC-Pro matrices, with HiCExplorer's
  [hicConvertFormat](https://hicexplorer.readthedocs.io/en/latest/content/tools/hicConvertFormat.html),
  or [hic2cool](https://github.com/4dn-dcic/hic2cool) for `.hic`;
- bedGraph2 files, with cooler itself
  ([`cooler load`](https://cooler.readthedocs.io/en/latest/cli.html#cooler-load)):

    ```bash
    cooler load -f bg2 chrom.sizes:5000 in.bg2.gz out.cool
    ```

`detect` balances the map with the weights its cool file stores, and
computes and stores them in the file when it has none (`--norm`, on
[the command line](../cli.md#detect)): give it a copy of a file that must not
change.

## Loops

```bash
chromosight detect -t 12 sample1.cool results/sample1_loops
```

runs on 12 threads, and writes in `results/`:

- `sample1_loops.tsv`, a loop per row: its coordinates and its score, the
  Pearson correlation of the loop kernel with the window of the map around
  it, from -1 to 1;
- `sample1_loops.json`, those windows, in the same order;
- `sample1_loops.pdf`, their pileup: the mean of the windows.

[File formats](../formats.md#detection) describes each. The run prints on
stderr the values it takes from the pattern's configuration, then its
progress.

## Other patterns

`--pattern` picks another of the presets: `borders`, `centromeres`,
`hairpins`, `loops`, `loops_small`, `stripes_left` or `stripes_right`.

```bash
chromosight detect --pattern borders -t 12 sample1.cool results/sample1_borders
```

writes the borders, their windows and their pileup in
`results/sample1_borders.tsv`, `.json` and `.pdf`.

`chromosight list-kernels` lists the presets; `--long` adds their parameters,
and `--mat` draws their kernels. A pattern of your own is given to
`--kernel-config` ([Generating custom patterns](custom-patterns.md)).

## The options that matter most

Each preset sets defaults that suit its pattern, and an option replaces one
for a run:

- `--min-dist` and `--max-dist`: how far from the diagonal to look, in base
  pairs. For loops, the smallest and the largest loop, from one anchor to the
  other. A larger `--max-dist` costs time and memory.
- `--pearson`: the detection threshold. A lower one finds more patterns, and
  more false ones. A very low one may find fewer: neighbouring patterns then
  merge into one.
- `--perc-zero`: the share of empty pixels a window may have. With a low
  coverage, raising it may improve the results.
- `--threads`: the CPUs to use.

Loops between 20 kb and 200 kb, on 8 threads:

```bash
chromosight detect --threads 8 --min-dist 20000 --max-dist 200000 sample1.cool results/sample1_loops
```

[The command line](../cli.md#detect) lists every option.

## Comparing samples

A score depends on the coverage of the map. `--subsample` brings maps to the
same number of contacts before they are scored: `cooler info sample1.cool`
gives a map's number of contacts (`sum`). To compare samples at the same
positions, score them all with `chromosight quantify`
([Quantifying patterns at given positions](quantification.md)).

## The report of a run

```bash
chromosight report results/sample1_loops
chromosight report --pattern borders results/sample1_borders
multiqc results/
```

`chromosight report` reads a run's outputs, and writes beside them its
numbers (`sample1_loops.report.txt`), its row of MultiQC's General Statistics
(`sample1_loops.report_mqc.yaml`), and a page to read it with
(`sample1_loops.report.html`): the pileup beside the kernel, the distribution
of the scores and of the distances, and a table of the chromosomes. It is
given the `--pattern` or the `--kernel-config` that the run was given.
[File formats](../formats.md#the-report-of-a-run) documents every number.

## p-values

The table's p-values and q-values rank the patterns; they are no criterion
to filter them on. They come from a test of the Pearson correlation, which
assumes the pixels of a window are independent, and they are not.
