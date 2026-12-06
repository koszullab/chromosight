# Quickstart

A first run, on the test data, in a few commands. Install Chromosight first
([Installation](installation.md)).

## The test run

```bash
chromosight test
```

downloads the test map, `example.cool` (three chromosomes, 720 kb in bins of
1 kb), detects its loops, and writes them in the current directory:
`chromosight_test.tsv` and `chromosight_test.json`.

## A run of your own

The same map, kept this time:

```bash
curl -LO https://raw.githubusercontent.com/koszullab/chromosight/master/data_test/example.cool
mkdir results
chromosight detect example.cool results/example_loops
```

`detect` prints the values it takes from the loops' configuration, then its
progress, and writes in `results/`:

| File | What it holds |
|---|---|
| `example_loops.tsv` | a loop per row: its coordinates, its bins and its score |
| `example_loops.json` | the window of the map around each loop |
| `example_loops.pdf` | the pileup of those windows: their mean |

The table starts:

| chrom1 | start1 | end1 | chrom2 | start2 | end2 | bin1 | bin2 | kernel_id | iteration | score | pvalue | qvalue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chr1 | 1000 | 2000 | chr1 | 34000 | 35000 | 1 | 34 | 0 | 0 | 0.4897931412 | 0.0000000001 | 0.0000000001 |

A loop's score is the Pearson correlation of the loop kernel with the window
of the map around it, from -1 to 1 ([Concepts](concepts.md)).
[File formats](formats.md#detection) describes every column.

## Its report

```bash
chromosight report results/example_loops
```

writes `results/example_loops.report.html`, a page to read the run with,
beside the same numbers for scripts and for MultiQC
([The report of a run](formats.md#the-report-of-a-run)).

## Next

- [Detecting patterns](guides/detection.md): other patterns, and the options
  that matter most.
- [Quantifying patterns at given positions](guides/quantification.md): the
  same positions, scored on several samples.
- [Generating custom patterns](guides/custom-patterns.md).
- [The command line](cli.md): every command, and every option.
