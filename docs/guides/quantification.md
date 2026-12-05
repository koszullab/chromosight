# Quantifying patterns at given positions

`chromosight quantify` scores a pattern at the positions it is given,
instead of searching for it: the Pearson correlation of the pattern's kernel
with the window of the map around each pair of positions. It scores the same
positions on several samples, or at features of interest such as ChIP-seq
peaks or genes.

## The positions

A BED2D file: tab-separated, without a header, a pair of positions per line,
in its first six columns: `chrom1 start1 end1 chrom2 start2 end2`
([File formats](../formats.md#bed2d)). The table that `chromosight detect`
writes is one too. Each pair is scored at the middle of its two intervals.

## A sample, at another sample's patterns

The loops found in `sample1`, scored in `sample2`:

```bash
chromosight quantify results/sample1_loops.tsv sample2.cool results/sample2_loops
```

and its borders:

```bash
chromosight quantify --pattern borders results/sample1_borders.tsv sample2.cool results/sample2_borders
```

Each writes the table (`results/sample2_loops.tsv`), the windows
(`results/sample2_loops.json`) and their pileup (`results/sample2_loops.pdf`),
as `detect` does ([File formats](../formats.md#quantification)). A pair whose
window has too many empty or undetectable pixels (`--perc-zero`,
`--perc-undetected`) keeps an empty score.

A score depends on the coverage of the map: scores compare between maps of
the same number of contacts. `cooler info sample1.cool` gives a map's
(`sum`), and `--subsample` brings a deeper map down to it:

```bash
chromosight quantify --subsample 5862820 positions.bed2d sample2.cool results/sample2_loops
```

## Features of interest

[BEDtools](https://github.com/arq5x/bedtools2) makes a BED2D file from a BED
file. All the pairs of cohesin peaks between 20 kb and 1 Mb apart, on the
same chromosome:

```bash
MINDIST=20000
MAXDIST=1000000
bedtools window -a cohesin_peaks.bed -b cohesin_peaks.bed -w $MAXDIST \
    | awk -vmdist=$MINDIST '$1 == $4 && ($5 - $2) >= mdist {print}' \
    | sort -k1,1 -k2,2n -k4,4 -k5,5n \
    > cohesin_combinations_20kb_1Mb.bed2d
```

A pattern that sits on the diagonal, such as a border or a hairpin, is
scored at each peak paired with itself:

```bash
paste cohesin_peaks.bed cohesin_peaks.bed > cohesin_combinations_0.bed2d
```

[Worked examples](examples.md) compares the loops of two conditions this
way, from the scoring to the analysis.
