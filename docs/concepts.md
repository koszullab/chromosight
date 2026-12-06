# Concepts

The ideas Chromosight is built on, and the words this documentation uses for
them. The [paper](citation.md) describes the method in full.

## Contact maps

A Hi-C contact map counts the contacts between every two places of a genome.
Its rows and its columns are **bins**, stretches of the genome of one size,
its **resolution**; a **pixel** holds the contacts between the bin of its row
and the bin of its column. The map is symmetric, and its **diagonal** holds
the contacts of each bin with itself and its neighbours: the distance from
the diagonal is a distance along the chromosome.

Chromosight works on the map chromosome by chromosome, and on the map between
two chromosomes with `--inter`. Before it looks for patterns, it:

- **balances** the map, evening out the coverage of the bins with the
  weights its cool file stores (`--norm`);
- leaves out the bins too poorly covered to be read, more than `--n-mads`
  median absolute deviations below the median: their pixels are
  **undetectable**, as opposed to **empty** pixels, which are zero;
- **detrends** the map within a chromosome: it divides each pixel by the mean
  of the pixels at the same distance from the diagonal, so that what stands
  out is what the decay of contacts with distance does not explain
  (`--smooth-trend` smooths that mean).

## Patterns and kernels

A **pattern** is a shape that recurs on contact maps, and says something about
the chromosomes' folding. A **kernel** is a small matrix that looks like the
pattern: its typical window. Chromosight's presets
(`chromosight list-kernels`) are:

| Pattern | What it is |
|---|---|
| `loops` | a dot off the diagonal: two loci that meet more often than their distance predicts |
| `loops_small` | the same, with a smaller kernel: 7 bins wide instead of 17 |
| `borders` | the boundary between two domains, on the diagonal |
| `hairpins` | a fold of the chromosome on itself: a line across the diagonal |
| `centromeres` | the contacts of two centromeres, on the map between two chromosomes (`--inter`) |
| `stripes_left`, `stripes_right` | a line along a row, or along a column, off the diagonal: a locus in contact with a whole stretch of the chromosome |

A pattern's **configuration** gives its kernels and the values a run takes for
its options: how far from the diagonal to look (`min_dist`, `max_dist`), the
score a pattern must reach (`pearson`), how close two patterns may be
(`min_separation`), and the share of empty or undetectable pixels a window may
have (`max_perc_zero`, `max_perc_undetected`). A configuration of your own
replaces the preset's ([Generating custom patterns](guides/custom-patterns.md)).

## Template matching

Chromosight slides the kernel along the map, and computes at each pixel the
Pearson correlation of the kernel with the **window** of the map around it, a
piece of the map of the kernel's size. Its **score** goes from -1 to 1: the
more the window looks like the kernel, the higher.

`chromosight detect` keeps the pixels whose score reaches the threshold
(`--pearson`), and takes the best pixel of each group of neighbours: a
**pattern**. It drops the patterns whose window has too many empty or
undetectable pixels, and of two patterns closer than the minimum separation,
keeps the better one. With `--iterations`, it then looks again with the
pileup of what it found as the kernel. A configuration with several kernels
is matched with each, and the patterns of all are reported.

`chromosight quantify` skips the search: it scores the pairs of positions it
is given, and keeps every one, with an empty score when its window cannot be
read.

## Outputs

A run writes a **table** of patterns, their coordinates and their scores; the
**windows** around them, in the table's order; and their **pileup**, the mean
of the windows, which shows what the patterns look like together
([File formats](formats.md)). Each pattern also has a **p-value**, from the
test of its correlation, and a **q-value**, corrected for multiple testing
(Benjamini-Hochberg). They rank patterns; they are no criterion to filter them
on, because the pixels of a window are not independent.

`chromosight report` reads those outputs back, and writes the **report** of
the run: its numbers, its row of MultiQC's General Statistics, and a page to
read it with ([The report of a run](formats.md#the-report-of-a-run)).
