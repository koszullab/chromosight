# Worked examples

Two notebooks show Chromosight on real data, from its command line to an
analysis of its outputs in Python. GitHub shows them with their figures; to
run them, clone the repository and start Jupyter in `docs/notebooks/`, where
their data are.

## Comparing loops between two conditions

[Example use of `chromosight quantify`](https://github.com/koszullab/chromosight/blob/master/docs/notebooks/g1_metaphase_yeast_example.ipynb)
compares the chromatin loops of *S. cerevisiae* cells arrested in G1 and in
metaphase, at the pairs of cohesin (RAD21) peaks 10 kb to 50 kb apart, on
maps at 2 kb. It brings both maps to the same coverage (`--subsample`),
scores the pairs (`chromosight quantify`), then compares the two conditions:
the distributions of their scores, their pileups, Chromosight's score beside
a corner score, and the loops' footprints. Its appendix makes the BED2D file
from the peaks' BED file.

## Plotting Chromosight's output

[Plotting chromosight's output](https://github.com/koszullab/chromosight/blob/master/docs/notebooks/plot_output.ipynb)
draws the loops, borders and hairpins that `chromosight detect` finds in
`data_test/example.cool` on the map, the whole genome and a region of it,
then the distribution of their scores, the windows of the best loops, and
their pileup again with Chromosight's functions.

## The paper's analyses

The scripts behind the analyses of the
[paper](../citation.md) are in their own repository,
[koszullab/chromosight_analyses_scripts](https://github.com/koszullab/chromosight_analyses_scripts).
