# Why Chromosight?

Chromosomes fold into structures, such as loops between two loci or domains
that interact within themselves, which draw patterns on Hi-C contact maps.
Chromosight finds those patterns the way computer vision finds an object in
a picture: it matches a template of the pattern, its kernel, against the map
([Concepts](concepts.md)).

## What it does

- **Any pattern.** Loops, domain borders, hairpins, stripes and centromeres
  come as presets, and a pattern of your own is a kernel and a few values
  away: written by hand, or picked on the map with the mouse
  ([Generating custom patterns](guides/custom-patterns.md)).
- **Any genome.** The paper shows it on bacteria, viruses, yeasts and
  mammals, with the same method and its default values.
- **No training.** A pattern needs its kernel, not a set of annotated
  examples.
- **Search, or score.** `detect` finds the patterns; `quantify` scores the
  positions you give it, such as the same loops in several samples, or the
  pairs of ChIP-seq peaks ([Quantifying patterns at given positions](guides/quantification.md)).
- **One score, from -1 to 1,** the same for every pattern: the Pearson
  correlation of the window with the kernel.

The [paper](citation.md) compares it with other methods, on simulated and
real data.

## When to use something else

- A **significance** for each loop: Chromosight's p-values rank its
  patterns, but its windows' pixels are not independent, and they are no
  criterion to filter on. Callers built on a statistical model of the local
  enrichment, such as cooltools' `dots` or Juicer's HiCCUPS, give one.
- A **profile along the genome**, rather than positions: insulation scores
  for domains, eigenvectors for compartments (cooltools).
- Maps that are not in the cool format, or have bins of unequal sizes:
  Chromosight reads cool files with bins of one size, to which most formats
  convert ([Detecting patterns](guides/detection.md#the-contact-map)).
