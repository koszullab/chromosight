# Chromosight

<img src="docs/logo/chromosight.gif" alt="animated logo" width="200"/>

[![PyPI](https://img.shields.io/pypi/v/chromosight)](https://pypi.org/project/chromosight/)
[![Python versions](https://img.shields.io/pypi/pyversions/chromosight)](https://pypi.org/project/chromosight/)
[![bioconda](https://img.shields.io/conda/vn/bioconda/chromosight)](https://anaconda.org/bioconda/chromosight)
[![CI](https://github.com/koszullab/chromosight/actions/workflows/ci.yml/badge.svg)](https://github.com/koszullab/chromosight/actions/workflows/ci.yml)
[![Docs](https://github.com/koszullab/chromosight/actions/workflows/docs.yml/badge.svg)](https://koszullab.github.io/chromosight/)
[![Codecov](https://codecov.io/gh/koszullab/chromosight/branch/master/graph/badge.svg)](https://codecov.io/gh/koszullab/chromosight)
[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41467--020--19562--7-blue)](https://doi.org/10.1038/s41467-020-19562-7)
[![License](https://img.shields.io/pypi/l/chromosight)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Detect loops (and other patterns) in Hi-C contact maps. Chromosight finds
them the way computer vision finds an object in a picture: it matches a
template of the pattern against the map. Loops, domain borders, hairpins,
stripes and centromeres come as presets, and a pattern of your own is a
kernel away; `quantify` scores the positions you give it, on any genome.

## Install

```bash
pip install chromosight
```

```bash
conda install -c conda-forge -c bioconda chromosight
```

## Quick start

```bash
chromosight test                                  # a first run, on the test data
chromosight detect -t 8 sample1.cool results/sample1_loops
chromosight detect --pattern borders sample1.cool results/sample1_borders
chromosight quantify results/sample1_loops.tsv sample2.cool results/sample2_loops
chromosight report results/sample1_loops          # its report, for MultiQC too
```

## Documentation

<https://koszullab.github.io/chromosight/>: [installation](https://koszullab.github.io/chromosight/installation/),
[quick start](https://koszullab.github.io/chromosight/quickstart/), [the command line](https://koszullab.github.io/chromosight/cli/)
and [how to cite Chromosight](https://koszullab.github.io/chromosight/citation/).

The paper, [Computer vision for pattern detection in chromosome contact maps](https://doi.org/10.1038/s41467-020-19562-7)
(*Nature Communications*, 2020), and the
[scripts of its analyses](https://github.com/koszullab/chromosight_analyses_scripts).
Questions from earlier users are in the
[issues](https://github.com/koszullab/chromosight/issues?q=label%3Aquestion).
