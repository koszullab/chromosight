# Changelog

Every change a user can notice, by version, in
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/)'s format. Versions
follow [semantic versioning](https://semver.org).

## Unreleased

### Added

- **Release candidates**: a version can come first as `X.Y.ZrcN`
  (`bump-my-version bump --new-version X.Y.Zrc1`), on PyPI, where pip and uv
  install it only when asked (`pip install --pre chromosight`).
  ([#73](https://github.com/koszullab/chromosight/pull/73))

### Fixed

- `_normxcorr2_dense` no longer crashes with a broadcast `ValueError` when
  `missing_mask` is provided or an `AttributeError` when `full=True`,
  `missing_mask=None`, and `pval=True`.
- `ContactMap(..., detectable_bins=None)` now defers computing detectable bins
  until `create_mat()` loads the matrix instead of raising `AttributeError`.
- `detect`, `quantify`, and `HicGenome.normalize` now reuse and cleanly close a
  single `multiprocessing.Pool` via a context manager instead of leaking pools
  across kernels and iterations.
- Importing `chromosight.utils.detection` no longer suppresses all Python
  warnings process-wide.
- `zero_pad_sparse` now honors its `fmt` argument, and `crop_kernel` always
  returns odd dimensions when cropping even-sized kernels.

## [1.7.0] - 2026-12-06

### Breaking changes

- **Python 3.10 or newer.** Chromosight declared Python 3.6 and newer; it now
  declares 3.10 and newer, and is tested on 3.10 to 3.14. pip and conda keep
  installing 1.6.3 on Python 3.6 to 3.9.
  ([#71](https://github.com/koszullab/chromosight/pull/71))
- **The command line is parsed by rich-click, instead of docopt,** which is no
  longer maintained. The commands, their options, their defaults and their
  outputs are the same, but the parser is stricter: a long option must be
  written in full (`--pat` was taken for `--pattern`), and options go after
  the command (`chromosight -t 2 detect …` was taken). A command line it
  refuses exits with 2 instead of 1, and says why; `chromosight` alone
  prints the help and exits with 2; `--version` belongs to `chromosight`
  itself, not to its commands. An option given twice keeps its last value,
  and `--` ends the options. See [Upgrading](upgrading.md).
  ([#71](https://github.com/koszullab/chromosight/pull/71))

### Added

- **`chromosight report PREFIX`** reads the outputs of a run of `detect` or
  `quantify` and writes its report beside them: `PREFIX.report.txt`, every
  number of it for scripts; `PREFIX.report_mqc.yaml`, its row of MultiQC's
  General Statistics; and `PREFIX.report.html`, a page with the pileup, the
  kernel, the distributions of the scores and of the distances, and a table
  of the chromosomes. [File formats](formats.md#the-report-of-a-run)
  documents it. It brings two dependencies, jinja2 and pyyaml.
  ([#71](https://github.com/koszullab/chromosight/pull/71))
- **`-h`,** a short `--help`, on every command, whose help now lists its own
  options only, in groups. ([#71](https://github.com/koszullab/chromosight/pull/71))
- **The documentation's new site,** <https://koszullab.github.io/chromosight/>,
  built with zensical: guides from the tutorial, a reference of the command
  line and of every file Chromosight reads and writes, the Python API, and a
  page on upgrading. It replaces Read the Docs.
  ([#71](https://github.com/koszullab/chromosight/pull/71))

### Changed

- **Dependencies name the oldest versions that work:** those that install
  on Python 3.10 and pass the tests, found by testing them. numpy 1.21.2,
  pandas 1.3.3, scipy 1.7.2 (1.3 before, which lacks the
  `median_abs_deviation` Chromosight calls), matplotlib 3.5,
  scikit-learn 1.0.2, cooler 0.8.2, jsonschema 3.1, click 8.0 and
  rich-click 1.9.
  ([#71](https://github.com/koszullab/chromosight/pull/71))
- **The package is built with hatchling from `pyproject.toml`,** in a `src/`
  layout, instead of `setup.py`: `pip install .` builds it, and
  `python setup.py …` no longer does. The wheel holds the same modules,
  kernels and logo, and the sdist the test data.
  ([#71](https://github.com/koszullab/chromosight/pull/71))

### Removed

- **The Dockerfile,** which no release built. The container image is
  BioContainers', from the bioconda package.
  ([#71](https://github.com/koszullab/chromosight/pull/71))
- **docopt,** for rich-click; and `--verbose`, which 1.6's help listed but its
  parser refused. ([#71](https://github.com/koszullab/chromosight/pull/71))

### Fixed

- `detect` and `quantify` no longer stop with a `TypeError` under pandas 3,
  when they split the map into sub-matrices.
  ([#70](https://github.com/koszullab/chromosight/pull/70))
- Under pandas 3, `detect` writes the patterns' scores, and so keeps the
  better-scored of two neighbouring patterns; `quantify` writes the scores
  and p-values; and a BED2D pair written right end first is read the right
  way round. pandas 3's copy-on-write ignored the chained assignments that
  set them. ([#71](https://github.com/koszullab/chromosight/pull/71))
- Under pandas 3, `detect --inter` writes its p-values and q-values with 10
  decimals, as under pandas 2.
  ([#71](https://github.com/koszullab/chromosight/pull/71))

## [1.6.3] - 2022-10-05

### Fixed

- Runs with SciPy 1.9 and later: the median absolute deviation comes from
  `scipy.stats.median_abs_deviation`, which replaced
  `median_absolute_deviation`.

## [1.6.2] - 2022-05-21

### Added

- Python 3.10; the classifiers name 3.8 to 3.10.

### Fixed

- Patterns without a p-value are filtered out with recent pandas.

### Removed

- The bedGraph2 format from `chromosight --help`, which no longer read it.

## [1.6.1] - 2021-06-21

### Added

- Two presets, `stripes_left` and `stripes_right`.

## [1.6.0] - 2021-06-16

### Added

- `generate-config --chroms`: with `--click`, shows the chromosomes one at a
  time instead of the whole genome, which uses less memory; with `--inter`,
  the maps between two of them too.

## [1.5.1] - 2021-05-05

### Changed

- Python API: `chromosight.utils.detection.picker` is now `pick_foci`, with a
  `min_size` argument.

## [1.5.0] - 2021-04-09

### Fixed

- `quantify` keeps the best score of every kernel of the configuration, not
  the first kernel's only.

## [1.4.1] - 2021-02-16

### Fixed

- No missing p-values from empty windows.

## [1.4.0] - 2021-02-15

### Changed

- The license is MIT; it was GPLv3.
- Matching is faster with a kernel that is not square.
- `quantify` skips the chromosomes without positions.

### Fixed

- Spurious missing values in the maps between two chromosomes.

### Removed

- The script that scored detections against simulations, now in
  [chromosight_analyses_scripts](https://github.com/koszullab/chromosight_analyses_scripts).

## [1.3.3] - 2020-10-08

### Added

- `quantify --threads`, as `detect` has.

## [1.3.2] - 2020-10-08

### Changed

- `--norm auto|raw|force` replaces `--force-norm`: `raw` matches the
  unbalanced map.
- Outliers are set to 1 instead of 0 when detrending.
- The paths of the output files are logged.

### Fixed

- Chromosome names that look like numbers, in BED2D files, are read as text.

## [1.3.1] - 2020-09-02

### Fixed

- The package holds the logo that `--version` shows.

## [1.3.0] - 2020-09-02

### Added

- `chromosight.kernels`: the presets, from Python.
- `--version` shows the logo, in ASCII art; `list-kernels --mat` fits the
  terminal's width.

### Changed

- Python API: `chromosight.utils.plotting.plot_whole_matrix` takes cooler's
  range selectors.

## [1.2.1] - 2020-08-05

### Fixed

- `quantify` with pandas 1.1.

## [1.2.0] - 2020-07-30

### Changed

- The outputs are named after a prefix, the last argument: `PREFIX.tsv`,
  `PREFIX.json` and `PREFIX.pdf`, instead of the pattern's name in an output
  directory. The prefix's directory must exist.

### Fixed

- `chromosight test` keeps its output files.

## [1.1.4] - 2020-06-25

### Fixed

- The API documentation.

## [1.1.3] - 2020-06-24

### Fixed

- A BED2D pair whose second position comes first has its ends swapped too.
- The plots in Jupyter.

## [1.1.2] - 2020-05-15

### Fixed

- `quantify --win-size` with a larger window no longer trims the maps too
  much.

## [1.1.1] - 2020-05-14

### Changed

- The `loops` preset's threshold is 0.3 (0.5 before); `loops_small` looks from
  20 kb from the diagonal (10 kb before).

### Fixed

- Detectable bins: explicit zeros no longer count, and a bin at the
  threshold passes.

## [1.1.0] - 2020-05-08

### Added

- `max_perc_zero` and `max_perc_undetected` in configurations, and
  `--perc-zero` (`-z`) and `--perc-undetected` (`-u`).

### Fixed

- Correlations overestimated on the diagonal.
- A crash computing p-values on maps without missing bins.
- `quantify` gives no p-value or q-value to a pair it cannot score.

## [1.0.0] - 2020-05-04

### Changed

- `--full` goes: it is always on.
- Detrending and pileups use the mean instead of the median.
- The `loops` preset allows 30 % of undetectable pixels (10 % before).
- `quantify` keeps negative correlations, and mirrors the pileup of a
  pattern on the diagonal.

### Removed

- The bedGraph2 input format.

## 0.0.2 to 0.9.9 - 2019-11-18 to 2020-04-20

Pre-releases, on [PyPI](https://pypi.org/project/chromosight/#history),
which developed the method and its command line; their tags hold their
code.
