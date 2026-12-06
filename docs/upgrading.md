# Upgrading

## To 1.7

Chromosight 1.7 computes and writes what 1.6 did, with the same commands,
options, defaults and files. What changes is around them.

### Python 3.10 or newer

1.7 needs Python 3.10 or newer. pip and conda keep installing 1.6.3 on
Python 3.6 to 3.9. Its dependencies now name the oldest versions that work
([`pyproject.toml`](https://github.com/koszullab/chromosight/blob/master/pyproject.toml)):
an environment pinned to older ones gets them upgraded.

### The command line

Its parser is now [rich-click](https://github.com/ewels/rich-click), instead of
docopt, which is no longer maintained. A command line that 1.6 ran runs the
same way, with these exceptions:

| Command line | 1.6 | 1.7 |
|---|---|---|
| A long option shortened, `--pat borders` | taken for `--pattern` | refused, with the full name suggested |
| An option before the command, `chromosight -t 2 detect …` | taken | refused: options go after the command |
| A command line the parser refuses | exit code 1 | exit code 2, with a message saying why |
| `chromosight` alone | prints the usage, exit code 1 | prints the help, exit code 2 |
| `chromosight detect --version` | prints the version | refused: `chromosight --version` prints it |
| An option given twice, `-t 1 -t 2` | refused | the last one wins |
| `--`, `detect -- map.cool out` | refused | ends the options |

`-h` is new, as a short `--help`, and each command's help lists its options
only, in groups. Scripts that check for exit code 1 after a refused command
line check for 2, or for any code other than 0.

### `chromosight report`

New: it reads a run of `detect` or `quantify` and writes its report, a page
and the numbers for scripts and for MultiQC
([The report of a run](formats.md#the-report-of-a-run)). It brings two new
dependencies, jinja2 and pyyaml.

### The documentation

It moved from Read the Docs to <https://koszullab.github.io/chromosight/>.

| Read the Docs | Here |
|---|---|
| the home page, `index.html` | [Home](index.md) |
| `TUTORIAL.html` | the guides: [Detecting patterns](guides/detection.md), [Quantifying patterns at given positions](guides/quantification.md), [Generating custom patterns](guides/custom-patterns.md) |
| `notebooks/g1_metaphase_yeast_example.html`, `notebooks/plot_output.html` | [Worked examples](guides/examples.md), which links to the notebooks |
| `api/modules.html`, `api/chromosight.html` | [Python API](api/chromosight.md) |
| `api/chromosight.cli.html` | [chromosight.cli](api/cli.md) |
| `api/chromosight.kernels.html` | [chromosight.kernels](api/kernels.md) |
| `api/chromosight.utils.html` | [chromosight.utils](api/utils.md) |
| `genindex.html`, `py-modindex.html`, and the source pages under `_modules/` | [Python API](api/chromosight.md), where each function shows its source |
| `search.html` | the search box, at the top of every page |

Sphinx projects that link to Chromosight's API with intersphinx point it at
`https://koszullab.github.io/chromosight/`, whose `objects.inv` lists the
modules and functions of the [Python API](api/chromosight.md).

### No Dockerfile

The repository's Dockerfile, which no release ever built, is gone. The
container image is BioContainers', built from the bioconda package
([Installation](installation.md)).
