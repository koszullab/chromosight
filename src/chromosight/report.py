"""The report of a run of ``chromosight detect`` or ``chromosight quantify``.

``chromosight report PREFIX`` reads what the run left beside ``PREFIX``, and
never runs it again (CONVENTIONS.md § 12):

- ``PREFIX.tsv``, the patterns, their coordinates and their scores;
- ``PREFIX.json`` or ``PREFIX.npy``, the window of the matrix around each
  pattern, which the pileup averages, as the run's ``PREFIX.pdf`` does.

The run's options are not among its outputs. The report shows the
configuration of the pattern it is told, ``--pattern``'s preset or the file
given to ``--kernel-config``, whose values the run's options (``--pearson``,
``--min-dist``, …) may have overridden.

:func:`collect` gathers the report: its sections, each a key and its value
per line, its table of chromosomes, and the plots of its page. chromokit's
report kit (``chromosight._report``) writes it beside the run's outputs, named
after the prefix's last part, the sample:

- ``<sample>.report.txt``, every number of the report, for scripts, which
  :func:`read_report` reads back;
- ``<sample>.report_mqc.yaml``, the run's row of MultiQC's General
  Statistics table;
- ``<sample>.report.html``, a page to read the run with.

The report's format is :data:`FORMAT_VERSION`: a key, a column, a unit or a
MultiQC column that changes or goes raises it; one that comes does not.
``docs/formats.md`` documents every key.
"""

import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

#: The version of the format of report.txt and report_mqc.yaml.
FORMAT_VERSION = 1

#: Where the report's keys are documented.
DOCS = "https://koszullab.github.io/chromosight/formats/#the-report-of-a-run"

#: The page's template, which extends the kit's base.
TEMPLATE = Path(__file__).resolve().parent / "templates" / "report.html.j2"

#: chromosight's columns in MultiQC's General Statistics table, which are
#: also the cards of the page's overview: (key, section, pconfig).
MQC_COLUMNS = (
    (
        "patterns",
        "patterns",
        {
            "title": "Patterns",
            "description": (
                "Patterns that chromosight detect found, or positions that "
                "chromosight quantify scored"
            ),
            "format": "{:,.0f}",
            "min": 0,
        },
    ),
)

#: The columns of a run's PREFIX.tsv that the report reads: detect's table
#: has kernel_id and iteration besides.
TABLE_COLUMNS = (
    "chrom1",
    "start1",
    "end1",
    "chrom2",
    "start2",
    "end2",
    "bin1",
    "bin2",
    "score",
    "pvalue",
    "qvalue",
)

#: The columns of the table of chromosomes.
CHROMOSOME_COLUMNS = (
    "chrom",
    "patterns",
    "inter_patterns",
    "score_median",
    "distance_median_bp",
)

#: The formats of the windows, as --win-fmt names them.
WINDOW_FORMATS = ("json", "npy")


class Collected(NamedTuple):
    """The report of a run, and what its page takes besides.

    Attributes
    ----------
    report : chromosight._report.Report
        The report: its sections and its table.
    figures : dict
        The page's plots, by the id of their place in it.
    inputs : dict
        What the page's header names: the run's table and windows.
    links : dict
        The run's outputs that the page lists, beside it.
    """

    report: object
    figures: dict
    inputs: dict
    links: dict


def tool():
    """Chromosight, as its reports name it: its version, the report's
    format, its MultiQC column and its page's template."""
    from chromosight._report import Tool
    from chromosight.version import __version__

    return Tool(
        name="chromosight",
        version=__version__,
        format_version=FORMAT_VERSION,
        columns=MQC_COLUMNS,
        description="chromosight runs: the patterns each found or scored",
        docs=DOCS,
        template=TEMPLATE,
    )


def report_paths(prefix):
    """The files of the report of the run at prefix, beside its outputs: its
    report.txt, its page and its report_mqc.yaml, in that order."""
    from chromosight._report import report_files

    folder = os.path.dirname(os.fspath(prefix))
    return [
        os.path.join(folder, name) for name in report_files(_sample(prefix))
    ]


def _sample(prefix):
    """The sample's name: the prefix's last part."""
    sample = os.path.basename(os.fspath(prefix))
    if not sample:
        raise ValueError(
            f"{prefix} ends with a separator: give the prefix that detect "
            "or quantify was given, without one"
        )
    return sample


def _number(value):
    """A value of the table as a Python number: None for a missing one, an
    integer as an int."""
    if value is None:
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return int(number) if number.is_integer() else number


def _percent(value):
    """A percent of the configuration as a float, which report.txt writes
    with 2 decimals; None for a missing one."""
    number = _number(value)
    return None if number is None else float(number)


def _rounded(value, digits=4):
    """A float to digits decimals; None for a missing one."""
    number = _number(value)
    return None if number is None else round(float(number), digits)


def _median_bp(values):
    """The median of distances, to the base pair; None for none."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return round(float(np.median(values)))


def read_table(path):
    """A run's PREFIX.tsv, as detect or quantify writes it.

    Raises
    ------
    ValueError
        If it lacks a column of :data:`TABLE_COLUMNS`.
    """
    table = pd.read_csv(path, sep="\t", dtype={"chrom1": str, "chrom2": str})
    missing = [name for name in TABLE_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(
            f"{path} is not the table of a run of chromosight detect or "
            f"quantify: it has no column {', '.join(missing)}"
        )
    return table


def find_windows(prefix):
    """The windows of the run at prefix: their file, their format and the
    3D array of them (windows, rows, columns), PREFIX.json or PREFIX.npy as
    --win-fmt chose; the newer of the two when both are there. (None, None,
    None) when neither is."""
    found = [
        (f"{os.fspath(prefix)}.{fmt}", fmt)
        for fmt in WINDOW_FORMATS
        if os.path.exists(f"{os.fspath(prefix)}.{fmt}")
    ]
    if not found:
        return None, None, None
    path, fmt = max(found, key=lambda each: os.path.getmtime(each[0]))
    if fmt == "npy":
        windows = np.load(path)
    else:
        with open(path, encoding="utf-8") as handle:
            stored = json.load(handle)
        windows = np.array(
            [stored[str(index)] for index in range(len(stored))], dtype=float
        )
    return path, fmt, windows


def load_config(pattern="loops", kernel_config=None):
    """The kernel configuration of a run: the file given to --kernel-config,
    or else --pattern's preset.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the pattern has no preset, or the file is not a configuration.
    """
    from jsonschema import ValidationError

    import chromosight.kernels as ck
    from chromosight.utils.io import load_kernel_config

    if kernel_config is not None:
        if not os.path.exists(kernel_config):
            raise FileNotFoundError(
                f"{kernel_config}: no such kernel configuration"
            )
        try:
            return load_kernel_config(kernel_config, custom=True)
        except ValidationError as error:
            raise ValueError(
                f"{kernel_config} is not a kernel configuration: "
                f"{error.message}"
            ) from error
    if pattern not in ck.kernel_names:
        raise ValueError(
            f"no preset configuration for the pattern {pattern}: "
            f"{', '.join(sorted(ck.kernel_names))} (chromosight list-kernels)"
        )
    return load_kernel_config(pattern, custom=False)


def pileup(windows, cfg):
    """The pileup of the windows, as the run's PREFIX.pdf draws it: their
    mean, pixel by pixel, mirrored across the diagonal for a pattern that
    sits on it (a configuration whose max_dist is 0)."""
    from chromosight.utils.detection import pileup_patterns

    with warnings.catch_warnings():
        # A pixel missing from every window: its mean is NaN.
        warnings.simplefilter("ignore", RuntimeWarning)
        piled = pileup_patterns(windows)
    if not cfg["max_dist"]:
        piled = np.nan_to_num(piled)
        piled += np.transpose(piled) - np.diag(np.diag(piled))
    return piled


def chromosomes(table):
    """The table of chromosomes: for each chromosome with a pattern, in the
    genome's order (its first bin), its patterns between two of its loci,
    its patterns with another chromosome, and the median score and distance
    of the former."""
    intra = table[table["chrom1"] == table["chrom2"]]
    inter = table[table["chrom1"] != table["chrom2"]]
    anchors = pd.concat(
        [
            table[["chrom1", "bin1"]].set_axis(["chrom", "bin"], axis=1),
            table[["chrom2", "bin2"]].set_axis(["chrom", "bin"], axis=1),
        ]
    )
    order = (
        anchors.groupby("chrom", sort=False)["bin"]
        .min()
        .sort_values(kind="stable")
    )
    rows = []
    for chrom in order.index:
        own = intra[intra["chrom1"] == chrom]
        scores = own["score"].dropna()
        rows.append(
            {
                "chrom": chrom,
                "patterns": len(own),
                "inter_patterns": int(
                    ((inter["chrom1"] == chrom) | (inter["chrom2"] == chrom))
                    .astype(int)
                    .sum()
                ),
                "score_median": (
                    _rounded(scores.median()) if len(scores) else None
                ),
                "distance_median_bp": _median_bp(
                    (own["start2"] - own["start1"]).abs()
                ),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(CHROMOSOME_COLUMNS))


def collect(prefix, pattern="loops", kernel_config=None):
    """Gather the report of the run at prefix.

    Parameters
    ----------
    prefix : str
        The prefix that detect or quantify was given: the report reads
        PREFIX.tsv, and the windows, PREFIX.json or PREFIX.npy.
    pattern : str
        The pattern the run looked for, whose preset configuration the
        report shows.
    kernel_config : str
        The custom configuration the run used instead, if any.

    Returns
    -------
    Collected
        The report, the plots of its page, its header's inputs and the
        outputs it links to.

    Raises
    ------
    FileNotFoundError
        If PREFIX.tsv, or the configuration, does not exist.
    ValueError
        If PREFIX.tsv is not a run's table, or the configuration is not one.
    """
    from chromosight._report import Report, report_section

    prefix = os.fspath(prefix)
    sample = _sample(prefix)
    table_path = f"{prefix}.tsv"
    if not os.path.exists(table_path):
        raise FileNotFoundError(
            f"{table_path}: no such file. Give the prefix that detect or "
            "quantify was given"
        )
    cfg = load_config(pattern, kernel_config)
    table = read_table(table_path)
    windows_path, windows_format, windows = find_windows(prefix)
    if windows is not None and (
        windows.ndim != 3 or windows.shape[0] != len(table)
    ):
        if len(table):
            sys.stderr.write(
                f"{windows_path} does not hold one window per pattern of "
                f"{table_path}: the report shows no pileup\n"
            )
        windows = None

    detected = {"kernel_id", "iteration"} <= set(table.columns)
    intra = table[table["chrom1"] == table["chrom2"]]
    scores = table["score"].dropna()
    distances = (intra["start2"] - intra["start1"]).abs()
    kernel = np.asarray(cfg["kernels"][0], dtype=float)
    sections = {
        "report": report_section(
            tool(),
            sample,
            {"table": table_path, "windows": windows_path},
        ),
        "run": {
            "command": "detect" if detected else "quantify",
            "pattern": cfg["name"],
            "kernel_config": kernel_config,
            "windows_format": windows_format,
            "window_bins": windows.shape[2] if windows is not None else None,
        },
        "kernel": {
            "kernels": len(cfg["kernels"]),
            "kernel_bins": kernel.shape[1],
            "resolution_bp": _number(cfg["resolution"]),
            "min_dist_bp": _number(cfg["min_dist"]),
            "max_dist_bp": _number(cfg["max_dist"]),
            "min_separation_bp": _number(cfg["min_separation"]),
            "max_iterations": _number(cfg["max_iterations"]),
            "max_perc_zero_pct": _percent(cfg.get("max_perc_zero")),
            "max_perc_undetected_pct": _percent(
                cfg.get("max_perc_undetected")
            ),
            "pearson": _number(cfg["pearson"]),
        },
        "patterns": {
            "patterns": len(table),
            "scored": len(scores),
            "intra_patterns": len(intra),
            "inter_patterns": len(table) - len(intra),
            "chromosomes": len(
                set(table["chrom1"]).union(set(table["chrom2"]))
            ),
        },
        "scores": {
            "score_min": _rounded(scores.min()) if len(scores) else None,
            "score_median": _rounded(scores.median()) if len(scores) else None,
            "score_mean": _rounded(scores.mean()) if len(scores) else None,
            "score_max": _rounded(scores.max()) if len(scores) else None,
        },
        "distances": {
            "distance_min_bp": _number(distances.min())
            if len(distances)
            else None,
            "distance_median_bp": _median_bp(distances),
            "distance_max_bp": _number(distances.max())
            if len(distances)
            else None,
        },
    }
    report = Report(
        sections=sections, tables={"chromosomes": chromosomes(table)}
    )
    piled = pileup(windows, cfg) if windows is not None else None
    inputs = {"Table": table_path}
    if windows_path is not None:
        inputs["Windows"] = windows_path
    outputs = [table_path, windows_path, f"{prefix}.pdf"]
    return Collected(
        report=report,
        figures=figures(
            piled, kernel, scores.to_numpy(), distances.to_numpy()
        ),
        inputs=inputs,
        links={
            "outputs": [
                os.path.basename(path)
                for path in outputs
                if path is not None and os.path.exists(path)
            ]
        },
    )


#: What every plot's layout starts from: its margins and the closest point
#: under the pointer (metaTOR's).
_LAYOUT = {
    "margin": {"l": 60, "r": 20, "t": 30, "b": 50},
    "hovermode": "closest",
}


def _layout(height, **axes):
    """A plot's layout: :data:`_LAYOUT`, height, and its axes."""
    return {**_LAYOUT, "height": height, **axes}


def _offsets(size):
    """The positions of size bins, numbered from the middle one."""
    return list(range(-(size // 2), size - size // 2))


def _heatmap(matrix, **trace):
    """A matrix as a heatmap, its rows and columns numbered from its centre,
    in bins, the first row on top."""
    return {
        "data": [
            {
                "type": "heatmap",
                "z": matrix,
                "x": _offsets(matrix.shape[1]),
                "y": _offsets(matrix.shape[0]),
                "hovertemplate": (
                    "row %{y}, column %{x}: %{z:.3f}<extra></extra>"
                ),
                **trace,
            }
        ],
        "layout": _layout(
            360,
            xaxis={
                "title": {"text": "Bins from the centre"},
                "constrain": "domain",
            },
            yaxis={
                "autorange": "reversed",
                "scaleanchor": "x",
                "constrain": "domain",
            },
        ),
    }


def _log_steps(values):
    """Positive values as a histogram over 24 bins, evenly spaced on a
    logarithmic scale from the smallest to the largest: the bins' edges,
    and the count from each edge on (the last repeated, for a step line
    that ends on the last edge)."""
    values = np.asarray(values, dtype=float)
    values = values[values > 0]
    if not len(values):
        return [], []
    low, high = float(values.min()), float(values.max())
    if high <= low:
        low, high = low * 0.9, low * 1.1
    edges = np.logspace(math.log10(low), math.log10(high), 25)
    counts, _ = np.histogram(values, bins=edges)
    return edges.tolist(), [*counts.tolist(), int(counts[-1])]


def figures(piled, kernel, scores, distances):
    """The plots of the page, as Plotly figures (data and layout), by the id
    of their place: the pileup of the windows (``plot-pileup``, when the
    run left them), the configuration's first kernel (``plot-kernel``), the
    scores (``plot-scores``) and the distances between the two loci of a
    pattern (``plot-distances``), when there are any. A colour left out
    follows the page's palette."""
    shown = {}
    if piled is not None:
        # As the run's PREFIX.pdf: blue under 1, red over, from 0 to 2.
        shown["plot-pileup"] = _heatmap(
            piled,
            colorscale="RdBu",
            reversescale=True,
            zmin=0,
            zmax=2,
        )
    shown["plot-kernel"] = _heatmap(kernel, colorscale="Viridis")
    if len(scores):
        shown["plot-scores"] = {
            "data": [
                {
                    "type": "histogram",
                    "x": scores.tolist(),
                    "nbinsx": 40,
                    "hovertemplate": (
                        "score %{x}: %{y} patterns<extra></extra>"
                    ),
                }
            ],
            "layout": _layout(
                300,
                xaxis={"title": {"text": "Score"}},
                yaxis={"title": {"text": "Patterns"}, "rangemode": "tozero"},
            ),
        }
    edges, steps = _log_steps(distances)
    if edges:
        shown["plot-distances"] = {
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "line": {"shape": "hv"},
                    "fill": "tozeroy",
                    "x": edges,
                    "y": steps,
                    "hovertemplate": (
                        "%{y} patterns from %{x:,.0f} bp<extra></extra>"
                    ),
                }
            ],
            "layout": _layout(
                300,
                xaxis={
                    "title": {"text": "Distance between the two loci (bp)"},
                    "type": "log",
                    "dtick": 1,
                    "exponentformat": "power",
                },
                yaxis={"title": {"text": "Patterns"}, "rangemode": "tozero"},
            ),
        }
    return shown


def write_report(prefix, pattern="loops", kernel_config=None, force=False):
    """Write the report of the run at prefix, beside its outputs.

    Parameters
    ----------
    prefix : str
        The prefix that detect or quantify was given.
    pattern : str
        The pattern the run looked for, whose preset configuration the
        report shows.
    kernel_config : str
        The custom configuration the run used instead, if any.
    force : bool
        Replace an earlier report of the run; without it, one is refused
        before the run is read.

    Returns
    -------
    list of str
        The report's files: its report.txt, its page and its
        report_mqc.yaml.

    Raises
    ------
    FileExistsError
        If a file of the report exists and force is not set.
    FileNotFoundError
        If PREFIX.tsv, or the configuration, does not exist.
    ValueError
        If PREFIX.tsv is not a run's table, or the configuration is not one.
    """
    from chromosight._report import write_report as write_files

    paths = report_paths(prefix)
    for path in paths:
        if os.path.exists(path) and not force:
            raise FileExistsError(f"{path} exists: pass --force to replace it")
    collected = collect(prefix, pattern, kernel_config)
    page, others = paths[1], [paths[0], paths[2]]
    written = write_files(
        collected.report,
        os.path.dirname(os.fspath(prefix)) or ".",
        tool(),
        figures=collected.figures,
        links={
            "files": collected.links["outputs"]
            + [os.path.basename(path) for path in others]
        },
        inputs=collected.inputs,
    )
    sys.stderr.write(f"Report of {prefix}: {page}\n")
    return written


def read_report(path):
    """Read a report.txt back: its sections, by name, each its keys and
    their values, as text; and its tables, by name, as pandas.DataFrame of
    text. NA reads as None.

    Parameters
    ----------
    path : str
        A ``<sample>.report.txt``.

    Returns
    -------
    tuple
        (sections, tables).
    """
    from chromosight._report import read_txt

    return read_txt(path)
