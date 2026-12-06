"""chromosight report: the report of a run (CONVENTIONS.md § 12).

The test data's report.txt is data_test/example_loops.report.txt, the report
of data_test/example_loops.tsv: the table that `chromosight detect
data_test/example.cool PREFIX` writes, committed rather than made by the
tests, so that the reference does not depend on the versions of numpy and
pandas a run would use. The reference is compared with what the command
writes: a change to it is a change to the report's format, which raises
chromosight.report.FORMAT_VERSION when a key, a column, a unit or a MultiQC
column changes or goes. To write it again, after a change made on purpose:

    uv run chromosight report data_test/example_loops --force
    rm data_test/example_loops.report.html
    rm data_test/example_loops.report_mqc.yaml
"""

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

import chromosight.cli.chromosight as ccc
import chromosight.report as crp
from chromosight.utils.detection import pileup_patterns
from chromosight.utils.io import save_windows

DATA = Path(__file__).resolve().parents[1] / "data_test"
TABLE = DATA / "example_loops.tsv"
REFERENCE = DATA / "example_loops.report.txt"
COOL = DATA / "example.cool"
#: The keys of the section report whose values change from run to run.
_RUN_KEYS = re.compile(
    r"^(table|windows|written|chromosight_version)( +).*$", re.MULTILINE
)
#: The page's plots, as write_html puts them in it.
_FIGURES = re.compile(
    r'<script id="cx-report-figures" type="application/json">(.*?)</script>',
    re.DOTALL,
)


def _stable(text):
    """report.txt without what changes from run to run."""
    return _RUN_KEYS.sub(r"\1\2-", text)


def run(*args):
    """chromosight report with these arguments: its result."""
    return CliRunner().invoke(ccc.cli, ["report", *map(str, args)])


def said(result):
    """What a command printed, without the borders, the line breaks and the
    colours of rich-click's error panel: rich-click colours its output when
    GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is set, as on GitHub."""
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output)
    return " ".join(re.sub("[\u2500-\u257f]", " ", plain).split())


def figures(prefix):
    """The plots of the page of the report of prefix."""
    page = Path(f"{prefix}.report.html").read_text(encoding="utf-8")
    return json.loads(_FIGURES.search(page).group(1))


@pytest.fixture
def a_run(tmp_path):
    """The prefix of a run that left the test data's table, and no
    windows."""
    prefix = tmp_path / "runs" / "example_loops"
    prefix.parent.mkdir()
    shutil.copy(TABLE, f"{prefix}.tsv")
    return prefix


def windows_of(count, size=17):
    """count windows of size bins, as a run would leave them."""
    return np.random.default_rng(0).random((count, size, size)) * 2


class TestTheCommand:
    def test_three_files_beside_the_run(self, a_run):
        result = run(a_run)
        assert result.exit_code == 0, result.output
        assert sorted(path.name for path in a_run.parent.iterdir()) == [
            "example_loops.report.html",
            "example_loops.report.txt",
            "example_loops.report_mqc.yaml",
            "example_loops.tsv",
        ]
        # The run's outputs are read only.
        assert Path(f"{a_run}.tsv").read_bytes() == TABLE.read_bytes()

    def test_report_txt_is_the_reference(self, a_run):
        assert run(a_run).exit_code == 0
        written = Path(f"{a_run}.report.txt").read_text(encoding="utf-8")
        assert _stable(written) == _stable(REFERENCE.read_text("utf-8"))
        assert f"format_version       {crp.FORMAT_VERSION}\n" in written

    def test_an_earlier_report_is_refused(self, a_run):
        assert run(a_run).exit_code == 0
        again = run(a_run)
        assert again.exit_code == 1
        assert "--force" in said(again)
        assert run(a_run, "--force").exit_code == 0

    def test_a_missing_table(self, tmp_path):
        result = run(tmp_path / "nothing")
        assert result.exit_code == 1
        assert "no such file" in said(result)
        assert not list(tmp_path.iterdir())

    def test_a_table_of_something_else(self, tmp_path):
        (tmp_path / "other.tsv").write_text("a\tb\n1\t2\n")
        result = run(tmp_path / "other")
        assert result.exit_code == 1
        assert "not the table of a run" in said(result)

    def test_an_unknown_pattern(self, a_run):
        result = run(a_run, "--pattern", "nope")
        assert result.exit_code == 1
        assert "no preset configuration" in said(result)

    def test_a_missing_kernel_config(self, a_run, tmp_path):
        result = run(a_run, "--kernel-config", tmp_path / "nope.json")
        assert result.exit_code == 1
        assert "no such kernel configuration" in said(result)

    def test_a_prefix_that_ends_with_a_separator(self, tmp_path):
        result = run(f"{tmp_path}/")
        assert result.exit_code == 1
        assert "ends with a separator" in said(result)


class TestTheReport:
    def test_read_report_reads_back_what_was_written(self, a_run):
        txt, _, _ = crp.write_report(a_run)
        sections, tables = crp.read_report(txt)
        assert list(sections) == [
            "report",
            "run",
            "kernel",
            "patterns",
            "scores",
            "distances",
        ]
        assert sections["report"]["sample"] == "example_loops"
        assert sections["report"]["windows"] is None
        assert sections["run"] == {
            "command": "detect",
            "pattern": "loops",
            "kernel_config": None,
            "windows_format": None,
            "window_bins": None,
        }
        assert sections["kernel"]["max_perc_zero_pct"] == "10.00"
        assert sections["patterns"]["patterns"] == "89"
        assert sections["patterns"]["scored"] == "89"
        assert sections["scores"]["score_median"] == "0.4177"
        assert sections["distances"]["distance_median_bp"] == "50000"
        chromosomes = tables["chromosomes"]
        assert list(chromosomes.columns) == list(crp.CHROMOSOME_COLUMNS)
        assert chromosomes["chrom"].tolist() == ["chr1", "chr2", "chr3"]
        assert chromosomes["patterns"].tolist() == ["10", "60", "19"]

    def test_its_multiqc_row(self, a_run):
        _, _, mqc = crp.write_report(a_run)
        content = yaml.safe_load(Path(mqc).read_text(encoding="utf-8"))
        assert content["id"] == "chromosight"
        assert content["plot_type"] == "generalstats"
        assert [next(iter(column)) for column in content["pconfig"]] == [
            key for key, _, _ in crp.MQC_COLUMNS
        ]
        assert content["data"] == {"example_loops": {"patterns": 89}}

    def test_its_page(self, a_run):
        _, html, _ = crp.write_report(a_run)
        page = Path(html).read_text(encoding="utf-8")
        for section in (
            "overview",
            "patterns",
            "scores",
            "distances",
            "kernel",
            "run",
            "files",
        ):
            assert f'id="{section}"' in page
        # Without the windows, no pileup, and the page says why.
        assert sorted(figures(a_run)) == [
            "plot-distances",
            "plot-kernel",
            "plot-scores",
        ]
        assert "No pileup" in page
        # It links to the run's table and the report's other two files.
        for name in ("tsv", "report.txt", "report_mqc.yaml"):
            assert f'href="example_loops.{name}"' in page

    @pytest.mark.parametrize("fmt", ["json", "npy"])
    def test_the_pileup_of_the_windows(self, a_run, fmt):
        windows = windows_of(89)
        save_windows(windows, str(a_run), fmt=fmt)
        txt, _, _ = crp.write_report(a_run)
        sections, _ = crp.read_report(txt)
        assert sections["run"]["windows_format"] == fmt
        assert sections["run"]["window_bins"] == "17"
        assert sections["report"]["windows"] == f"{a_run}.{fmt}"
        drawn = figures(a_run)["plot-pileup"]["data"][0]
        assert np.allclose(drawn["z"], pileup_patterns(windows))
        assert drawn["x"] == list(range(-8, 9))

    def test_windows_that_do_not_match_the_table(self, a_run, capsys):
        save_windows(windows_of(5), str(a_run), fmt="npy")
        txt, _, _ = crp.write_report(a_run)
        assert (
            "does not hold one window per pattern" in capsys.readouterr().err
        )
        sections, _ = crp.read_report(txt)
        assert sections["run"]["window_bins"] is None
        assert "plot-pileup" not in figures(a_run)

    def test_a_pattern_on_the_diagonal_is_mirrored(self):
        windows = windows_of(3, size=5)
        # As detect leaves them for a pattern on the diagonal: nothing under it.
        rows, columns = np.tril_indices(5, -1)
        windows[:, rows, columns] = np.nan
        piled = crp.pileup(windows, {"max_dist": 0})
        assert np.allclose(piled, piled.T)
        assert np.allclose(np.triu(piled), np.triu(pileup_patterns(windows)))

    def test_a_custom_kernel_config(self, a_run, tmp_path):
        config = tmp_path / "config"
        generated = CliRunner().invoke(
            ccc.cli, ["generate-config", "--preset", "borders", str(config)]
        )
        assert generated.exit_code == 0, generated.output
        txt, _, _ = crp.write_report(a_run, kernel_config=f"{config}.json")
        sections, _ = crp.read_report(txt)
        assert sections["run"]["pattern"] == "borders"
        assert sections["run"]["kernel_config"] == f"{config}.json"
        assert sections["kernel"]["kernels"] == "3"
        assert sections["kernel"]["max_dist_bp"] == "0"

    def test_a_run_of_quantify(self, tmp_path):
        prefix = tmp_path / "scored"
        table = pd.DataFrame(
            {
                "chrom1": ["chr1", "chr1", "chr2", "chr1"],
                "start1": [0, 1000, 0, 5000],
                "end1": [1000, 2000, 1000, 6000],
                "chrom2": ["chr1", "chr1", "chr2", "chr2"],
                "start2": [10000, 31000, 4000, 2000],
                "end2": [11000, 32000, 5000, 3000],
                "bin1": [0, 1, 50, 5],
                "bin2": [10, 31, 54, 52],
                "score": [0.5, np.nan, 0.25, 0.75],
                "pvalue": [0.01, np.nan, 0.2, 0.001],
                "qvalue": [0.02, np.nan, 0.2, 0.003],
            }
        )
        table.to_csv(f"{prefix}.tsv", sep="\t", index=False)
        txt, _, _ = crp.write_report(prefix)
        sections, tables = crp.read_report(txt)
        assert sections["run"]["command"] == "quantify"
        assert sections["patterns"] == {
            "patterns": "4",
            "scored": "3",
            "intra_patterns": "3",
            "inter_patterns": "1",
            "chromosomes": "2",
        }
        assert sections["scores"]["score_median"] == "0.5"
        assert sections["distances"] == {
            "distance_min_bp": "4000",
            "distance_median_bp": "10000",
            "distance_max_bp": "30000",
        }
        assert tables["chromosomes"].to_dict(orient="list") == {
            "chrom": ["chr1", "chr2"],
            "patterns": ["2", "1"],
            "inter_patterns": ["1", "1"],
            "score_median": ["0.5", "0.25"],
            "distance_median_bp": ["20000", "4000"],
        }

    def test_a_run_without_scores(self, a_run):
        table = pd.read_csv(f"{a_run}.tsv", sep="\t")
        table["score"] = np.nan
        table.to_csv(f"{a_run}.tsv", sep="\t", index=False)
        txt, html, _ = crp.write_report(a_run)
        sections, _ = crp.read_report(txt)
        assert sections["patterns"]["scored"] == "0"
        assert set(sections["scores"].values()) == {None}
        assert "plot-scores" not in figures(a_run)
        assert "No pattern of the table has a score" in Path(html).read_text(
            encoding="utf-8"
        )


def test_a_run_of_detect_end_to_end(tmp_path):
    """detect on the test data, then its report: what the run wrote is what
    the report counts."""
    cool = tmp_path / "example.cool"
    shutil.copy(COOL, cool)
    prefix = tmp_path / "example"
    detected = CliRunner().invoke(ccc.cli, ["detect", str(cool), str(prefix)])
    assert detected.exit_code == 0, detected.output
    reported = run(prefix)
    assert reported.exit_code == 0, reported.output
    sections, _ = crp.read_report(f"{prefix}.report.txt")
    table = pd.read_csv(f"{prefix}.tsv", sep="\t")
    assert sections["patterns"]["patterns"] == str(len(table))
    assert sections["run"]["windows_format"] == "json"
    assert sections["run"]["window_bins"] == "17"
    with open(f"{prefix}.json", encoding="utf-8") as handle:
        stored = json.load(handle)
    windows = np.array([stored[str(i)] for i in range(len(stored))])
    drawn = figures(prefix)["plot-pileup"]["data"][0]["z"]
    assert np.allclose(
        np.array(drawn, dtype=float),
        pileup_patterns(windows),
        equal_nan=True,
    )
    assert f'href="{prefix.name}.pdf"' in Path(
        f"{prefix}.report.html"
    ).read_text(encoding="utf-8")
