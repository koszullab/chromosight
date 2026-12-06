"""The command line, run in-process with click's CliRunner."""

import itertools as it

import pandas as pd
import pytest
from click.testing import CliRunner

import chromosight.cli.chromosight as ccc

COOL = "data_test/example.cool"
BED2D = "data_test/example.bed2"

# Select a bunch of arguments that are relevant to test and generate all
# possible combinations of them.
DETECT_ARGS = [["-I"], ["--no-plotting"], ["-d", "DUMPDIR"]]
DETECT_COMBOS = [
    [word for arg in combo for word in arg]
    for n in range(len(DETECT_ARGS) + 1)
    for combo in it.combinations(DETECT_ARGS, n)
]


def run(*args):
    """chromosight with these arguments: its result, checked for success."""
    result = CliRunner().invoke(ccc.cli, [str(arg) for arg in args])
    assert result.exit_code == 0, (result.output, result.exception)
    return result


@pytest.mark.parametrize("combo", DETECT_COMBOS)
def test_cmd_detect(combo, tmp_path):
    """Test for proper exit with different combinations of arguments"""
    combo = [str(tmp_path) if word == "DUMPDIR" else word for word in combo]
    run("detect", COOL, tmp_path / "out", *combo)
    assert (tmp_path / "out.tsv").exists()
    assert (tmp_path / "out.json").exists()
    assert (tmp_path / "out.pdf").exists() is ("--no-plotting" not in combo)


@pytest.mark.parametrize(
    "preset", ["loops", "borders", "hairpins", "centromeres"]
)
def test_cmd_generate_config(preset, tmp_path):
    """Test for proper exit with different combinations of arguments"""
    run("generate-config", tmp_path / "config", "--preset", preset)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "config.1.txt").exists()


@pytest.mark.parametrize(
    "pattern", ["loops", "borders", "hairpins", "centromeres"]
)
def test_cmd_quantify(pattern, tmp_path):
    """Test for proper exit with different combinations of arguments"""
    run("quantify", "--pattern", pattern, BED2D, COOL, tmp_path / "out")
    assert (tmp_path / "out.tsv").exists()


@pytest.mark.parametrize("inter", [[], ["--inter"]])
def test_cmd_detect_scores(inter, tmp_path):
    """Every pattern has its score, p-value and q-value, to 10 decimals."""
    run("detect", "--no-plotting", *inter, COOL, tmp_path / "out")
    table = pd.read_csv(tmp_path / "out.tsv", sep="\t", dtype=str)
    assert len(table) > 0
    for column in ["score", "pvalue", "qvalue"]:
        written = table[column].str.fullmatch(r"-?\d+\.\d{10}", na=False)
        assert written.all(), column


def test_cmd_quantify_scores(tmp_path):
    """quantify scores the pairs it can, each pair's ends in order."""
    run("quantify", "--no-plotting", BED2D, COOL, tmp_path / "out")
    table = pd.read_csv(tmp_path / "out.tsv", sep="\t")
    scored = table.score.notna()
    assert scored.any()
    assert (scored == table.pvalue.notna()).all()
    # example.bed2 holds a pair on chr2 written right end first.
    intra = table[table.chrom1 == table.chrom2]
    assert (intra.start1 <= intra.start2).all()


def test_cmd_list_kernels():
    """Every kernel is listed, with its parameters and matrix on demand."""
    names = run("list-kernels").output.split()
    assert sorted(names) == sorted(ccc.ck.kernel_names)
    loops = run("list-kernels", "--name", "loops", "--long", "--mat").output
    assert loops.startswith("loops\n")
    assert "  max_dist:" in loops


def test_cmd_test(tmp_path, monkeypatch):
    """Test the ...test command to make sure it doesn't crash."""
    monkeypatch.chdir(tmp_path)
    run("test")
    assert (tmp_path / "chromosight_test.tsv").exists()


def test_version():
    """--version prints the logo and the version, as 1.6 did."""
    output = run("--version").output
    assert output.endswith(f" Chromosight version {ccc.__version__}\n")


@pytest.mark.parametrize(
    "argv",
    [
        ["detect"],
        ["detect", COOL],
        ["quantify", "--pearson", "0.3", BED2D, COOL, "out"],
        ["detect", "--pat", "borders", COOL, "out"],
        ["nope"],
    ],
)
def test_usage_error(argv):
    """A command line the parser refuses is a usage error: exit code 2."""
    result = CliRunner().invoke(ccc.cli, argv)
    assert result.exit_code == 2


# What docopt gave cmd_* for these command lines in Chromosight 1.6: the
# commands still get these dictionaries.
DOCOPT_DETECT = {
    "--chroms": None,
    "--click": None,
    "--dump": None,
    "--inter": False,
    "--iterations": "1",
    "--kernel-config": None,
    "--long": False,
    "--mat": False,
    "--max-dist": "auto",
    "--min-dist": "auto",
    "--min-separation": "auto",
    "--n-mads": "5",
    "--name": "all",
    "--no-plotting": False,
    "--norm": "auto",
    "--pattern": "loops",
    "--pearson": "auto",
    "--perc-undetected": "auto",
    "--perc-zero": "auto",
    "--preset": "loops",
    "--smooth-trend": False,
    "--subsample": "no",
    "--threads": "1",
    "--tsvd": False,
    "--win-fmt": "json",
    "--win-size": "auto",
    "<bed2d>": None,
    "<contact_map>": "map.cool",
    "<prefix>": "out/prefix",
    "detect": True,
    "generate-config": False,
    "list-kernels": False,
    "quantify": False,
    "test": False,
}
DOCOPT_CASES = [
    (
        ["detect", "map.cool", "out/prefix"],
        "cmd_detect",
        DOCOPT_DETECT,
    ),
    (
        [
            *("detect", "-IVT", "-p", "-0.1", "--win-fmt=npy", "-t8"),
            *("--no-plotting", "-d", "dumps", "map.cool", "out/prefix"),
        ],
        "cmd_detect",
        DOCOPT_DETECT
        | {
            "--inter": True,
            "--tsvd": True,
            "--smooth-trend": True,
            "--pearson": "-0.1",
            "--win-fmt": "npy",
            "--threads": "8",
            "--no-plotting": True,
            "--dump": "dumps",
        },
    ),
    (
        ["quantify", "--pattern=borders", "pairs.bed2d", "map.cool", "out"],
        "cmd_quantify",
        DOCOPT_DETECT
        | {
            "detect": False,
            "quantify": True,
            "--pattern": "borders",
            "<bed2d>": "pairs.bed2d",
            "<prefix>": "out",
        },
    ),
    (
        ["generate-config", "--click", "map.cool", "-W", "15", "demo"],
        "cmd_generate_config",
        DOCOPT_DETECT
        | {
            "detect": False,
            "generate-config": True,
            "--click": "map.cool",
            "--win-size": "15",
            "<contact_map>": None,
            "<prefix>": "demo",
        },
    ),
    (
        ["list-kernels", "--name=borders", "--long"],
        "cmd_list_kernels",
        DOCOPT_DETECT
        | {
            "detect": False,
            "list-kernels": True,
            "--name": "borders",
            "--long": True,
            "<contact_map>": None,
            "<prefix>": None,
        },
    ),
    (
        ["test"],
        "_run_test",
        DOCOPT_DETECT
        | {
            "detect": False,
            "test": True,
            "<contact_map>": None,
            "<prefix>": None,
        },
    ),
]


@pytest.mark.parametrize(("argv", "function", "expected"), DOCOPT_CASES)
def test_docopt_dictionary(argv, function, expected, monkeypatch):
    """Each command hands its cmd_* function docopt's dictionary."""
    seen = []
    monkeypatch.setattr(ccc, function, seen.append)
    run(*argv)
    assert seen == [expected]


def test_main(monkeypatch):
    """main, 1.6's entry point, still runs the command line."""
    monkeypatch.setattr("sys.argv", ["chromosight", "--version"])
    with pytest.raises(SystemExit) as exit_:
        ccc.main()
    assert exit_.value.code == 0
