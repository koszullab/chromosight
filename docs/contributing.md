# Contributing

Bug reports, fixes, features and corrections to these pages are all welcome,
on [GitHub](https://github.com/koszullab/chromosight). Chromosight follows
the project's [conventions](https://github.com/koszullab/.github/blob/main/CONVENTIONS.md).

## Setting up

The environment is [uv](https://docs.astral.sh/uv/)'s; `uv.lock` pins every
dependency and is committed.

```bash
git clone https://github.com/koszullab/chromosight.git
cd chromosight
uv sync                       # the environment: Chromosight, editable, and the dev group
uv run pre-commit install     # the hooks: ruff (the locked one), on every commit
```

## Testing

```bash
uv run pytest                                   # the tests, with coverage
uv run ruff check . && uv run ruff format .     # lint and format
uv run ty check src                             # types
```

- The command line is tested in-process, with click's `CliRunner`; a
  subprocess is for third-party programs only, and a test that needs a
  program that is not installed is skipped.
- A known bug is an `xfail` test naming its issue in `reason=`.
- Coverage stays at 80 %, overall and on the lines a pull request changes.
  Before pushing:

    ```bash
    uv run pytest
    uv run diff-cover coverage.xml --compare-branch=origin/master --fail-under=80
    ```

## Documenting

The site is built from `docs/` by [zensical](https://zensical.org), in
[chromokit](https://github.com/js2264/chromokit)'s look, and published at
<https://koszullab.github.io/chromosight/>.

```bash
uv run --only-group docs zensical serve     # http://localhost:8000
```

- **Pages:** the Markdown files of `docs/`, listed in order by `nav` in
  `zensical.toml`. A new page goes in both.
- **The command line:** `docs/cli.md`, written by hand. `tests/test_docs.py`
  fails when it misses a command or an option, or documents one that does not
  exist.
- **The Python API:** `::: chromosight.<module>` directives in `docs/api/`,
  which mkdocstrings expands from the docstrings (numpy style).
- **The look:** chromokit's files (`overrides/`, `docs/stylesheets/chromokit.css`,
  `docs/javascripts/chromokit.js`, listed in `chromokit.json`) are never
  edited; the site's own styles go in `docs/stylesheets/site.css`.

    ```bash
    npx github:js2264/chromokit sync     # a newer chromokit
    npx github:js2264/chromokit check    # nothing of chromokit's edited
    ```

## Changing things

- **Every commit is a [Conventional Commit](https://www.conventionalcommits.org/en/v1.0.0/):**
  `type(scope): summary`, and a body that says why.
- **A change a user can notice** gets its entry under `## Unreleased` in
  `docs/changelog.md`, ending with a link to its pull request.
- **A pull request is reviewed as a whole, tested at its head, and squash-merged.**
- **Nothing a user calls is renamed:** commands, options, output files,
  modules. An alias is added instead.

## Releasing

From an up-to-date `master` with green CI:

```bash
uv run bump-my-version bump minor     # or patch, or major
git push --follow-tags
```

bump-my-version sets the version (`pyproject.toml` and `uv.lock`,
`zensical.toml`'s `release`, `CITATION.cff`), turns `## Unreleased` into the
version's section, commits `chore(release): vX.Y.Z` and tags `vX.Y.Z`. The tag
starts `release.yml`: the sdist and the wheel checked, PyPI by trusted
publishing, the GitHub release from the changelog.
The release does not run CI again: it is cut from a `master` whose CI is
green, the tagged tree differs from it by the version alone, and macOS runners can be too
scarce to wait for.
Bioconda's bot picks up the release; when runtime dependencies changed, the
recipe's are updated in bioconda-recipes the same day.

A release can have candidates first, to try what it changes from PyPI
before everyone gets it:

```bash
uv run bump-my-version bump --new-version X.Y.Zrc1   # the first candidate for X.Y.Z
git push --follow-tags
```

`uv run bump-my-version bump pre_n` makes the next candidate (X.Y.Zrc2), and
`uv run bump-my-version bump pre_l` the release (X.Y.Z), each pushed the same
way. A candidate sets the version everywhere a release does, but leaves
`## Unreleased` to the release, which is the section `release.yml` checks for
it. PyPI has it, and pip and uv install it only when asked
(`pip install --pre chromosight`, or `chromosight==X.Y.Zrc1`). It makes no
GitHub release: Zenodo archives every published one, pre-releases too, for
good.

The project's template (chromokit's) brings its changes with `uvx copier update`.
