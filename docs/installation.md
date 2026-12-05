# Installation

Chromosight runs on Linux and macOS, with Python 3.10 or newer. Python 3.6
to 3.9 get Chromosight 1.6.3, the last version to support them.

=== "pip"

    ```bash
    pip install chromosight
    ```

=== "uv"

    ```bash
    uv tool install chromosight   # the command
    uv add chromosight            # a project's dependency
    ```

=== "conda"

    ```bash
    conda install -c conda-forge -c bioconda chromosight
    ```

=== "Container"

    BioContainers builds an image from the bioconda package:

    ```bash
    docker run --rm quay.io/biocontainers/chromosight:<tag> chromosight --help
    ```

    The image's tags are on [quay.io](https://quay.io/repository/biocontainers/chromosight?tab=tags).

`chromosight --version` says which version is installed.

## The development version

```bash
pip install git+https://github.com/koszullab/chromosight.git@master
```

or, to change it, a clone ([Contributing](contributing.md)).
