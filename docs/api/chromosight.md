# Python API

Chromosight is a command line first, and its functions can be called from
Python too: to load a map or a pattern's configuration, to match a kernel
against a matrix, or to read a run's outputs. The command line itself is in
[`chromosight.cli`](cli.md).

| Module | What it holds |
|---|---|
| [`chromosight.kernels`](kernels.md) | the presets' configurations, with their kernel matrices loaded |
| [`chromosight.utils.contacts_map`](utils.md#chromosight.utils.contacts_map) | the contact map, split into the sub-matrices that detection reads |
| [`chromosight.utils.detection`](utils.md#chromosight.utils.detection) | template matching: the correlation of a kernel with a matrix, and the patterns it finds |
| [`chromosight.utils.preprocessing`](utils.md#chromosight.utils.preprocessing) | balancing, detrending and the other steps before detection |
| [`chromosight.utils.io`](utils.md#chromosight.utils.io) | reading maps, positions and configurations; writing tables and windows |
| [`chromosight.utils.stats`](utils.md#chromosight.utils.stats) | p-values and their correction |
| [`chromosight.utils.plotting`](utils.md#chromosight.utils.plotting) | the pileup plot |
| [`chromosight.report`](report.md) | the report of a run |
| [`chromosight.cli`](cli.md) | the `chromosight` command |

```python
import chromosight.kernels as ck

ck.kernel_names                   # the presets: "loops", "borders", …
kernel = ck.loops["kernels"][0]   # the loops' kernel, a 17 × 17 array
ck.loops["pearson"]               # its threshold, 0.3
```

::: chromosight
    options:
      members: false
