# Generating custom patterns

A pattern that is not one of the presets can be described to Chromosight:
`detect` and `quantify` take it through `--kernel-config`. A custom pattern is
two kinds of files:

- a JSON file, the configuration: the pattern's name, its detection
  parameters, and the paths of its kernels;
- one or more text files, its kernels: dense matrices of numbers
  ([File formats](../formats.md#kernel-configuration)).

## From a preset

`chromosight generate-config` writes a configuration to start from, filled
with a preset's values: `loops` by default, or the one `--preset` names.

```bash
chromosight generate-config --preset borders demo_pattern
```

writes `demo_pattern.json`, with the values of the `borders` preset:

```json
{
    "name": "borders",
    "kernels": [
        "demo_pattern.1.txt",
        "demo_pattern.2.txt",
        "demo_pattern.3.txt"
    ],
    "max_dist": 0,
    "min_dist": 0,
    "max_iterations": 1,
    "max_perc_zero": 10.0,
    "max_perc_undetected": 75.0,
    "min_separation": 5000,
    "pearson": 0.15,
    "resolution": 5000
}
```

and the three kernel matrices it points to, `demo_pattern.1.txt` to
`demo_pattern.3.txt`. The paths of the kernels are relative to the
configuration: they stay in the same directory. Both can be edited in a text
editor, and the configuration given to a run:

```bash
chromosight detect --kernel-config demo_pattern.json sample1.cool results/sample1_demo
```

With several kernels, `detect` scans the map once with each, and reports the
patterns that any of them found. This suits a pattern that is not symmetric
and appears in several orientations.

## From the map itself

`--click` shows a contact map, and builds the kernel from the pixels you
double-click on:

```bash
chromosight generate-config --click sample1.cool --win-size 15 demo_manual
```

writes a configuration from the `loops` preset, and shows `sample1.cool`. Each
double-click records the window of 15 × 15 pixels around that pixel, as many
times as you wish. When the window is closed, the recorded windows are
averaged, blurred slightly to soften their noise, and the result is the
kernel.

!!! warning "Memory"
    `--click` draws the whole map, which takes a lot of memory: keep it for
    small or subsetted maps, or show one chromosome at a time with
    `--chroms`.

## Kernels have a centre pixel

A kernel has an odd number of rows and of columns, because Chromosight
reports the centre pixel of each window. A pattern without a centre pixel
needs its kernel shifted to one side: a border lies between two pixels, and
the borders' kernels are centred on the pixel to its right, where the border
is reported.
