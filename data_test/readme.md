This folder datasets for chromosight's unit tests.

* example.bed2: Set of 2D genomic coordinates to test quantify mode.
* example.cool: Hi-C matrix in cool format used for many unit tests.
* example_loops.tsv: the table that `chromosight detect example.cool PREFIX`
  writes (loops), which tests/test_report.py reports on.
* example_loops.report.txt: its report, which tests/test_report.py compares
  with what `chromosight report` writes. Its docstring says how to write it
  again.
