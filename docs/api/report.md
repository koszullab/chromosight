# chromosight.report

The report of a run, which `chromosight report` writes
([The report of a run](../formats.md#the-report-of-a-run)).

```python
from chromosight.report import read_report, write_report

txt, page, mqc = write_report("results/sample1_loops")
sections, tables = read_report(txt)
sections["patterns"]["patterns"]    # "89", as text
tables["chromosomes"]               # a pandas.DataFrame
```

::: chromosight.report
