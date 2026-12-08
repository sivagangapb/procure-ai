"""Quality gate: stop the pipeline if the cleaned data still has problems.

Allowed after cleaning: only missing delivery dates (they are flagged on purpose).
Anything else left over -> exit with an error -> Airflow stops before loading to Snowflake.
"""
import sys

import pandas as pd

ALLOWED = {"missing delivery_date"}     # intentionally flagged, not an error

report = pd.read_csv("reports/dq_comparison.csv")
problems = report[(report["issues_after"] > 0) & (~report["check"].isin(ALLOWED))]

if problems.empty:
    print(f"Quality gate PASSED: {report['issues_before'].sum()} issues before -> "
          f"{report['issues_after'].sum()} after (only flagged missing delivery dates left).")
else:
    print("Quality gate FAILED - these checks still have issues after cleaning:")
    print(problems[["table", "check", "issues_after"]].to_string(index=False))
    sys.exit(1)   # non-zero exit = task fails = Airflow stops the pipeline