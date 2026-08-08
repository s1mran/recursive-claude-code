"""A benchmarking harness for agentic coding agents.

Run it with `python -m bench`. The pieces:

    interface.py   the agent plug-in contract (`run_agent`) -- start here
    agents.py      importing agent modules by name
    tasks.py       finding and validating tasks/<name>/
    runner.py      the task x agent x repeat loop, isolation, timeouts
    child.py       one agent run, in its own process
    testrunner.py  scoring a finished working directory with pytest
    report.py      the CSV and the summary tables
"""
