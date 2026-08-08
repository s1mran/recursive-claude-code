"""A minimal-but-real agentic coding assistant built on a Recursive Language Model (RLM).

Package layout (read in this order if you're learning the codebase):

    config.py  - all tunable constants in one place
    trace.py   - the human-readable TRACE printed while the agent runs
    llm.py     - the only place that talks to the Anthropic API
    tools.py   - the sandboxed side-effects: list/read/search/write/edit/run
    rlm.py     - THE INTERESTING PART: recursive delegation to sub-agents
    agent.py   - the plan-act-observe loop (the "root agent")
    cli.py     - argument parsing / entry point
"""

__version__ = "0.1.0"
