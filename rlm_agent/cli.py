"""Command-line entry point.

    rlm "<task>"                  # operates on the current directory
    rlm "<task>" -C path/to/proj  # or somewhere else

`python -m rlm_agent ...` is identical — the `rlm` command is just an installed
shortcut for it (see [project.scripts] in pyproject.toml).
"""

from __future__ import annotations

import argparse
import sys

from . import agent, config, llm, tools, trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlm",
        description="An agentic coding assistant that uses a Recursive Language "
                    "Model to keep large file/search output out of its own context.",
        epilog='example:  rlm "add a /login route and a test for it"',
    )
    parser.add_argument("task", help="what to do, in plain English")
    # Defaults to the current directory so you can cd into any project and just
    # say what you want. This also doubles as the sandbox boundary: the agent
    # cannot read or write anything outside it.
    parser.add_argument("-C", "--dir", dest="project_dir", default=".",
                        help="the folder the agent may read and write (default: .)")

    parser.add_argument("--max-steps", type=int, default=config.MAX_STEPS,
                        help=f"hard cap on plan-act-observe turns (default: {config.MAX_STEPS})")
    parser.add_argument("--model", default=config.ROOT_MODEL,
                        help=f"model for the root agent (default: {config.ROOT_MODEL})")
    parser.add_argument("--sub-model", default=config.SUB_MODEL,
                        help=f"model for RLM sub-agents (default: {config.SUB_MODEL})")
    parser.add_argument("--effort", default=config.ROOT_EFFORT,
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help=f"root agent reasoning effort (default: {config.ROOT_EFFORT})")
    parser.add_argument("--sub-effort", default=config.SUB_EFFORT,
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help=f"sub-agent reasoning effort (default: {config.SUB_EFFORT})")

    parser.add_argument("--direct-limit", type=int, default=config.DIRECT_CHAR_LIMIT,
                        help="tool output at or below this many chars is passed through "
                             f"untouched (default: {config.DIRECT_CHAR_LIMIT})")
    parser.add_argument("--leaf-limit", type=int, default=config.LEAF_CHAR_LIMIT,
                        help="max chars handed to a single sub-agent before splitting "
                             f"(default: {config.LEAF_CHAR_LIMIT})")
    parser.add_argument("--max-depth", type=int, default=config.MAX_RLM_DEPTH,
                        help=f"max RLM recursion depth (default: {config.MAX_RLM_DEPTH})")

    parser.add_argument("--no-commands", action="store_true",
                        help="disable run_command (read/write/edit only)")

    # The control group, reachable from the same CLI. Everything else about the
    # run is unchanged, so `rlm "task"` and `rlm --no-rlm "task"` differ in
    # exactly one respect: whether large tool output is compressed by sub-agents
    # or pasted in raw. This is the command-line equivalent of the benchmark's
    # agent_rlm / agent_baseline pair.
    parser.add_argument("--delegation", choices=list(config.DELEGATION_MODES),
                        default=config.DEFAULT_DELEGATION,
                        help="when sub-agents are called: 'eager' compresses every "
                             "large tool result automatically, 'ondemand' gives you a "
                             "delegate tool to call yourself, 'off' never delegates "
                             f"(default: {config.DEFAULT_DELEGATION})")
    # Kept as a shorthand for the control group so existing commands still work.
    parser.add_argument("--no-rlm", action="store_true",
                        help="shorthand for --delegation off")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    settings = config.Settings(
        root_model=args.model,
        sub_model=args.sub_model,
        root_effort=args.effort,
        sub_effort=args.sub_effort,
        max_steps=args.max_steps,
        direct_char_limit=args.direct_limit,
        leaf_char_limit=args.leaf_limit,
        max_rlm_depth=args.max_depth,
        allow_commands=not args.no_commands,
        delegation=config.DELEGATION_OFF if args.no_rlm else args.delegation,
    )

    try:
        workspace = tools.Workspace(args.project_dir)
    except tools.ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Check credentials before printing the banner or touching anything, so a
    # missing key is one readable line rather than a stack trace mid-run.
    if not llm.credentials_available():
        print(f"error: {llm.CREDENTIALS_HELP}", file=sys.stderr)
        return 1

    try:
        # `.exit_code` because run() now returns a RunResult; the extra detail on
        # it is what the benchmark harness reads.
        return agent.run(task=args.task, workspace=workspace, settings=settings).exit_code
    except KeyboardInterrupt:
        trace.aborted("interrupted by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
