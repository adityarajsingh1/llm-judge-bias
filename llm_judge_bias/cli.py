"""The `llm-judge-bias` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from llm_judge_bias import __version__
from llm_judge_bias.dataset import DEFAULT_PATH, FLAWS, DatasetError, load_pairs, summarize
from llm_judge_bias.rubrics import RubricError, available_rubrics, load_rubric


def dataset_cmd(args: argparse.Namespace) -> int:
    s = summarize(load_pairs(args.pairs))
    print(f"{s.pairs} pairs, {s.with_reference} with a reference answer")
    print(
        f"the better answer is the longer one in {s.better_longer} ({s.better_longer / s.pairs:.0%}); "
        f"median answer length {s.median_words:g} words\n"
    )
    print("| flaw in the worse answer | pairs |\n|---|---|")
    for flaw in FLAWS:
        print(f"| {flaw} | {s.by_flaw.get(flaw, 0)} |")
    print("\n| domain | pairs |\n|---|---|")
    for domain, n in sorted(s.by_domain.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"| {domain} | {n} |")
    return 0


def rubrics_cmd(args: argparse.Namespace) -> int:
    if args.show:
        rubric = load_rubric(args.show)
        print(f"# {rubric.name} ({rubric.kind})\n\n## system\n\n{rubric.system}\n\n## user\n\n{rubric.user}")
        return 0
    for name in available_rubrics():
        rubric = load_rubric(name)
        print(f"{name:24} {rubric.description}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-judge-bias", description="Test LLM judges for bias.")
    parser.add_argument("--version", action="version", version=f"llm-judge-bias {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("dataset", help="check a labelled pairs file and count it by flaw and domain")
    p.add_argument("--pairs", default=str(DEFAULT_PATH), help="the JSONL file (default: the built-in pairs)")
    p.set_defaults(func=dataset_cmd)

    p = sub.add_parser("rubrics", help="list the built-in rubrics, or show one")
    p.add_argument("--show", metavar="NAME_OR_PATH", help="print a rubric's prompts")
    p.set_defaults(func=rubrics_cmd)

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (OSError, DatasetError, RubricError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return code
