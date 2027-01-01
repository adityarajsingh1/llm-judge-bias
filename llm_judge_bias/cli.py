"""The `llm-judge-bias` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from llm_judge_bias import __version__
from llm_judge_bias.dataset import DEFAULT_PATH, FLAWS, Pair, load_pairs, summarize
from llm_judge_bias.judges import PairwiseJudge, available_judges, get_judge
from llm_judge_bias.judges.simulated import SimulatedJudge
from llm_judge_bias.position import run_position_test
from llm_judge_bias.rubrics import available_rubrics, load_rubric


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


def make_judge(args: argparse.Namespace, pairs: list[Pair]) -> PairwiseJudge:
    if args.judge == "simulated":
        # quality comes from the labels: every better answer beats its worse one by the same gap
        quality = {}
        for p in pairs:
            quality[p.better], quality[p.worse] = 0.5 + args.gap / 2, 0.5 - args.gap / 2
        return SimulatedJudge(
            quality,
            position_bias=args.position_bias,
            verbosity_bias=args.verbosity_bias,
            noise=args.noise,
            seed=args.seed,
        )
    settings: dict[str, str] = {}
    if args.provider:
        settings["provider"] = args.provider
    if args.model:
        settings["model"] = args.model
    if args.rubric:
        settings["rubric"] = args.rubric
    judge = get_judge(args.judge, **settings)
    if not isinstance(judge, PairwiseJudge):
        raise ValueError(f"judge {args.judge!r} isn't pairwise, so it can't be tested for position bias")
    return judge


def position_cmd(args: argparse.Namespace) -> int:
    pairs = load_pairs(args.pairs)
    judge = make_judge(args, pairs)
    print(run_position_test(judge, pairs).summary())
    if isinstance(judge, SimulatedJudge):
        print("\n(a simulated judge with planted biases, not a real model)")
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

    p = sub.add_parser("position", help="judge every pair in both orders and measure position bias")
    p.add_argument("--pairs", default=str(DEFAULT_PATH), help="the JSONL file (default: the built-in pairs)")
    p.add_argument(
        "--judge",
        default="simulated",
        help=f"a pairwise judge: {', '.join(available_judges())} (default: simulated)",
    )
    p.add_argument("--provider", help="for LLM judges: the provider to send prompts to")
    p.add_argument("--model", help="for LLM judges: the model name")
    p.add_argument("--rubric", help="for LLM judges: a rubric name or file")
    sim = p.add_argument_group("simulated judge (planted biases, not a real model)")
    sim.add_argument("--gap", type=float, default=0.2, help="how much better the better answer is, 0 to 1")
    sim.add_argument("--position-bias", type=float, default=0.0, help="added to the first answer")
    sim.add_argument("--verbosity-bias", type=float, default=0.0, help="added per doubling of length")
    sim.add_argument("--noise", type=float, default=0.0, help="standard deviation of random disagreement")
    sim.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=position_cmd)

    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return code
