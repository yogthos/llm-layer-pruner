"""CLI for layer-pruner: analyze and prune redundant layers from GGUF models."""

import argparse
import sys
from pathlib import Path

from layer_pruner.gguf import get_model_info
from layer_pruner.analyze import print_analysis, prune_recommendation, is_pre_ln
from layer_pruner.prune import prune_layers


def cmd_analyze(args):
    """Analyze a GGUF model and show layer redundancy."""
    path = Path(args.model)
    if not path.exists():
        print(f"Error: model not found: {path}", file=sys.stderr)
        sys.exit(1)

    info = get_model_info(path)
    total_layers = info["block_count"]

    if total_layers == 0:
        print(f"Error: could not determine layer count for {path}", file=sys.stderr)
        sys.exit(1)

    print_analysis(
        total_layers=total_layers,
        architecture=info["architecture"],
        keep_first=args.keep_first,
        keep_last=args.keep_last,
    )


def cmd_prune(args):
    """Prune layers from a GGUF model."""
    input_path = Path(args.model)
    if not input_path.exists():
        print(f"Error: model not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)

    # Determine layers to prune
    if args.layers:
        layers = [int(n.strip()) for n in args.layers.split(",") if n.strip()]
    else:
        info = get_model_info(input_path)
        total_layers = info["block_count"]
        if total_layers == 0:
            print(f"Error: could not determine layer count for {input_path}", file=sys.stderr)
            sys.exit(1)

        if not is_pre_ln(info["architecture"]):
            print(
                f"Warning: architecture '{info['architecture']}' may not be Pre-LN. "
                "Pruning deep layers may harm quality. Use --layers to specify manually.",
                file=sys.stderr,
            )

        drop_count = args.drop or 0
        layers = prune_recommendation(
            total_layers=total_layers,
            architecture=info["architecture"],
            drop_count=drop_count,
            keep_first=args.keep_first,
            keep_last=args.keep_last,
        )

        if not layers:
            print("No layers identified for pruning.", file=sys.stderr)
            sys.exit(1)

        print(f"Auto-selected layers to prune: {layers}")

    prune_layers(
        input_path=input_path,
        output_path=output_path,
        layers=layers,
        quant_type=args.quant_type,
        dry_run=args.dry_run,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Identify and prune redundant layers from GGUF models."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # analyze subcommand
    p_analyze = sub.add_parser("analyze", help="Analyze layer redundancy")
    p_analyze.add_argument("model", help="Path to GGUF model")
    p_analyze.add_argument("--keep-first", type=int, default=1,
                           help="Number of early layers to protect (default: 1)")
    p_analyze.add_argument("--keep-last", type=int, default=1,
                           help="Number of final layers to protect (default: 1)")
    p_analyze.set_defaults(func=cmd_analyze)

    # prune subcommand
    p_prune = sub.add_parser("prune", help="Prune layers from a GGUF model")
    p_prune.add_argument("model", help="Path to input GGUF model")
    p_prune.add_argument("output", help="Path for pruned output GGUF")
    p_prune.add_argument("--layers", help="Comma-separated layer indices to prune (auto-detected if omitted)")
    p_prune.add_argument("--drop", type=int, default=0,
                         help="Number of layers to drop (0 = auto-select highly redundant)")
    p_prune.add_argument("--keep-first", type=int, default=1,
                         help="Number of early layers to protect (default: 1)")
    p_prune.add_argument("--keep-last", type=int, default=1,
                         help="Number of final layers to protect (default: 1)")
    p_prune.add_argument("--quant-type", default="Q8_0",
                         help="Output quantization type (default: Q8_0)")
    p_prune.add_argument("--dry-run", action="store_true",
                         help="Print command without executing")
    p_prune.set_defaults(func=cmd_prune)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
