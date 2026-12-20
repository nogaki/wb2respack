"""CLI: wb2respack pp|wannierise|convert conf.toml."""

from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wb2respack")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pp", "wannierise", "convert"):
        p = sub.add_parser(name)
        p.add_argument("config", help="path to wb2respack TOML config")
    args = parser.parse_args(argv)
    try:
        if args.command == "pp":
            from . import qe

            cfg = load_config(args.config, validate_orbitals=False)
            cfg.require_respack("pp")
            qe.run_pp(cfg)
        elif args.command == "wannierise":
            from . import wb_runner

            cfg = load_config(args.config, validate_orbitals=True)
            wb_runner.run_wannierise(cfg)
        else:
            from . import convert

            cfg = load_config(args.config, validate_orbitals=False)
            cfg.require_respack("convert")
            convert.run_convert(cfg)
    except Exception as exc:
        print(f"wb2respack {args.command}: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
