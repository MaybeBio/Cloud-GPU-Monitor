from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from cloudgpu.adapters.mornai import MornAIAdapter
from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer, filter_offers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cloudgpu",
        description="国内云 GPU 算力平台空闲监控（只读）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    mornai = subparsers.add_parser("mornai", help="晨涧云只读库存快照")
    mornai.add_argument(
        "--kind",
        choices=("cloud", "container", "both"),
        default="cloud",
        help="云主机、云容器或两者（默认 cloud）",
    )
    mornai.add_argument(
        "--gpu",
        action="append",
        default=[],
        metavar="TEXT",
        help="型号子串，可重复；如 4090、A100",
    )
    mornai.add_argument(
        "--min-free",
        type=int,
        default=None,
        metavar="N",
        help="最少空闲卡数（默认 1）",
    )
    mornai.add_argument(
        "--all",
        action="store_true",
        help="包含 0 空闲的型号，等价于 --min-free 0",
    )
    mornai.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 而不是文本表格",
    )
    return parser


def main(
    argv: Optional[list[str]] = None,
    adapter=None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "mornai":
        return 2

    active = adapter or MornAIAdapter()
    min_free = (
        0
        if args.all
        else (args.min_free if args.min_free is not None else 1)
    )
    kinds = ("cloud", "container") if args.kind == "both" else (args.kind,)

    try:
        raw_offers = []
        for kind in kinds:
            raw_offers.extend(active.list_offers(kind=kind))
        checked_at = raw_offers[0].checked_at if raw_offers else ""
        offers = filter_offers(
            raw_offers,
            gpu_patterns=args.gpu,
            min_free=min_free,
        )
    except AdapterError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        print(f"错误: {exc}", file=sys.stderr)
        return 3

    if args.json:
        print(
            json.dumps(
                {
                    "platform": active.platform,
                    "kind": args.kind,
                    "checked_at": checked_at,
                    "offers": [offer.to_dict() for offer in offers],
                },
                ensure_ascii=False,
            )
        )
    else:
        _print_offers(offers)
    return 0


def _print_offers(offers: Sequence[GpuOffer]) -> None:
    print(f"{'KIND':<9} {'GPU':<24} {'MEM':<5} {'FREE':>4}")
    print(f"{'-' * 9} {'-' * 24} {'-' * 5} {'-' * 4}")
    for offer in offers:
        memory = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        kind = offer.service_kind or "-"
        print(
            f"{kind:<9} {offer.display_name:<24} "
            f"{memory:<5} {offer.free:>4}"
        )
    print()
    print("提示：晨涧云仅提供全平台空闲卡总数（无地区/价格/同机信息）。")


if __name__ == "__main__":
    raise SystemExit(main())
