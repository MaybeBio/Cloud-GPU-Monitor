from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from cloudgpu.adapters.autodl import AutoDLAdapter
from cloudgpu.adapters.gongji import GongjiAdapter
from cloudgpu.adapters.gpugeek import GPUGeekAdapter
from cloudgpu.adapters.gpushare import (
    GpuShareAdapter,
    is_valid_cuda_version,
)
from cloudgpu.adapters.matpool import MatpoolAdapter
from cloudgpu.adapters.mornai import MornAIAdapter
from cloudgpu.autodl_buy import (
    BuyBlockedError,
    NoCandidateError,
    execute_buy,
    prepare_buy,
    reconcile_orders,
)
from cloudgpu.config import (
    ConfigError,
    KNOWN_PLATFORMS,
    load_config,
)
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    OrderRejectedError,
    OrderUncertainError,
    TaskRejectedError,
    TaskUncertainError,
    safe_error_text,
)
from cloudgpu.gongji_deploy import (
    DeployBlockedError,
    NoResourceError,
    execute_deploy,
    lazy_sweep,
    prepare_deploy,
    reconcile_pending,
    sweep_ttl,
)
from cloudgpu.gongji_state import (
    GongjiPendingStore,
    GongjiStateError,
    GongjiTtlStore,
)
from cloudgpu.grab import (
    load_grab_options,
    plan_grab,
    run_execute,
    run_shadow,
)
from cloudgpu.grab_store import GrabStore, GrabStoreError
from cloudgpu.jobs import (
    _gongji_prefixes,
    _gpugeek_prefixes,
    _matpool_prefixes,
    build_jobs,
)
from cloudgpu.lock import FileLock, LockError
from cloudgpu.models import GpuOffer, filter_offers
from cloudgpu.notify import (
    CompositeNotifier,
    NotifierConfigError,
    build_notifiers,
)
from cloudgpu.orders import OrderStore
from cloudgpu.snapshot import collect_snapshot
from cloudgpu.watch import (
    SchedulerOptions,
    WatchOptions,
    WatchState,
    _credential_hint,
    run_watch,
    run_watch_jobs,
)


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

    watch = subparsers.add_parser(
        "watch",
        help="持续轮询并在有卡时提醒",
    )
    watch.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="JSON 配置文件，多平台模式",
    )
    watch.add_argument(
        "--platform",
        choices=(
            "mornai", "autodl", "gpushare", "gongji",
            "matpool", "gpugeek",
        ),
        default=None,
        help="单平台模式：mornai、autodl、gpushare、gongji、matpool、gpugeek",
    )
    watch.add_argument(
        "--kind",
        choices=("cloud", "container", "both", "bms"),
        default=None,
        help="MornAI/GPUGeek 市场类型；GPUGeek 支持 bms",
    )
    watch.add_argument(
        "--scope",
        choices=("region", "machine"),
        default=None,
        help="AutoDL：地区级或机器级（默认 region）",
    )
    watch.add_argument(
        "--region",
        action="append",
        default=[],
        metavar="TEXT",
        help="AutoDL 地区名、机房名或 region_sign，可重复",
    )
    watch.add_argument(
        "--gpu",
        action="append",
        default=[],
        metavar="TEXT",
        help="型号；地区级用子串，机器级必须是完整型号",
    )
    watch.add_argument(
        "--token-file",
        default=None,
        metavar="PATH",
        help="需要登录的平台 token 文件",
    )
    watch.add_argument(
        "--min-free",
        type=int,
        default=None,
        metavar="N",
        help="最少空闲卡数（默认 1，必须 >= 1）",
    )
    watch.add_argument(
        "--max-price",
        type=float,
        default=None,
        metavar="N",
        help="gpushare：最高单价（元/小时）",
    )
    watch.add_argument(
        "--min-vram",
        type=float,
        default=None,
        metavar="N",
        help="gpushare：最低显存 GiB",
    )
    watch.add_argument(
        "--min-ram",
        type=float,
        default=None,
        metavar="N",
        help="gpushare：最低每卡内存 GiB",
    )
    watch.add_argument(
        "--min-cuda",
        default=None,
        help="gpushare：最低 CUDA 版本，如 12.4",
    )
    watch.add_argument(
        "--interval",
        type=float,
        default=None,
        metavar="SECONDS",
        help="轮询间隔秒数（默认 30，最低 5）",
    )
    watch.add_argument(
        "--jitter",
        type=float,
        default=None,
        metavar="SECONDS",
        help="每轮额外随机抖动上限（默认 5）",
    )
    watch.add_argument(
        "--notify",
        default=None,
        metavar="CHANNELS",
        help="逗号分隔：terminal,desktop,serverchan,pushplus,wxpusher,wecom",
    )
    watch.add_argument(
        "--state-file",
        default=None,
        metavar="PATH",
        help="状态文件（默认 ~/.cloudgpu/state.json）",
    )
    watch.add_argument(
        "--once",
        action="store_true",
        help="只检查一轮，适合 cron",
    )
    watch.add_argument(
        "--quiet",
        action="store_true",
        help="不打印每轮摘要",
    )
    watch.add_argument(
        "--json",
        action="store_true",
        help="与 --once 一起使用，输出本轮事件和状态",
    )

    autodl = subparsers.add_parser("autodl", help="AutoDL 只读查询")
    autodl_sub = autodl.add_subparsers(
        dest="autodl_command",
        required=True,
    )

    autodl_models = autodl_sub.add_parser("models", help="型号目录")
    autodl_models.add_argument("--json", action="store_true")
    autodl_models.add_argument("--token-file", default=None)

    autodl_regions = autodl_sub.add_parser("regions", help="地区列表")
    autodl_regions.add_argument("--json", action="store_true")
    autodl_regions.add_argument("--token-file", default=None)

    autodl_offers = autodl_sub.add_parser(
        "offers", help="地区级空闲数"
    )
    autodl_offers.add_argument(
        "--region", action="append", default=[], metavar="TEXT"
    )
    autodl_offers.add_argument(
        "--gpu", action="append", default=[], metavar="TEXT"
    )
    autodl_offers.add_argument(
        "--min-free", type=int, default=1, metavar="N"
    )
    autodl_offers.add_argument(
        "--all", action="store_true", help="包含 0 空闲的型号"
    )
    autodl_offers.add_argument("--json", action="store_true")
    autodl_offers.add_argument("--token-file", default=None)

    autodl_machines = autodl_sub.add_parser(
        "machines", help="机器明细"
    )
    autodl_machines.add_argument("--region", required=True)
    autodl_machines.add_argument("--gpu", required=True)
    autodl_machines.add_argument(
        "--min-idle", type=int, default=1, metavar="N"
    )
    autodl_machines.add_argument("--json", action="store_true")
    autodl_machines.add_argument("--token-file", default=None)

    autodl_images = autodl_sub.add_parser(
        "images", help="可用镜像"
    )
    autodl_images.add_argument("--gpu", required=True)
    autodl_images.add_argument("--json", action="store_true")
    autodl_images.add_argument("--token-file", default=None)

    autodl_buy = autodl_sub.add_parser(
        "buy", help="准备/执行 payg 下单"
    )
    autodl_buy.add_argument("--gpu", required=True)
    autodl_buy.add_argument("--image", required=True)
    autodl_buy.add_argument(
        "--count", type=int, default=1, metavar="N"
    )
    autodl_buy.add_argument("--region", default=None)
    autodl_buy.add_argument(
        "--max-hourly", type=float, default=None, metavar="N"
    )
    autodl_buy.add_argument(
        "--name-prefix", default="cloudgpu"
    )
    autodl_buy.add_argument(
        "--execute", action="store_true"
    )
    autodl_buy.add_argument("--json", action="store_true")
    autodl_buy.add_argument("--token-file", default=None)

    autodl_instances = autodl_sub.add_parser(
        "instances", help="当前实例"
    )
    autodl_instances.add_argument("--json", action="store_true")
    autodl_instances.add_argument(
        "--expiring", type=float, default=None, metavar="DAYS",
        help="只显示 DAYS 天内到期的实例",
    )
    autodl_instances.add_argument("--token-file", default=None)

    autodl_stop = autodl_sub.add_parser(
        "stop", help="关机实例（默认 dry-run）"
    )
    autodl_stop.add_argument("uuid")
    autodl_stop.add_argument("--execute", action="store_true")
    autodl_stop.add_argument("--json", action="store_true")
    autodl_stop.add_argument("--token-file", default=None)

    autodl_start = autodl_sub.add_parser(
        "start", help="开机实例（默认 dry-run）"
    )
    autodl_start.add_argument("uuid")
    autodl_start.add_argument("--execute", action="store_true")
    autodl_start.add_argument("--json", action="store_true")
    autodl_start.add_argument("--token-file", default=None)

    autodl_balance = autodl_sub.add_parser(
        "balance", help="查询账户余额"
    )
    autodl_balance.add_argument("--json", action="store_true")
    autodl_balance.add_argument(
        "--min", type=float, default=None, metavar="N",
        help="余额低于 N 元时返回 3，适合 cron 提醒",
    )
    autodl_balance.add_argument("--token-file", default=None)

    autodl_orders = autodl_sub.add_parser(
        "orders", help="本地订单台账"
    )
    autodl_orders.add_argument("--json", action="store_true")
    autodl_orders.add_argument(
        "--reconcile", action="store_true"
    )
    autodl_orders.add_argument(
        "--resolve", type=int, default=None, metavar="ID"
    )
    autodl_orders.add_argument(
        "--not-created", action="store_true"
    )
    autodl_orders.add_argument("--token-file", default=None)

    gpushare = subparsers.add_parser(
        "gpushare", help="恒源云只读查询"
    )
    gpushare_sub = gpushare.add_subparsers(
        dest="gpushare_command",
        required=True,
    )

    gpushare_machines = gpushare_sub.add_parser(
        "machines", help="机器明细"
    )
    gpushare_machines.add_argument("--gpu", default=None)
    gpushare_machines.add_argument("--region", default=None)
    gpushare_machines.add_argument(
        "--min-free", type=int, default=1, metavar="N"
    )
    gpushare_machines.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    gpushare_machines.add_argument(
        "--min-vram", type=float, default=None, metavar="N"
    )
    gpushare_machines.add_argument(
        "--min-ram", type=float, default=None, metavar="N"
    )
    gpushare_machines.add_argument("--min-cuda", default=None)
    gpushare_machines.add_argument("--json", action="store_true")
    gpushare_machines.add_argument("--token-file", default=None)

    gpushare_models = gpushare_sub.add_parser(
        "models", help="型号目录"
    )
    gpushare_models.add_argument("--json", action="store_true")
    gpushare_models.add_argument("--token-file", default=None)

    gpushare_regions = gpushare_sub.add_parser(
        "regions", help="地区目录"
    )
    gpushare_regions.add_argument("--json", action="store_true")
    gpushare_regions.add_argument("--token-file", default=None)

    gongji = subparsers.add_parser(
        "gongji", help="共绩算力只读查询"
    )
    gongji_sub = gongji.add_subparsers(
        dest="gongji_command",
        required=True,
    )

    gongji_resources = gongji_sub.add_parser(
        "resources", help="GPU 资源"
    )
    gongji_resources.add_argument("--gpu", default=None)
    gongji_resources.add_argument("--region", default=None)
    gongji_resources.add_argument(
        "--min-free", type=int, default=1, metavar="N"
    )
    gongji_resources.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    gongji_resources.add_argument(
        "--min-vram", type=float, default=None, metavar="N"
    )
    gongji_resources.add_argument(
        "--min-ram", type=float, default=None, metavar="N"
    )
    gongji_resources.add_argument("--json", action="store_true")
    gongji_resources.add_argument("--token-file", default=None)

    gongji_models = gongji_sub.add_parser("models", help="型号目录")
    gongji_models.add_argument("--json", action="store_true")
    gongji_models.add_argument("--token-file", default=None)

    gongji_regions = gongji_sub.add_parser("regions", help="地区目录")
    gongji_regions.add_argument("--json", action="store_true")
    gongji_regions.add_argument("--token-file", default=None)

    gongji_tasks = gongji_sub.add_parser(
        "tasks", help="任务列表"
    )
    gongji_tasks.add_argument(
        "--status", default="Running,Pending,Paused"
    )
    gongji_tasks.add_argument(
        "--reconcile", action="store_true"
    )
    gongji_tasks.add_argument(
        "--resolve", default=None, metavar="NAME"
    )
    gongji_tasks.add_argument(
        "--not-created", action="store_true"
    )
    gongji_tasks.add_argument("--json", action="store_true")
    gongji_tasks.add_argument("--token-file", default=None)

    gongji_task = gongji_sub.add_parser("task", help="任务详情")
    gongji_task.add_argument("task_id", type=int)
    gongji_task.add_argument("--json", action="store_true")
    gongji_task.add_argument("--token-file", default=None)

    gongji_deploy = gongji_sub.add_parser(
        "deploy", help="准备/执行弹性部署"
    )
    gongji_deploy.add_argument("--gpu", required=True)
    gongji_deploy.add_argument(
        "--count", type=int, default=1, metavar="N"
    )
    gongji_deploy.add_argument("--image", required=True)
    gongji_deploy.add_argument(
        "--port", type=int, action="append", default=None
    )
    gongji_deploy.add_argument("--region", default=None)
    gongji_deploy.add_argument(
        "--ttl", type=int, default=None, metavar="SECONDS"
    )
    gongji_deploy.add_argument(
        "--max-hourly", type=float, default=None, metavar="N"
    )
    gongji_deploy.add_argument(
        "--name-prefix", default="cloudgpu"
    )
    gongji_deploy.add_argument(
        "--execute", action="store_true"
    )
    gongji_deploy.add_argument("--json", action="store_true")
    gongji_deploy.add_argument("--token-file", default=None)

    for action in ("pause", "resume", "stop"):
        action_parser = gongji_sub.add_parser(
            action, help=f"{action} 任务"
        )
        action_parser.add_argument("task_id", type=int)
        if action == "stop":
            action_parser.add_argument(
                "--force", action="store_true"
            )
        action_parser.add_argument(
            "--json", action="store_true"
        )
        action_parser.add_argument(
            "--token-file", default=None
        )

    gongji_ttl = gongji_sub.add_parser("ttl", help="TTL 管理")
    gongji_ttl_sub = gongji_ttl.add_subparsers(
        dest="gongji_ttl_command", required=True
    )
    gongji_ttl_list = gongji_ttl_sub.add_parser(
        "list", help="TTL 列表"
    )
    gongji_ttl_list.add_argument("--json", action="store_true")
    gongji_ttl_list.add_argument("--token-file", default=None)
    gongji_ttl_sweep = gongji_ttl_sub.add_parser(
        "sweep", help="扫描过期任务"
    )
    gongji_ttl_sweep.add_argument(
        "--execute", action="store_true"
    )
    gongji_ttl_sweep.add_argument("--json", action="store_true")
    gongji_ttl_sweep.add_argument("--token-file", default=None)
    gongji_ttl_rm = gongji_ttl_sub.add_parser(
        "rm", help="移除 TTL 条目"
    )
    gongji_ttl_rm.add_argument("task_id", type=int)
    gongji_ttl_rm.add_argument("--json", action="store_true")
    gongji_ttl_rm.add_argument("--token-file", default=None)

    matpool = subparsers.add_parser(
        "matpool", help="矩池云只读查询"
    )
    matpool_sub = matpool.add_subparsers(
        dest="matpool_command",
        required=True,
    )

    matpool_machines = matpool_sub.add_parser(
        "machines", help="机器明细"
    )
    matpool_machines.add_argument("--gpu", default=None)
    matpool_machines.add_argument("--region", default=None)
    matpool_machines.add_argument(
        "--min-free", type=int, default=1, metavar="N"
    )
    matpool_machines.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    matpool_machines.add_argument(
        "--min-vram", type=float, default=None, metavar="N"
    )
    matpool_machines.add_argument(
        "--min-ram", type=float, default=None, metavar="N"
    )
    matpool_machines.add_argument("--json", action="store_true")

    matpool_models = matpool_sub.add_parser(
        "models", help="型号目录"
    )
    matpool_models.add_argument("--json", action="store_true")

    matpool_regions = matpool_sub.add_parser(
        "regions", help="地区目录"
    )
    matpool_regions.add_argument("--json", action="store_true")

    gpugeek = subparsers.add_parser(
        "gpugeek", help="GPUGeek 只读查询"
    )
    gpugeek_sub = gpugeek.add_subparsers(
        dest="gpugeek_command",
        required=True,
    )

    gpugeek_offers = gpugeek_sub.add_parser(
        "offers", help="云端市场"
    )
    gpugeek_offers.add_argument("--gpu", default=None)
    gpugeek_offers.add_argument("--region", default=None)
    gpugeek_offers.add_argument(
        "--min-free", type=int, default=1, metavar="N"
    )
    gpugeek_offers.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    gpugeek_offers.add_argument(
        "--min-vram", type=float, default=None, metavar="N"
    )
    gpugeek_offers.add_argument(
        "--min-ram", type=float, default=None, metavar="N"
    )
    gpugeek_offers.add_argument("--json", action="store_true")

    gpugeek_bms = gpugeek_sub.add_parser(
        "bms", help="BMS 裸金属市场"
    )
    gpugeek_bms.add_argument("--gpu", default=None)
    gpugeek_bms.add_argument("--region", default=None)
    gpugeek_bms.add_argument(
        "--min-available", type=int, default=1, metavar="N"
    )
    gpugeek_bms.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    gpugeek_bms.add_argument(
        "--min-vram", type=float, default=None, metavar="N"
    )
    gpugeek_bms.add_argument(
        "--min-ram", type=float, default=None, metavar="N"
    )
    gpugeek_bms.add_argument("--json", action="store_true")

    gpugeek_models = gpugeek_sub.add_parser(
        "models", help="型号目录"
    )
    gpugeek_models.add_argument(
        "--kind", choices=("cloud", "bms"), default="cloud"
    )
    gpugeek_models.add_argument("--json", action="store_true")

    gpugeek_regions = gpugeek_sub.add_parser(
        "regions", help="地区目录"
    )
    gpugeek_regions.add_argument(
        "--kind", choices=("cloud", "bms"), default="cloud"
    )
    gpugeek_regions.add_argument("--json", action="store_true")

    find = subparsers.add_parser(
        "find", help="跨平台空闲快照"
    )
    find.add_argument("--config", required=True)
    find.add_argument(
        "--platform",
        action="append",
        choices=tuple(sorted(KNOWN_PLATFORMS)),
        default=[],
    )
    find.add_argument(
        "--gpu",
        action="append",
        default=[],
        metavar="TEXT",
    )
    find.add_argument("--json", action="store_true")

    grab = subparsers.add_parser(
        "grab", help="AutoDL 抢卡（默认只输出计划）"
    )
    grab.add_argument("--config", required=True)
    grab.add_argument("--target", required=True)
    grab.add_argument(
        "action",
        nargs="?",
        choices=["reset"],
        default=None,
        help="reset: 清理无阻塞订单的抢卡状态",
    )
    grab.add_argument(
        "--image", default=None, metavar="ID",
        help="下单镜像 ID（也可在 target.grab.image 配置）",
    )
    grab.add_argument(
        "--count", type=int, default=None, metavar="N",
        help="同机需要的卡数，默认 1",
    )
    grab.add_argument(
        "--max-hourly", type=float, default=None, metavar="N",
        help="可接受的每小时总价上限，--execute 必填",
    )
    grab.add_argument(
        "--max-attempts", type=int, default=None, metavar="N",
        help="最大下单尝试次数，与 --deadline 至少给一个",
    )
    grab.add_argument(
        "--deadline", default=None,
        help="停止抢卡的 ISO8601 截止时间（需带时区）",
    )
    grab.add_argument(
        "--interval", type=float, default=None,
        metavar="SECONDS",
        help="轮询间隔秒数，最小 5",
    )
    grab_mode = grab.add_mutually_exclusive_group()
    grab_mode.add_argument(
        "--shadow", action="store_true",
        help="只演练下单流程，不真实提交",
    )
    grab_mode.add_argument(
        "--execute", action="store_true",
        help="真实抢卡（需要价格上限）",
    )

    tui = subparsers.add_parser(
        "tui", help="Linux 终端监控面板"
    )
    tui.add_argument("--config", default=None)
    tui.add_argument("--platform", default=None)
    tui.add_argument("--target", default=None)
    tui.add_argument("--gpu", default="")
    tui.add_argument(
        "--min-free", type=int, default=0, metavar="N"
    )
    tui.add_argument(
        "--max-price", type=float, default=None, metavar="N"
    )
    tui.add_argument(
        "--sort",
        choices=(
            "price-asc", "price-desc",
            "hour-asc", "hour-desc", "day-asc", "day-desc",
            "week-asc", "week-desc", "month-asc", "month-desc",
            "free-desc", "target",
        ),
        default="hour-asc",
    )

    web = subparsers.add_parser(
        "web", help="Linux Web 监控面板（本机/局域网）"
    )
    web.add_argument("--config", default=None)
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8787)
    web.add_argument("--no-open", action="store_true")
    web.add_argument("--allow-lan", action="store_true")

    desktop = subparsers.add_parser(
        "desktop", help="Windows GUI（Linux 请用 tui/web）"
    )
    desktop.add_argument("--config", default=None)

    doctor = subparsers.add_parser(
        "doctor", help="配置、凭据与监控安全检查"
    )
    doctor.add_argument("--config", default=None)
    doctor.add_argument("--check-api", action="store_true")
    doctor.add_argument("--json", action="store_true")
    return parser


def main(
    argv: Optional[list[str]] = None,
    adapter=None,
    adapters=None,
    notifiers=None,
    state=None,
    sleeper=None,
    clock=None,
    random_func=None,
    env=None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "mornai":
        return _run_mornai(args, adapter)
    if args.command == "watch":
        return _run_watch_command(
            args,
            adapter=adapter,
            adapters=adapters,
            notifiers=notifiers,
            state=state,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
            env=env,
        )
    if args.command == "autodl":
        return _run_autodl(args, adapter=adapter, env=env)
    if args.command == "gpushare":
        return _run_gpushare(args, adapter=adapter, env=env)
    if args.command == "gongji":
        return _run_gongji(args, adapter=adapter, env=env)
    if args.command == "matpool":
        return _run_matpool(args, adapter=adapter)
    if args.command == "gpugeek":
        return _run_gpugeek(args, adapter=adapter)
    if args.command == "find":
        return _run_find(args, adapters=adapters, env=env)
    if args.command == "grab":
        return _run_grab(args, adapter=adapter, env=env)
    if args.command == "tui":
        return _run_tui(args, adapters=adapters, env=env)
    if args.command == "web":
        return _run_web(args, adapters=adapters, env=env)
    if args.command == "desktop":
        return _run_desktop(args)
    if args.command == "doctor":
        return _run_doctor(args, adapters=adapters, env=env)
    return 2


def _run_mornai(args, adapter=None) -> int:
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


def _run_config_watch(
    args,
    *,
    adapters=None,
    state=None,
    sleeper=None,
    clock=None,
    random_func=None,
    env=None,
) -> int:
    if (
        args.platform is not None
        or args.kind is not None
        or args.scope is not None
        or args.region
        or args.gpu
        or args.token_file is not None
        or args.min_free is not None
        or args.interval is not None
        or args.jitter is not None
        or args.max_price is not None
        or args.min_vram is not None
        or args.min_ram is not None
        or args.min_cuda is not None
    ):
        print(
            "错误: --config 不能与单平台目标参数混用",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    state_path = (
        Path(args.state_file).expanduser()
        if args.state_file
        else Path(config.state_file).expanduser()
    )
    lock = FileLock(Path(str(state_path) + ".lock"))
    try:
        try:
            lock.acquire()
        except LockError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 3

        active_state = (
            state if state is not None else WatchState.load(state_path)
        )
        override = None
        if args.notify is not None:
            override = tuple(
                name.strip()
                for name in args.notify.split(",")
                if name.strip()
            )
        elif args.json:
            override = ()

        resolved_env = os.environ if env is None else env
        terminal_stream = sys.stderr if args.json else sys.stdout

        def notifier_builder(names):
            return CompositeNotifier(
                build_notifiers(
                    names,
                    env=resolved_env,
                    stream=terminal_stream,
                )
            )

        try:
            jobs = build_jobs(
                config,
                adapters=adapters,
                env=resolved_env,
                notify_override=override,
                notifier_builder=notifier_builder,
            )
        except AuthRequiredError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        except NotifierConfigError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        except AuthFailedError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 3
        except AdapterError as exc:
            print(f"错误: {safe_error_text(exc)}", file=sys.stderr)
            return 3
        except ValueError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2

        options = SchedulerOptions(
            interval=config.interval,
            jitter=config.jitter,
            once=args.once,
            quiet=args.quiet or args.json,
            state_path=state_path,
            json_output=args.json,
        )
        return run_watch_jobs(
            jobs,
            active_state,
            options,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
        )
    finally:
        lock.release()


def _run_watch_command(
    args,
    *,
    adapter=None,
    adapters=None,
    notifiers=None,
    state=None,
    sleeper=None,
    clock=None,
    random_func=None,
    env=None,
) -> int:
    if args.json and not args.once:
        print("错误: --json 只能与 --once 一起使用", file=sys.stderr)
        return 2

    if args.config:
        return _run_config_watch(
            args,
            adapters=adapters,
            state=state,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
            env=env,
        )

    args.interval = 30.0 if args.interval is None else args.interval
    args.jitter = 5.0 if args.jitter is None else args.jitter
    args.min_free = 1 if args.min_free is None else args.min_free

    if args.interval < 5:
        print("错误: --interval 不能小于 5 秒", file=sys.stderr)
        return 2
    if args.jitter < 0:
        print("错误: --jitter 不能为负数", file=sys.stderr)
        return 2
    if args.min_free < 1:
        print("错误: --min-free 不能小于 1", file=sys.stderr)
        return 2

    args.platform = args.platform or "mornai"

    if args.notify is None:
        names = [] if args.json else ["terminal"]
    else:
        names = [
            name.strip()
            for name in args.notify.split(",")
            if name.strip()
        ]

    resolved_env = os.environ if env is None else env
    terminal_stream = sys.stderr if args.json else sys.stdout
    try:
        if notifiers is not None:
            active_notifier = CompositeNotifier(notifiers)
        else:
            active_notifier = CompositeNotifier(
                build_notifiers(
                    names,
                    env=resolved_env,
                    stream=terminal_stream,
                )
            )
    except NotifierConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    state_path = (
        Path(args.state_file).expanduser()
        if args.state_file
        else default_state_path()
    )
    lock = FileLock(Path(str(state_path) + ".lock"))
    try:
        lock.acquire()
    except LockError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    try:
        return _run_single_watch(
            args,
            adapter=adapter,
            active_notifier=active_notifier,
            state=state,
            state_path=state_path,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
            resolved_env=resolved_env,
        )
    finally:
        lock.release()


def _run_single_watch(
    args,
    *,
    adapter=None,
    active_notifier=None,
    state=None,
    state_path=None,
    sleeper=None,
    clock=None,
    random_func=None,
    resolved_env=None,
) -> int:
    active_state = state if state is not None else WatchState.load(state_path)
    fetch_offers = None
    reset_prefixes = ()
    credential_hint = ""

    try:
        if args.platform not in (
            "gpushare", "gongji", "matpool", "gpugeek"
        ) and any(
            value is not None
            for value in (
                args.max_price,
                args.min_vram,
                args.min_ram,
                args.min_cuda,
            )
        ):
            print(
                "错误: --max-price/--min-vram/--min-ram "
                "仅部分平台支持",
                file=sys.stderr,
            )
            return 2
        if args.platform != "gpushare" and args.min_cuda is not None:
            print(
                "错误: --min-cuda 仅 gpushare 支持",
                file=sys.stderr,
            )
            return 2

        if args.platform == "mornai":
            if args.scope is not None:
                print(
                    "错误: MornAI 不支持 --scope",
                    file=sys.stderr,
                )
                return 2
            if args.region:
                print(
                    "错误: MornAI 不支持 --region",
                    file=sys.stderr,
                )
                return 2
            if args.token_file:
                print(
                    "错误: MornAI 不支持 --token-file",
                    file=sys.stderr,
                )
                return 2
            active = adapter or MornAIAdapter()
            kinds = (
                ("cloud", "container")
                if args.kind == "both"
                else (args.kind or "cloud",)
            )
        elif args.platform == "autodl":
            if args.kind is not None:
                print(
                    "错误: AutoDL 不支持 --kind，请用 "
                    "--scope/--region/--gpu",
                    file=sys.stderr,
                )
                return 2
            token_file = (
                Path(args.token_file).expanduser()
                if args.token_file
                else None
            )
            credential_hint = _credential_hint(
                "autodl", token_file=token_file
            )
            active = adapter or AutoDLAdapter(
                token_file=token_file,
                env=resolved_env,
            )
            if hasattr(active, "require_token"):
                active.require_token()

            scope = args.scope or "region"
            if scope == "region":
                kinds = ("region",)
                if args.region:
                    known_regions = active.list_regions()
                    names = {
                        region.region_name
                        for region in known_regions
                        if any(
                            pattern
                            in (
                                region.region_name,
                                region.data_center,
                                region.region_sign,
                            )
                            for pattern in args.region
                        )
                    }
                    if not names:
                        print(
                            "错误: 未找到匹配地区: "
                            + ", ".join(args.region),
                            file=sys.stderr,
                        )
                        return 2
                    reset_prefixes = tuple(
                        f"autodl|region|{name}|" for name in names
                    )
                else:
                    reset_prefixes = ("autodl|region|",)
                fetch_offers = lambda kind: active.list_offers(
                    kind="region",
                    regions=tuple(args.region),
                    models=tuple(args.gpu),
                )
            else:
                if len(args.region) != 1:
                    print(
                        "错误: 机器级监控需要恰好一个 --region",
                        file=sys.stderr,
                    )
                    return 2
                if len(args.gpu) != 1:
                    print(
                        "错误: 机器级监控需要恰好一个 --gpu",
                        file=sys.stderr,
                    )
                    return 2
                models = active.list_models()
                if args.gpu[0] not in {item.name for item in models}:
                    print(
                        f"错误: AutoDL 型号不存在: {args.gpu[0]}，"
                        "请用 autodl models 查看",
                        file=sys.stderr,
                    )
                    return 2
                known_regions = active.list_regions()
                matched_regions = [
                    region
                    for region in known_regions
                    if args.region[0]
                    in (
                        region.region_name,
                        region.data_center,
                        region.region_sign,
                    )
                ]
                if not matched_regions:
                    print(
                        f"错误: 未找到匹配地区: {args.region[0]}",
                        file=sys.stderr,
                    )
                    return 2
                region_name = matched_regions[0].region_name
                reset_prefixes = (
                    f"autodl|machine|{region_name}|{args.gpu[0]}|",
                )
                kinds = ("machine",)
                fetch_offers = lambda kind: active.list_machines(
                    region=args.region[0],
                    gpu_model=args.gpu[0],
                    min_idle=args.min_free,
                )
        elif args.platform == "gpushare":
            if args.kind is not None:
                print(
                    "错误: gpushare 不支持 --kind",
                    file=sys.stderr,
                )
                return 2
            if args.scope is not None and args.scope != "machine":
                print(
                    "错误: gpushare 只支持 --scope machine",
                    file=sys.stderr,
                )
                return 2
            if len(args.gpu) > 1:
                print(
                    "错误: gpushare 最多一个 --gpu",
                    file=sys.stderr,
                )
                return 2
            if len(args.region) > 1:
                print(
                    "错误: gpushare 最多一个 --region",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            if args.min_cuda is not None and not is_valid_cuda_version(
                args.min_cuda
            ):
                print(
                    "错误: --min-cuda 不是合法版本号",
                    file=sys.stderr,
                )
                return 2

            token_file = (
                Path(args.token_file).expanduser()
                if args.token_file
                else None
            )
            credential_hint = _credential_hint(
                "gpushare", token_file=token_file
            )
            active = adapter or GpuShareAdapter(
                token_file=token_file,
                env=resolved_env,
            )
            if hasattr(active, "require_token"):
                active.require_token()

            known_models = active.list_models()
            known_regions = active.list_regions()
            model_names = [
                item["name"]
                for item in known_models
                if not args.gpu
                or args.gpu[0].casefold() in item["name"].casefold()
            ]
            region_names = [
                item["name"]
                for item in known_regions
                if not args.region
                or args.region[0].casefold() in item["name"].casefold()
            ]
            if args.gpu and not model_names:
                print(
                    f"错误: 恒源云型号不存在: {args.gpu[0]}",
                    file=sys.stderr,
                )
                return 2
            if args.region and not region_names:
                print(
                    f"错误: 恒源云地区不存在: {args.region[0]}",
                    file=sys.stderr,
                )
                return 2

            if not args.gpu and not args.region:
                reset_prefixes = ("gpushare|machine|",)
            elif args.region and not args.gpu:
                reset_prefixes = tuple(
                    f"gpushare|machine|{name}|"
                    for name in region_names
                )
            else:
                reset_prefixes = tuple(
                    f"gpushare|machine|{region}|{model}|"
                    for region in region_names
                    for model in model_names
                )

            kinds = ("machine",)
            fetch_offers = lambda kind: active.list_machines(
                gpu_model=args.gpu[0] if args.gpu else None,
                region=args.region[0] if args.region else None,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
                min_cuda=args.min_cuda,
            )
        elif args.platform == "gongji":
            if args.scope is not None or args.kind is not None:
                print(
                    "错误: 共绩不支持 --scope/--kind",
                    file=sys.stderr,
                )
                return 2
            if len(args.region) > 1 or len(args.gpu) > 1:
                print(
                    "错误: 共绩单平台 watch 最多一个 --region 和 --gpu",
                    file=sys.stderr,
                )
                return 2
            token_file = (
                Path(args.token_file).expanduser()
                if args.token_file
                else None
            )
            credential_hint = _credential_hint(
                "gongji", token_file=token_file
            )
            active = adapter or GongjiAdapter(
                token_file=token_file, env=resolved_env
            )
            if hasattr(active, "require_token"):
                active.require_token()
            gpu = tuple(args.gpu)
            region = args.region[0] if args.region else None
            reset_prefixes = _gongji_prefixes(
                active, gpu, region
            )
            kinds = ("region",)
            fetch_offers = lambda kind: active.list_resources(
                gpu_model=gpu[0] if gpu else None,
                region=region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
        elif args.platform == "matpool":
            if args.scope is not None or args.kind is not None:
                print(
                    "错误: 矩池云不支持 --scope/--kind",
                    file=sys.stderr,
                )
                return 2
            if len(args.region) > 1 or len(args.gpu) > 1:
                print(
                    "错误: 矩池云单平台 watch 最多一个 --region 和 --gpu",
                    file=sys.stderr,
                )
                return 2
            active = adapter or MatpoolAdapter()
            gpu = tuple(args.gpu)
            region = args.region[0] if args.region else None
            reset_prefixes = _matpool_prefixes(
                active, gpu, region
            )
            kinds = ("machine",)
            fetch_offers = lambda kind: active.list_machines(
                gpu_model=gpu[0] if gpu else None,
                region=region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
        elif args.platform == "gpugeek":
            if args.scope is not None:
                print(
                    "错误: GPUGeek 不支持 --scope",
                    file=sys.stderr,
                )
                return 2
            if len(args.region) > 1 or len(args.gpu) > 1:
                print(
                    "错误: GPUGeek 单平台 watch 最多一个 --region 和 --gpu",
                    file=sys.stderr,
                )
                return 2
            kind = args.kind or "cloud"
            if kind == "container":
                print(
                    "错误: GPUGeek 不支持 container",
                    file=sys.stderr,
                )
                return 2
            kinds = ("cloud", "bms") if kind == "both" else (kind,)
            active = adapter or GPUGeekAdapter()
            gpu = tuple(args.gpu)
            region = args.region[0] if args.region else None
            reset_prefixes = _gpugeek_prefixes(
                active, gpu, region, kinds
            )
            fetch_offers = lambda offer_kind: _single_gpugeek_fetch(
                active,
                offer_kind,
                gpu,
                region,
                args,
            )
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            "提醒: "
            + (
                credential_hint
                or _credential_hint(
                    args.platform, token_file=args.token_file
                )
            ),
            file=sys.stderr,
        )
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            "提醒: "
            + (
                credential_hint
                or _credential_hint(
                    args.platform, token_file=args.token_file
                )
            ),
            file=sys.stderr,
        )
        return 3
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    options = WatchOptions(
        platform=args.platform,
        kinds=kinds,
        gpu_patterns=tuple(args.gpu),
        min_free=args.min_free,
        interval=args.interval,
        jitter=args.jitter,
        once=args.once,
        quiet=args.quiet or args.json,
        state_path=state_path,
        json_output=args.json,
        reset_prefixes=reset_prefixes,
        credential_hint=credential_hint,
    )

    try:
        return run_watch(
            active,
            active_notifier,
            active_state,
            options,
            fetch_offers=fetch_offers,
            sleeper=sleeper,
            clock=clock,
            random_func=random_func,
        )
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


def _single_gpugeek_fetch(active, kind, gpu, region, args):
    if kind == "bms":
        return active.list_bms_offers(
            gpu_model=gpu[0] if gpu else None,
            region=region,
            min_available=args.min_free,
            max_price=args.max_price,
            min_vram_gb=args.min_vram,
            min_ram_gb=args.min_ram,
        )
    return active.list_offers(
        gpu_model=gpu[0] if gpu else None,
        region=region,
        min_free=args.min_free,
        max_price=args.max_price,
        min_vram_gb=args.min_vram,
        min_ram_gb=args.min_ram,
    )


def _run_autodl(args, *, adapter=None, env=None) -> int:
    resolved_env = os.environ if env is None else env
    token_file = (
        Path(args.token_file).expanduser()
        if getattr(args, "token_file", None)
        else None
    )
    active = adapter or AutoDLAdapter(
        token_file=token_file,
        env=resolved_env,
    )
    command = args.autodl_command

    if command in ("images", "buy", "instances", "orders"):
        return _run_autodl_order(
            args, active=active, env=resolved_env
        )
    if command in ("stop", "start", "balance"):
        return _run_autodl_lifecycle(args, active=active)

    try:
        if command == "models":
            models = active.list_models()
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "models": [asdict(item) for item in models],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_models(models)
        elif command == "regions":
            regions = active.list_regions()
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "regions": [
                                asdict(item) for item in regions
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_regions(regions)
        elif command == "offers":
            if args.min_free < 0:
                print(
                    "错误: --min-free 不能为负数",
                    file=sys.stderr,
                )
                return 2
            min_free = 0 if args.all else args.min_free
            offers = active.list_offers(
                kind="region",
                regions=args.region,
                models=args.gpu,
            )
            offers = filter_offers(offers, args.gpu, min_free)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "kind": "region",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_offers(offers)
        elif command == "machines":
            if args.min_idle < 1:
                print(
                    "错误: --min-idle 不能小于 1",
                    file=sys.stderr,
                )
                return 2
            offers = active.list_machines(
                region=args.region,
                gpu_model=args.gpu,
                min_idle=args.min_idle,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "kind": "machine",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_machines(offers)
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('autodl', token_file=token_file)}",
            file=sys.stderr,
        )
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('autodl', token_file=token_file)}",
            file=sys.stderr,
        )
        return 3
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_matpool(args, *, adapter=None) -> int:
    active = adapter or MatpoolAdapter()
    command = args.matpool_command

    try:
        if command == "machines":
            if args.min_free < 0:
                print(
                    "错误: --min-free 不能为负数",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            offers = active.list_machines(
                gpu_model=args.gpu,
                region=args.region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "matpool",
                            "kind": "machine",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_matpool_machines(offers)
        elif command == "models":
            models = active.list_models()
            if args.json:
                print(
                    json.dumps(
                        {"platform": "matpool", "models": models},
                        ensure_ascii=False,
                    )
                )
            else:
                _print_matpool_models(models)
        elif command == "regions":
            regions = active.list_regions()
            if args.json:
                print(
                    json.dumps(
                        {"platform": "matpool", "regions": regions},
                        ensure_ascii=False,
                    )
                )
            else:
                _print_matpool_regions(regions)
        else:
            return 2
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


def _print_matpool_machines(offers) -> None:
    print(
        f"{'MACHINE':<10} {'GPU':<20} {'REGION':<10} "
        f"{'FREE/TOTAL':>10} {'PRICE':>8} {'VRAM':>6} "
        f"{'RAM/GPU':>8} {'CPU':>4}"
    )
    print(
        f"{'-' * 10} {'-' * 20} {'-' * 10} {'-' * 10} "
        f"{'-' * 8} {'-' * 6} {'-' * 8} {'-' * 4}"
    )
    for offer in offers:
        extra = offer.extra or {}
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        total = offer.total if offer.total is not None else "?"
        vram = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        ram = extra.get("ram_per_gpu_gb")
        ram_text = f"{ram}G" if ram is not None else "-"
        print(
            f"{(offer.machine_id or '-'):<10} {offer.gpu_model:<20} "
            f"{(offer.region or '-'):<10} "
            f"{f'{offer.free}/{total}':>10} {price:>8} "
            f"{vram:>6} {ram_text:>8} "
            f"{str(extra.get('cpu_cores', '-')):>4}"
        )


def _print_matpool_models(models) -> None:
    print(f"{'MODEL':<24} {'COUNT':>6} {'MIN_PRICE':>10}")
    print(f"{'-' * 24} {'-' * 6} {'-' * 10}")
    for item in models:
        price = (
            f"¥{item['min_price']:.2f}"
            if item.get("min_price") is not None
            else "-"
        )
        print(f"{item['name']:<24} {item['count']:>6} {price:>10}")


def _print_matpool_regions(regions) -> None:
    print(f"{'REGION':<16} {'COUNT':>6}")
    print(f"{'-' * 16} {'-' * 6}")
    for item in regions:
        print(f"{item['name']:<16} {item['count']:>6}")


def _run_gpugeek(args, *, adapter=None) -> int:
    active = adapter or GPUGeekAdapter()
    command = args.gpugeek_command

    try:
        if command == "offers":
            if args.min_free < 0:
                print(
                    "错误: --min-free 不能为负数",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            offers = active.list_offers(
                gpu_model=args.gpu,
                region=args.region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpugeek",
                            "kind": "cloud",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpugeek_offers(offers)
        elif command == "bms":
            if args.min_available < 0:
                print(
                    "错误: --min-available 不能为负数",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            rows = active.list_bms(
                gpu_model=args.gpu,
                region=args.region,
                min_available=args.min_available,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpugeek",
                            "kind": "bms",
                            "machines": rows,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpugeek_bms(rows)
        elif command == "models":
            models = active.list_models(kind=args.kind)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpugeek",
                            "kind": args.kind,
                            "models": models,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpugeek_models(models)
        elif command == "regions":
            regions = active.list_regions(kind=args.kind)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpugeek",
                            "kind": args.kind,
                            "regions": regions,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpugeek_regions(regions)
        else:
            return 2
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


def _print_gpugeek_offers(offers) -> None:
    print(
        f"{'GPU':<24} {'REGION':<12} {'FREE/TOTAL':>10} "
        f"{'PRICE/H':>9} {'VRAM':>6} {'RAM/GPU':>9} {'CPU':>4}"
    )
    print(
        f"{'-' * 24} {'-' * 12} {'-' * 10} {'-' * 9} "
        f"{'-' * 6} {'-' * 9} {'-' * 4}"
    )
    for offer in offers:
        extra = offer.extra or {}
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        total = offer.total if offer.total is not None else "?"
        vram = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        memory_gb = extra.get("memory_gb")
        ram = (
            f"{memory_gb / offer.total:.1f}G"
            if memory_gb is not None
            and offer.total is not None
            and offer.total > 0
            else "-"
        )
        print(
            f"{offer.gpu_model:<24} {(offer.region or '-'):<12} "
            f"{f'{offer.free}/{total}':>10} {price:>9} "
            f"{vram:>6} {ram:>9} "
            f"{str(extra.get('cpu_core_num', '-')):>4}"
        )


def _print_gpugeek_bms(rows) -> None:
    print(
        f"{'GPU':<24} {'REGION':<12} {'AVAILABLE':>9} "
        f"{'PRICE/MONTH':>12} {'VRAM':>6} {'RAM':>7} {'CPU':>4}"
    )
    print(
        f"{'-' * 24} {'-' * 12} {'-' * 9} {'-' * 12} "
        f"{'-' * 6} {'-' * 7} {'-' * 4}"
    )
    for row in rows:
        price = (
            f"¥{row['price_per_month']:.0f}"
            if row["price_per_month"] is not None
            else "-"
        )
        vram = (
            f"{row['vram_gb']:.0f}G"
            if row["vram_gb"] is not None
            else "-"
        )
        ram = (
            f"{row['memory_gb']:.0f}G"
            if row["memory_gb"] is not None
            else "-"
        )
        cpu = row["cpu_cores"] if row["cpu_cores"] is not None else "-"
        print(
            f"{row['gpu_name'] + ' x' + str(row['gpu_num']):<24} "
            f"{row['region']:<12} {row['available']:>9} "
            f"{price:>12} {vram:>6} {ram:>7} {str(cpu):>4}"
        )


def _print_gpugeek_models(models) -> None:
    print(f"{'MODEL':<24} {'COUNT':>6} {'MIN_PRICE':>10}")
    print(f"{'-' * 24} {'-' * 6} {'-' * 10}")
    for item in models:
        price = (
            f"¥{item['min_price']:.2f}"
            if item.get("min_price") is not None
            else "-"
        )
        print(f"{item['name']:<24} {item['count']:>6} {price:>10}")


def _print_gpugeek_regions(regions) -> None:
    print(f"{'REGION':<16} {'COUNT':>6}")
    print(f"{'-' * 16} {'-' * 6}")
    for item in regions:
        print(f"{item['name']:<16} {item['count']:>6}")


def _run_tui(args, *, adapters=None, env=None) -> int:
    path = _display_config_path(args.config)
    try:
        config = load_config(path)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    from cloudgpu.tui import TuiView, run_tui

    if args.min_free < 0:
        print(
            "错误: --min-free 不能为负数",
            file=sys.stderr,
        )
        return 2
    if args.max_price is not None and args.max_price < 0:
        print(
            "错误: --max-price 不能为负数",
            file=sys.stderr,
        )
        return 2
    view = TuiView(
        platform=args.platform,
        target=args.target,
        search=args.gpu,
        min_free=args.min_free,
        max_price=args.max_price,
        sort=args.sort,
    )
    try:
        return run_tui(
            config,
            config_path=str(path),
            adapters=adapters,
            env=env,
            view=view,
        )
    except KeyboardInterrupt:
        return 0


def _run_web(args, *, adapters=None, env=None) -> int:
    from cloudgpu.web import _is_loopback, run_web

    if not args.allow_lan and not _is_loopback(args.host):
        print(
            "错误: 非 loopback 地址需要 --allow-lan",
            file=sys.stderr,
        )
        return 2
    path = _display_config_path(args.config)
    try:
        config = load_config(path)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    try:
        return run_web(
            config,
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            allow_lan=args.allow_lan,
            adapters=adapters,
            env=env,
        )
    except (OSError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


def _run_doctor(args, *, adapters=None, env=None) -> int:
    from cloudgpu.doctor import checks_payload, run_doctor

    path = _display_config_path(args.config)
    try:
        config = load_config(path)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    checks = run_doctor(
        config,
        env=env,
        check_api=args.check_api,
        adapters=adapters,
    )
    payload = checks_payload(checks)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for check in checks:
            label = {
                "ok": "OK",
                "warn": "WARN",
                "fail": "FAIL",
            }.get(check.status, check.status.upper())
            print(f"[{label}] {check.name}: {check.detail}")
        print(
            f"检查完成: {payload['failures']} 个失败, "
            f"{payload['warnings']} 个警告"
        )
    return 3 if payload["failures"] else 0


def _run_desktop(args) -> int:
    from cloudgpu.desktop import main as desktop_main

    argv = (
        ["--config", args.config]
        if args.config
        else []
    )
    try:
        return desktop_main(argv)
    except KeyboardInterrupt:
        return 0


def _display_config_path(value):
    if value:
        return Path(value).expanduser()
    return Path.home() / ".cloudgpu" / "config.json"


def _run_find(args, *, adapters=None, env=None) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    snapshot = collect_snapshot(
        config,
        adapters=adapters,
        env=env,
        platforms=tuple(args.platform) or None,
    )
    if snapshot.targets_total == 0:
        print("错误: 没有匹配的 target", file=sys.stderr)
        return 2

    patterns = [item.casefold() for item in args.gpu if item]
    if patterns:
        items = [
            item
            for item in snapshot.items
            if any(
                pattern
                in (
                    f"{item.offer.gpu_model} "
                    f"{item.offer.display_name} "
                    f"{item.offer.description}"
                ).casefold()
                for pattern in patterns
            )
        ]
    else:
        items = list(snapshot.items)

    if args.json:
        print(
            json.dumps(
                {
                    "checked_at": snapshot.checked_at,
                    "targets_ok": snapshot.targets_ok,
                    "targets_total": snapshot.targets_total,
                    "offers": [
                        {
                            **item.offer.to_dict(),
                            "target": item.target,
                        }
                        for item in items
                    ],
                    "errors": [
                        {
                            "target": error.target,
                            "platform": error.platform,
                            "error": error.error,
                        }
                        for error in snapshot.errors
                    ],
                },
                ensure_ascii=False,
            )
        )
    else:
        for error in snapshot.errors:
            print(
                f"错误: {error.target} "
                f"({error.platform}): {error.error}",
                file=sys.stderr,
            )
        if items:
            _print_find_table(items)
        else:
            _print_find_table([])
            print("没有符合条件的空闲资源")
        print(
            f"共 {len(items)} 条空闲，"
            f"{snapshot.targets_ok}/{snapshot.targets_total} "
            "个 target 成功",
            file=sys.stderr,
        )

    return 0 if snapshot.targets_ok > 0 else 3


def _run_grab(args, *, adapter=None, env=None) -> int:
    resolved_env = os.environ if env is None else env
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "action", None) == "reset":
        return _run_grab_reset(
            args.target, env=resolved_env
        )

    try:
        options = load_grab_options(
            config,
            args.target,
            image=args.image,
            count=args.count,
            max_hourly=args.max_hourly,
            max_attempts=args.max_attempts,
            deadline=args.deadline,
            interval=args.interval,
        )
    except ConfigError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    active = adapter or AutoDLAdapter(env=resolved_env)
    try:
        store = OrderStore(resolved_env.get("CLOUDGPU_ORDERS_DB"))
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(
            f"错误: 打开订单台账失败: {exc}", file=sys.stderr
        )
        return 2

    if args.shadow:
        try:
            grab_store = GrabStore(
                resolved_env.get("CLOUDGPU_GRAB_DB")
            )
            return run_shadow(
                active,
                store,
                grab_store,
                options,
                lock_path=resolved_env.get(
                    "CLOUDGPU_GRAB_LOCK"
                ),
            )
        except AuthRequiredError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            print(
                f"提醒: {_credential_hint('autodl')}",
                file=sys.stderr,
            )
            return 2
        except AuthFailedError:
            print(
                "错误: 鉴权失败，需要重新获取凭据。"
                f"{_credential_hint('autodl')}",
                file=sys.stderr,
            )
            return 5
        except GrabStoreError as exc:
            print(
                f"错误: 抢卡状态库损坏或不可读: {exc}",
                file=sys.stderr,
            )
            return 2
        except (BuyBlockedError, ValueError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        except AdapterError as exc:
            print(f"错误: {safe_error_text(exc)}", file=sys.stderr)
            return 3

    if args.execute:
        if options.max_hourly is None or (
            options.max_attempts is None
            and options.deadline is None
        ):
            print(
                "错误: --execute 需要 --max-hourly 以及 "
                "--max-attempts 或 --deadline",
                file=sys.stderr,
            )
            return 2
        target_config = next(
            (
                item
                for item in config.targets
                if item.name == args.target
            ),
            None,
        )
        notify_names = (
            target_config.notify
            if target_config is not None
            and target_config.notify is not None
            else config.notify
        )
        try:
            notifier = CompositeNotifier(
                build_notifiers(
                    notify_names,
                    env=resolved_env,
                )
            )
        except NotifierConfigError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        try:
            grab_store = GrabStore(
                resolved_env.get("CLOUDGPU_GRAB_DB")
            )
            return run_execute(
                active,
                store,
                grab_store,
                options,
                notifier=notifier,
                lock_path=resolved_env.get(
                    "CLOUDGPU_GRAB_LOCK"
                ),
            )
        except (GrabStoreError, ValueError) as exc:
            print(
                f"错误: 抢卡状态或订单台账损坏: {exc}",
                file=sys.stderr,
            )
            return 2
        except sqlite3.Error as exc:
            print(
                f"错误: 读取订单台账失败: {exc}",
                file=sys.stderr,
            )
            return 2

    try:
        plan = plan_grab(active, store, options)
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except AuthFailedError:
        print(
            "错误: 鉴权失败，需要重新获取凭据。"
            f"{_credential_hint('autodl')}",
            file=sys.stderr,
        )
        return 5
    except (BuyBlockedError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except NoCandidateError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3

    _print_grab_plan(plan, options)
    return 0


def _run_grab_reset(target, *, env=None) -> int:
    """清理抢卡状态；只要存在关联订单就拒绝，且绝不删除订单记录。"""
    env = os.environ if env is None else env
    lock_path = env.get("CLOUDGPU_GRAB_LOCK")
    if lock_path:
        lock_path = Path(lock_path).expanduser()
    else:
        lock_path = Path("~/.cloudgpu/grab.lock").expanduser()
    lock = FileLock(lock_path)
    try:
        lock.acquire()
    except LockError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 4
    try:
        try:
            grab_store = GrabStore(env.get("CLOUDGPU_GRAB_DB"))
            order_store = OrderStore(
                env.get("CLOUDGPU_ORDERS_DB")
            )
            run = grab_store.load(target)
        except (GrabStoreError, ValueError, OSError, sqlite3.Error) as exc:
            print(
                f"错误: 抢卡状态或订单台账损坏: {exc}",
                file=sys.stderr,
            )
            return 2
        if run is None:
            print(f"target {target} 没有抢卡状态")
            return 0

        matches = [
            row
            for row in order_store.all()
            if (
                run.order_id is not None
                and row["id"] == run.order_id
            )
            or (
                run.instance_name is not None
                and row["instance_name"] == run.instance_name
            )
        ]
        # 只有能确定“平台没有创建实例”的终态才允许清理；
        # created/unknown/submitting 一律拒绝，避免丢掉待核对线索。
        definitive = {"rejected", "sold_out", "not_created"}
        if matches and not all(
            row["status"] in definitive for row in matches
        ):
            ids = ", ".join(str(row["id"]) for row in matches)
            print(
                f"错误: 存在关联订单 {ids}，不能重置抢卡状态；"
                "订单记录不会被删除",
                file=sys.stderr,
            )
            return 4

        grab_store.delete(target)
        print(f"已清理 target {target} 的抢卡状态")
        return 0
    finally:
        lock.release()


def _print_grab_plan(plan, options) -> None:
    print("plan: 未提交订单，未写入订单或抢卡状态")
    print(f"target  {options.target}")
    print(f"机器    {plan.offer.machine_id}")
    print(f"地区    {plan.offer.region or options.region}")
    print(f"GPU     {plan.gpu_model} × {plan.count}")
    print(f"镜像    {plan.image.id}")
    print(f"小时价  ¥{plan.quote.hourly_total:.2f}")
    if options.max_hourly is not None:
        print(f"上限    ¥{options.max_hourly:.2f}/小时")
    print(f"实例名  {plan.instance_name}")
    print(f"间隔    {options.interval:g}s")
    if options.max_attempts is not None:
        print(f"次数    {options.max_attempts}")
    if options.deadline is not None:
        print(
            "截止    "
            + options.deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
        )
    print("提示: 加 --shadow 演练，加 --execute 真实提交")


def _print_find_table(items) -> None:
    print(
        f"{'TARGET':<16} {'PLATFORM':<10} {'KIND':<10} "
        f"{'GPU':<22} {'REGION':<12} {'FREE/TOTAL':>10} "
        f"{'PRICE/H':>9} {'VRAM':>6}"
    )
    print(
        f"{'-' * 16} {'-' * 10} {'-' * 10} {'-' * 22} "
        f"{'-' * 12} {'-' * 10} {'-' * 9} {'-' * 6}"
    )
    for item in items:
        offer = item.offer
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        total = offer.total if offer.total is not None else "?"
        vram = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        print(
            f"{item.target:<16} {offer.platform:<10} "
            f"{(offer.service_kind or '-'):<10} "
            f"{offer.gpu_model:<22} {(offer.region or '-'):<12} "
            f"{f'{offer.free}/{total}':>10} {price:>9} "
            f"{vram:>6}"
        )


def _run_gongji(args, *, adapter=None, env=None) -> int:
    resolved_env = os.environ if env is None else env
    token_file = (
        Path(args.token_file).expanduser()
        if getattr(args, "token_file", None)
        else None
    )
    active = adapter or GongjiAdapter(
        token_file=token_file,
        env=resolved_env,
    )
    command = args.gongji_command

    if command in (
        "tasks", "task", "deploy", "pause", "resume",
        "stop", "ttl",
    ):
        return _run_gongji_instance(
            args, active=active, env=resolved_env
        )

    try:
        if hasattr(active, "require_token"):
            active.require_token()

        if command == "resources":
            if args.min_free < 0:
                print(
                    "错误: --min-free 不能为负数",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            offers = active.list_resources(
                gpu_model=args.gpu,
                region=args.region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gongji",
                            "kind": "region",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gongji_resources(offers)
        elif command == "models":
            models = active.list_models()
            if args.json:
                print(
                    json.dumps(
                        {"platform": "gongji", "models": models},
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gongji_models(models)
        elif command == "regions":
            regions = active.list_regions()
            if args.json:
                print(
                    json.dumps(
                        {"platform": "gongji", "regions": regions},
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gongji_regions(regions)
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('gongji', token_file=token_file)}",
            file=sys.stderr,
        )
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('gongji', token_file=token_file)}",
            file=sys.stderr,
        )
        return 3
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_gongji_instance(args, *, active, env) -> int:
    pending = GongjiPendingStore(
        env.get("CLOUDGPU_GONGJI_PENDING_DB")
    )
    ttl = GongjiTtlStore(
        env.get("CLOUDGPU_GONGJI_TTL_DB")
    )
    command = args.gongji_command

    try:
        if command != "ttl":
            lazy_sweep(active, ttl)

        if command == "tasks":
            if args.resolve is not None:
                if not args.not_created:
                    print(
                        "错误: --resolve 需要 --not-created",
                        file=sys.stderr,
                    )
                    return 2
                pending.resolve_not_created(args.resolve)
            pending_rows = (
                reconcile_pending(active, pending, ttl)
                if args.reconcile
                else (pending.all() if args.resolve else None)
            )
            tasks = active.list_tasks(status=args.status)
            if args.json:
                payload = {
                    "platform": "gongji",
                    "tasks": tasks,
                }
                if pending_rows is not None:
                    payload["pending"] = pending_rows
                print(
                    json.dumps(
                        payload, ensure_ascii=False
                    )
                )
            else:
                _print_gongji_tasks(tasks)
                if pending_rows is not None:
                    _print_gongji_pending(pending_rows)
        elif command == "task":
            data = active.task_detail(args.task_id)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gongji",
                            "task": data,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gongji_task(data)
        elif command == "deploy":
            ports = tuple(args.port or [8080])
            if args.execute and args.max_hourly is None:
                print(
                    "错误: --execute 必须提供 --max-hourly",
                    file=sys.stderr,
                )
                return 2
            plan = prepare_deploy(
                active,
                pending,
                gpu_model=args.gpu,
                count=args.count,
                image=args.image,
                ports=ports,
                region=args.region,
                max_hourly=args.max_hourly,
                ttl_seconds=args.ttl,
                name_prefix=args.name_prefix,
            )
            if not args.execute:
                if args.json:
                    print(
                        json.dumps(
                            {
                                "platform": "gongji",
                                "mode": "dry-run",
                                "plan": _gongji_plan_dict(plan),
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    _print_gongji_plan(plan)
                return 0
            result = execute_deploy(
                active,
                pending,
                ttl,
                plan,
                max_hourly=args.max_hourly,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gongji",
                            "mode": "execute",
                            **result,
                            "plan": _gongji_plan_dict(plan),
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print(
                    f"任务 {result['task_id']} 已创建 "
                    f"({result['task_name']})"
                )
                print(
                    f"小时价 ¥{result['hourly_total']:.2f}"
                )
        elif command in ("pause", "resume", "stop"):
            if command == "stop" and not args.force:
                if args.json or not sys.stdin.isatty():
                    print(
                        "错误: 非交互环境 stop 必须 --force",
                        file=sys.stderr,
                    )
                    return 2
                answer = input(
                    f"确认停止任务 {args.task_id}？"
                    "此操作不可恢复 (y/N): "
                )
                if answer.strip().lower() != "y":
                    print("已取消")
                    return 0
            getattr(
                active,
                {
                    "pause": "pause_task",
                    "resume": "recover_task",
                    "stop": "stop_task",
                }[command],
            )(args.task_id)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gongji",
                            "task_id": args.task_id,
                            "action": command,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print(f"{command} 任务 {args.task_id} 成功")
        elif command == "ttl":
            sub = args.gongji_ttl_command
            if sub == "list":
                rows = ttl.list_expiring()
                if args.json:
                    print(
                        json.dumps(
                            {
                                "platform": "gongji",
                                "items": rows,
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    _print_gongji_ttl(rows)
            elif sub == "sweep":
                result = sweep_ttl(
                    active, ttl, execute=args.execute
                )
                if args.json:
                    print(
                        json.dumps(
                            {
                                "platform": "gongji",
                                "mode": (
                                    "execute"
                                    if args.execute
                                    else "dry-run"
                                ),
                                **result,
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    _print_gongji_ttl(result["items"])
                    print(
                        f"过期 {result['expired']}，停止 "
                        f"{result['stopped']}，已结束 "
                        f"{result['ended']}，失败 "
                        f"{result['failed']}"
                    )
            elif sub == "rm":
                ttl.unregister(args.task_id)
                if args.json:
                    print(
                        json.dumps(
                            {
                                "platform": "gongji",
                                "removed": args.task_id,
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    print(f"已移除 TTL {args.task_id}")
            else:
                return 2
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except (GongjiStateError, LockError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except (DeployBlockedError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except NoResourceError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except TaskRejectedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except TaskUncertainError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            "提醒: 任务结果未知，已写入 pending；请运行 "
            "gongji tasks --reconcile",
            file=sys.stderr,
        )
        return 4
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    return 0


def _gongji_plan_dict(plan) -> dict:
    return {
        "task_name": plan.task_name,
        "gpu_model": plan.gpu_model,
        "count": plan.count,
        "image": plan.image,
        "ports": list(plan.ports),
        "region": plan.offer.region,
        "mark": plan.mark,
        "hourly_total": plan.hourly_total,
        "ttl_seconds": plan.ttl_seconds,
    }


def _print_gongji_plan(plan) -> None:
    print("dry-run: 未提交任务")
    print(f"任务名  {plan.task_name}")
    print(f"GPU     {plan.gpu_model} × {plan.count}")
    print(f"地区    {plan.offer.region or '-'}")
    print(f"镜像    {plan.image}")
    print(f"端口    {', '.join(str(p) for p in plan.ports)}")
    print(f"小时价  ¥{plan.hourly_total:.2f}")
    if plan.ttl_seconds:
        print(f"TTL     {plan.ttl_seconds}s")
    print("增加 --execute --max-hourly N 才会真实创建")


def _print_gongji_tasks(rows) -> None:
    print(
        f"{'ID':>6} {'NAME':<28} {'STATUS':<10} "
        f"{'GPU':<12} {'POINTS':>6} URL"
    )
    print(
        f"{'-' * 6} {'-' * 28} {'-' * 10} {'-' * 12} "
        f"{'-' * 6} {'-' * 20}"
    )
    for row in rows:
        print(
            f"{(row.get('task_id') or '-'):>6} "
            f"{(row.get('task_name') or ''):<28} "
            f"{(row.get('status') or ''):<10} "
            f"{(row.get('gpu_name') or ''):<12} "
            f"{(row.get('points') or ''):>6} "
            f"{row.get('url') or ''}"
        )


def _print_gongji_task(data) -> None:
    print(f"ID      {data.get('task_id')}")
    print(f"名称    {data.get('task_name')}")
    print(f"状态    {data.get('status')}")
    print(
        f"节点    {data.get('runing_points', 0)} / "
        f"{data.get('points', 0)}"
    )


def _print_gongji_pending(rows) -> None:
    print(
        f"{'NAME':<28} {'STATUS':<12} {'TASK_ID':>8} ERROR"
    )
    for row in rows:
        print(
            f"{row.get('name', ''):<28} "
            f"{row.get('status', ''):<12} "
            f"{row.get('task_id') or '-':>8} "
            f"{row.get('error') or ''}"
        )


def _print_gongji_ttl(rows) -> None:
    print(
        f"{'TASK_ID':>8} {'NAME':<28} "
        f"{'EXPIRES_IN':>12} EXPIRED"
    )
    for row in rows:
        print(
            f"{row['task_id']:>8} "
            f"{row.get('name', ''):<28} "
            f"{row.get('expires_in', 0):>12} "
            f"{row.get('expired', False)}"
        )


def _print_gongji_resources(offers) -> None:
    print(
        f"{'GPU':<20} {'REGION':<10} {'FREE':>5} "
        f"{'PRICE':>8} {'VRAM':>6} {'CPU':>4} {'RAM/GPU':>8}"
    )
    print(
        f"{'-' * 20} {'-' * 10} {'-' * 5} {'-' * 8} "
        f"{'-' * 6} {'-' * 4} {'-' * 8}"
    )
    for offer in offers:
        extra = offer.extra or {}
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        vram = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        cpu = extra.get("cpu_cores", "-")
        ram = extra.get("ram_per_gpu_gb", "-")
        ram_text = f"{ram}G" if ram != "-" else "-"
        print(
            f"{offer.gpu_model:<20} {(offer.region or '-'):<10} "
            f"{offer.free:>5} {price:>8} {vram:>6} "
            f"{str(cpu):>4} {ram_text:>8}"
        )


def _print_gongji_models(models) -> None:
    print(f"{'MODEL':<24} {'COUNT':>6} {'MIN_PRICE':>10}")
    print(f"{'-' * 24} {'-' * 6} {'-' * 10}")
    for item in models:
        price = (
            f"¥{item['min_price']:.2f}"
            if item.get("min_price") is not None
            else "-"
        )
        print(f"{item['name']:<24} {item['count']:>6} {price:>10}")


def _print_gongji_regions(regions) -> None:
    print(f"{'REGION':<16} {'COUNT':>6}")
    print(f"{'-' * 16} {'-' * 6}")
    for item in regions:
        print(f"{item['name']:<16} {item['count']:>6}")


def _run_gpushare(args, *, adapter=None, env=None) -> int:
    resolved_env = os.environ if env is None else env
    token_file = (
        Path(args.token_file).expanduser()
        if getattr(args, "token_file", None)
        else None
    )
    active = adapter or GpuShareAdapter(
        token_file=token_file,
        env=resolved_env,
    )
    command = args.gpushare_command

    try:
        if hasattr(active, "require_token"):
            active.require_token()

        if command == "machines":
            if args.min_free < 0:
                print(
                    "错误: --min-free 不能为负数",
                    file=sys.stderr,
                )
                return 2
            for name, value in (
                ("max-price", args.max_price),
                ("min-vram", args.min_vram),
                ("min-ram", args.min_ram),
            ):
                if value is not None and value < 0:
                    print(
                        f"错误: --{name} 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
            offers = active.list_machines(
                gpu_model=args.gpu,
                region=args.region,
                min_free=args.min_free,
                max_price=args.max_price,
                min_vram_gb=args.min_vram,
                min_ram_gb=args.min_ram,
                min_cuda=args.min_cuda,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpushare",
                            "kind": "machine",
                            "offers": [
                                offer.to_dict() for offer in offers
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpushare_machines(offers)
        elif command == "models":
            models = active.list_models()
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpushare",
                            "models": models,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpushare_models(models)
        elif command == "regions":
            regions = active.list_regions()
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "gpushare",
                            "regions": regions,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_gpushare_regions(regions)
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('gpushare', token_file=token_file)}",
            file=sys.stderr,
        )
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('gpushare', token_file=token_file)}",
            file=sys.stderr,
        )
        return 3
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


def _print_gpushare_machines(offers) -> None:
    print(
        f"{'MACHINE':<14} {'GPU':<14} {'REGION':<10} "
        f"{'FREE/TOTAL':>10} {'PRICE':>8} {'VRAM':>6} "
        f"{'RAM/GPU':>8} {'CUDA':<8}"
    )
    print(
        f"{'-' * 14} {'-' * 14} {'-' * 10} {'-' * 10} "
        f"{'-' * 8} {'-' * 6} {'-' * 8} {'-' * 8}"
    )
    for offer in offers:
        extra = offer.extra or {}
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        total = offer.total if offer.total is not None else "?"
        vram = (
            f"{offer.gpu_memory_gb}G"
            if offer.gpu_memory_gb is not None
            else "-"
        )
        ram = extra.get("ram_per_gpu_gb")
        ram_text = f"{ram}G" if ram is not None else "-"
        cuda = extra.get("gpu_toolkit_version") or "-"
        print(
            f"{(offer.machine_id or '-'):<14} {offer.gpu_model:<14} "
            f"{(offer.region or '-'):<10} "
            f"{f'{offer.free}/{total}':>10} {price:>8} "
            f"{vram:>6} {ram_text:>8} {cuda:<8}"
        )


def _print_gpushare_models(models) -> None:
    print(f"{'MODEL':<20} {'COUNT':>6} {'MIN_PRICE':>10}")
    print(f"{'-' * 20} {'-' * 6} {'-' * 10}")
    for item in models:
        price = (
            f"¥{item['min_price']:.2f}"
            if item.get("min_price") is not None
            else "-"
        )
        print(f"{item['name']:<20} {item['count']:>6} {price:>10}")


def _print_gpushare_regions(regions) -> None:
    print(f"{'REGION':<16} {'COUNT':>6}")
    print(f"{'-' * 16} {'-' * 6}")
    for item in regions:
        print(f"{item['name']:<16} {item['count']:>6}")


def _run_autodl_lifecycle(args, *, active) -> int:
    command = args.autodl_command
    try:
        if command == "balance":
            data = active.wallet_balance()
            assets = _milli_yuan(data.get("assets"))
            voucher = _milli_yuan(data.get("voucher_balance"))
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "assets": assets,
                            "voucher_balance": voucher,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print(f"余额 ¥{assets:.2f}")
                print(f"代金券 ¥{voucher:.2f}")
            if args.min is not None and assets < args.min:
                print(
                    f"提醒: 余额 ¥{assets:.2f} 低于阈值 "
                    f"¥{args.min:.2f}",
                    file=sys.stderr,
                )
                return 3
            return 0

        uuid = args.uuid
        rows = active.list_instances()
        match = next(
            (row for row in rows if row.uuid == uuid),
            None,
        )
        if match is None:
            print(
                f"错误: 实例不存在: {uuid}",
                file=sys.stderr,
            )
            return 2
        action = "关机" if command == "stop" else "开机"
        if not args.execute:
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "action": command,
                            "instance_uuid": uuid,
                            "name": match.name,
                            "status": "dry-run",
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                print(
                    f"dry-run: 将{action}实例 {uuid} "
                    f"({match.name}, {match.status})"
                )
                print("确认后加 --execute")
            return 0
        if command == "stop":
            active.power_off(uuid)
        else:
            active.power_on(uuid)
        if args.json:
            print(
                json.dumps(
                    {
                        "platform": "autodl",
                        "action": command,
                        "instance_uuid": uuid,
                        "status": "submitted",
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(f"已提交{action}: {uuid}")
        return 0
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            f"提醒: {_credential_hint('autodl')}",
            file=sys.stderr,
        )
        return 2
    except AuthFailedError:
        print(
            "错误: 鉴权失败，需要重新获取凭据。"
            f"{_credential_hint('autodl')}",
            file=sys.stderr,
        )
        return 3
    except AdapterError as exc:
        detail = safe_error_text(exc)
        if command == "balance":
            print(f"错误: {detail}", file=sys.stderr)
        else:
            print(
                f"错误: {detail}；"
                "结果可能未知，请到控制台核对",
                file=sys.stderr,
            )
        return 3


def _milli_yuan(value) -> float:
    try:
        return float(value) / 1000
    except (TypeError, ValueError):
        return 0.0


def _run_autodl_order(args, *, active, env) -> int:
    command = args.autodl_command
    store = OrderStore(env.get("CLOUDGPU_ORDERS_DB"))

    try:
        if command == "images":
            images = active.list_images(gpu_model=args.gpu)
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "images": [
                                asdict(image) for image in images
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_images(images)
        elif command == "buy":
            if args.execute and args.max_hourly is None:
                print(
                    "错误: --execute 必须提供 --max-hourly",
                    file=sys.stderr,
                )
                return 2
            plan = prepare_buy(
                active,
                store,
                gpu_model=args.gpu,
                count=args.count,
                image_id=args.image,
                region=args.region,
                max_hourly=args.max_hourly,
                name_prefix=args.name_prefix,
            )
            if not args.execute:
                if args.json:
                    print(
                        json.dumps(
                            {
                                "platform": "autodl",
                                "mode": "dry-run",
                                "plan": _plan_dict(plan),
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    _print_autodl_plan(plan)
                return 0

            result = execute_buy(
                active,
                store,
                plan,
                max_hourly=args.max_hourly,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "mode": "execute",
                            "status": result.status,
                            "order_id": result.order_id,
                            "instance_uuid": result.instance_uuid,
                            "plan": _plan_dict(plan),
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_result(result)
        elif command == "instances":
            rows = active.list_instances()
            if args.expiring is not None:
                if args.expiring < 0:
                    print(
                        "错误: --expiring 不能为负数",
                        file=sys.stderr,
                    )
                    return 2
                rows = [
                    row for row in rows
                    if _expires_within(
                        row.deadline, args.expiring
                    )
                ]
                rows.sort(
                    key=lambda row: row.deadline or ""
                )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "instances": [
                                asdict(row) for row in rows
                            ],
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_instances(rows)
        elif command == "orders":
            if args.resolve is not None:
                if not args.not_created:
                    print(
                        "错误: --resolve 需要 --not-created",
                        file=sys.stderr,
                    )
                    return 2
                store.resolve_not_created(args.resolve)
            rows = (
                reconcile_orders(active, store)
                if args.reconcile
                else store.all()
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "platform": "autodl",
                            "orders": rows,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                _print_autodl_orders(rows)
        else:
            return 2
    except AuthRequiredError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except AuthFailedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except (BuyBlockedError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except NoCandidateError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except OrderRejectedError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    except OrderUncertainError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        print(
            "提醒: 订单结果未知，已写入台账；请运行 "
            "autodl orders --reconcile",
            file=sys.stderr,
        )
        return 4
    except AdapterError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 3
    return 0


def _plan_dict(plan) -> dict:
    return {
        "gpu_model": plan.gpu_model,
        "count": plan.count,
        "machine_id": plan.offer.machine_id,
        "region": plan.offer.region,
        "image": plan.image.id,
        "hourly_total": plan.quote.hourly_total,
        "instance_name": plan.instance_name,
    }


def _print_autodl_images(images) -> None:
    print(f"{'ID':<28} {'KIND':<8} {'CUDA':<8} LABEL")
    print(f"{'-' * 28} {'-' * 8} {'-' * 8} {'-' * 30}")
    for image in images:
        print(
            f"{image.id:<28} {image.kind:<8} "
            f"{(image.cuda or '-'):<8} {image.label}"
        )


def _print_autodl_plan(plan) -> None:
    print("dry-run: 未提交订单")
    print(f"机器    {plan.offer.machine_id}")
    print(f"地区    {plan.offer.region or '-'}")
    print(f"GPU     {plan.gpu_model} × {plan.count}")
    print(f"镜像    {plan.image.id}")
    print(f"小时价  ¥{plan.quote.hourly_total:.2f}")
    print(f"实例名  {plan.instance_name}")
    print("增加 --execute --max-hourly N 才会真实下单")


def _print_autodl_result(result) -> None:
    print(f"订单 {result.order_id} 已创建")
    print(f"状态    {result.status}")
    print(f"实例 ID {result.instance_uuid}")
    print(f"实例名  {result.plan.instance_name}")
    print(f"小时价  ¥{result.quote.hourly_total:.2f}")


def _expires_within(value, days: float, now=None) -> bool:
    if not value:
        return False
    if now is None:
        now = datetime.now(timezone.utc)
    try:
        deadline = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    remaining = (deadline - now).total_seconds()
    return 0 <= remaining <= days * 86400


def _print_autodl_instances(rows) -> None:
    print(
        f"{'UUID':<24} {'NAME':<20} {'STATUS':<12} "
        f"{'GPU':<16} {'COUNT':>5} {'REGION':<12} "
        f"{'DEADLINE':<22} MACHINE"
    )
    print(
        f"{'-' * 24} {'-' * 20} {'-' * 12} {'-' * 16} "
        f"{'-' * 5} {'-' * 12} {'-' * 22} {'-' * 12}"
    )
    for row in rows:
        print(
            f"{row.uuid:<24} {row.name:<20} {row.status:<12} "
            f"{(row.gpu_name or '-'):<16} "
            f"{(row.gpu_count if row.gpu_count is not None else '-'):>5} "
            f"{(row.region or '-'):<12} "
            f"{(row.deadline or '-'):<22} "
            f"{row.machine_id or '-'}"
        )


def _print_autodl_orders(rows) -> None:
    print(
        f"{'ID':>4} {'STATUS':<12} {'INSTANCE_NAME':<28} "
        f"{'GPU':<12} {'COUNT':>5} {'PRICE':>8} "
        f"{'UUID':<24} ERROR"
    )
    print(
        f"{'-' * 4} {'-' * 12} {'-' * 28} {'-' * 12} "
        f"{'-' * 5} {'-' * 8} {'-' * 24} {'-' * 20}"
    )
    for row in rows:
        price = (
            f"¥{row['hourly_total']:.2f}"
            if row["hourly_total"] is not None
            else "-"
        )
        print(
            f"{row['id']:>4} {row['status']:<12} "
            f"{row['instance_name']:<28} "
            f"{row['gpu_model']:<12} {row['gpu_count']:>5} "
            f"{price:>8} {(row['instance_uuid'] or '-'):<24} "
            f"{row['error'] or ''}"
        )


def _print_autodl_models(models) -> None:
    print(f"{'GPU':<28} {'MEM':<6} {'SERIES':<18} {'ARCH':<6}")
    print(f"{'-' * 28} {'-' * 6} {'-' * 18} {'-' * 6}")
    for item in models:
        memory = (
            f"{item.memory_gb}G"
            if item.memory_gb is not None
            else "-"
        )
        print(
            f"{item.name:<28} {memory:<6} "
            f"{(item.series or '-'):<18} {(item.cpu_arch or '-'):<6}"
        )


def _print_autodl_regions(regions) -> None:
    print(
        f"{'REGION':<12} {'DATA_CENTER':<14} "
        f"{'SIGN':<12} {'VISIBLE':<10}"
    )
    print(f"{'-' * 12} {'-' * 14} {'-' * 12} {'-' * 10}")
    for item in regions:
        print(
            f"{item.region_name:<12} {item.data_center:<14} "
            f"{item.region_sign:<12} {item.visible:<10}"
        )


def _print_autodl_offers(offers) -> None:
    print(f"{'REGION':<12} {'GPU':<28} {'FREE/TOTAL':>12}")
    print(f"{'-' * 12} {'-' * 28} {'-' * 12}")
    for offer in offers:
        total = offer.total if offer.total is not None else "?"
        print(
            f"{(offer.region or '-'):<12} {offer.display_name:<28} "
            f"{f'{offer.free}/{total}':>12}"
        )


def _print_autodl_machines(offers) -> None:
    print(
        f"{'MACHINE':<16} {'GPU':<28} {'IDLE/TOTAL':>12} "
        f"{'PRICE':>8} {'CUDA':<8} {'CPU':<28}"
    )
    print(
        f"{'-' * 16} {'-' * 28} {'-' * 12} "
        f"{'-' * 8} {'-' * 8} {'-' * 28}"
    )
    for offer in offers:
        extra = offer.extra or {}
        price = (
            f"¥{offer.price_per_hour:.2f}"
            if offer.price_per_hour is not None
            else "-"
        )
        total = offer.total if offer.total is not None else "?"
        cuda = extra.get("highest_cuda_version") or "-"
        cpu = extra.get("cpu_name") or "-"
        print(
            f"{(offer.machine_id or '-'):<16} {offer.display_name:<28} "
            f"{f'{offer.free}/{total}':>12} {price:>8} "
            f"{cuda:<8} {cpu:<28}"
        )


def default_state_path() -> Path:
    override = os.environ.get("CLOUDGPU_STATE_FILE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cloudgpu" / "state.json"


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
