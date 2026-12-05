from __future__ import annotations

from dataclasses import dataclass

from cloudgpu.adapters.autodl import AutoDLAdapter
from cloudgpu.adapters.gongji import GongjiAdapter
from cloudgpu.adapters.gpugeek import GPUGeekAdapter
from cloudgpu.adapters.gpushare import GpuShareAdapter
from cloudgpu.adapters.matpool import MatpoolAdapter
from cloudgpu.adapters.mornai import MornAIAdapter
from cloudgpu.errors import AdapterError
from cloudgpu.notify import CompositeNotifier, build_notifiers
from cloudgpu.watch import WatchJob, _credential_hint


@dataclass
class BrokenWatchJob:
    """target 构造失败时保留的占位 job，查询时抛出原错误。"""

    name: str
    platform: str
    kinds: tuple
    gpu_patterns: tuple
    min_free: int
    error: Exception
    machine_ids: tuple = ()
    reset_prefixes: tuple = ()
    credential_hint: str = ""
    notifier: object = None

    def fetch_offers(self, kind):
        raise self.error


def _gpu_tuple(value) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    return tuple(value)


def _fetch_by_models(models, fetch):
    """按型号扇出；没有配置型号时保持一次无型号查询。"""
    if not models:
        return fetch(None)
    rows = []
    for model in models:
        rows.extend(fetch(model))
    return rows


def _matching_model_names(
    adapter, patterns, *, kind=None, label
):
    if not patterns:
        return None
    models = (
        adapter.list_models(kind=kind)
        if kind is not None
        else adapter.list_models()
    )
    names = []
    for item in models:
        name = item["name"]
        if any(
            pattern.casefold() in name.casefold()
            for pattern in patterns
        ) and name not in names:
            names.append(name)
    if not names:
        raise ValueError(
            f"{label}型号不存在: " + ", ".join(patterns)
        )
    return names


def _target_shape(target) -> tuple:
    options = target.options
    platform = target.platform
    machine = tuple(options.get("machine", ()))
    gpu = _gpu_tuple(options.get("gpu"))
    if platform == "mornai":
        kind = options.get("kind", "cloud")
        kinds = (
            ("cloud", "container") if kind == "both" else (kind,)
        )
    elif platform == "autodl":
        scope = options.get("scope", "region")
        kinds = ("machine",) if scope == "machine" else ("region",)
    elif platform == "gongji":
        kinds = ("region",)
    elif platform == "gpugeek":
        kind = options.get("kind", "cloud")
        kinds = (
            ("cloud", "bms") if kind == "both" else (kind,)
        )
    else:
        kinds = ("machine",)
    return kinds, gpu, options.get("min_free", 1), machine


def _adapter_for(platform, config, adapters, env):
    if platform in adapters:
        return adapters[platform]
    token_file = config.platforms.get(platform, {}).get("token_file")
    if platform == "mornai":
        adapters[platform] = MornAIAdapter()
    elif platform == "autodl":
        adapters[platform] = AutoDLAdapter(
            token_file=token_file, env=env
        )
    elif platform == "gpushare":
        adapters[platform] = GpuShareAdapter(
            token_file=token_file, env=env
        )
    elif platform == "matpool":
        adapters[platform] = MatpoolAdapter()
    elif platform == "gpugeek":
        adapters[platform] = GPUGeekAdapter()
    else:
        adapters[platform] = GongjiAdapter(
            token_file=token_file, env=env
        )
    return adapters[platform]


def build_job_for_target(
    target,
    config,
    *,
    adapters=None,
    notifier=None,
    env=None,
):
    """为单个 target 构造 job，构造失败返回 BrokenWatchJob。"""
    adapters = {} if adapters is None else adapters
    platform = target.platform
    token_file = config.platforms.get(platform, {}).get(
        "token_file"
    )
    hint = _credential_hint(platform, token_file=token_file)
    kinds, gpu, min_free, machine = (), (), 1, ()
    try:
        kinds, gpu, min_free, machine = _target_shape(target)
        adapter = _adapter_for(platform, config, adapters, env)
        return _build_job(target, adapter, notifier, token_file)
    except AdapterError as exc:
        error = exc
    except Exception as exc:
        error = AdapterError(f"{target.name} 构造失败: {exc}")
        error.__cause__ = exc
    return BrokenWatchJob(
        name=target.name,
        platform=platform,
        kinds=kinds,
        gpu_patterns=gpu,
        min_free=min_free,
        error=error,
        machine_ids=machine,
        credential_hint=hint,
        notifier=notifier,
    )


def build_jobs(
    config,
    *,
    adapters=None,
    notifier_builder=None,
    env=None,
    notify_override=None,
) -> list:
    adapters = dict(adapters or {})

    if notifier_builder is None:

        def notifier_builder(names):
            return CompositeNotifier(
                build_notifiers(names, env=env)
            )

    notifier_cache = {}

    def notifier_for(names):
        key = tuple(names)
        if key not in notifier_cache:
            notifier_cache[key] = notifier_builder(key)
        return notifier_cache[key]

    jobs = []
    for target in config.targets:
        names = (
            notify_override
            if notify_override is not None
            else (target.notify or config.notify)
        )
        if not target.options.get("alert", True):
            notifier = None
        else:
            try:
                notifier = notifier_for(names)
            except Exception as exc:
                # 单个 target 的通知渠道缺失不能拖垮整个 watch。
                jobs.append(
                    _broken_job_for_target(target, config, exc)
                )
                continue
        jobs.append(
            build_job_for_target(
                target,
                config,
                adapters=adapters,
                notifier=notifier,
                env=env,
            )
        )
    return jobs


def _broken_job_for_target(target, config, exc) -> BrokenWatchJob:
    platform = target.platform
    try:
        kinds, gpu, min_free, machine = _target_shape(target)
    except Exception:
        kinds, gpu, min_free, machine = (), (), 1, ()
    token_file = config.platforms.get(platform, {}).get(
        "token_file"
    )
    error = exc
    if not isinstance(error, AdapterError):
        wrapped = AdapterError(
            f"{target.name} 通知构造失败: {exc}"
        )
        wrapped.__cause__ = exc
        error = wrapped
    return BrokenWatchJob(
        name=target.name,
        platform=platform,
        kinds=kinds,
        gpu_patterns=gpu,
        min_free=min_free,
        error=error,
        machine_ids=machine,
        credential_hint=_credential_hint(
            platform, token_file=token_file
        ),
        notifier=None,
    )


def _build_job(target, adapter, notifier, token_file) -> WatchJob:
    if target.platform == "mornai":
        return _mornai_job(target, adapter, notifier)
    if target.platform == "autodl":
        return _autodl_job(target, adapter, notifier, token_file)
    if target.platform == "gongji":
        return _gongji_job(target, adapter, notifier, token_file)
    if target.platform == "matpool":
        return _matpool_job(target, adapter, notifier)
    if target.platform == "gpugeek":
        return _gpugeek_job(target, adapter, notifier)
    return _gpushare_job(target, adapter, notifier, token_file)


def _mornai_job(target, adapter, notifier) -> WatchJob:
    options = target.options
    kind = options.get("kind", "cloud")
    kinds = (
        ("cloud", "container") if kind == "both" else (kind,)
    )
    gpu = _gpu_tuple(options.get("gpu"))
    return WatchJob(
        name=target.name,
        platform="mornai",
        kinds=kinds,
        gpu_patterns=gpu,
        min_free=options["min_free"],
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda kind: adapter.list_offers(kind=kind),
        notifier=notifier,
    )


def _autodl_job(target, adapter, notifier, token_file) -> WatchJob:
    options = target.options
    scope = options.get("scope", "region")
    min_free = options["min_free"]
    hint = _credential_hint("autodl", token_file=token_file)

    if scope == "region":
        regions = tuple(options.get("regions", ()))
        gpu = _gpu_tuple(options.get("gpu"))
        reset_prefixes = _autodl_region_prefixes(adapter, regions)
        return WatchJob(
            name=target.name,
            platform="autodl",
            kinds=("region",),
            gpu_patterns=gpu,
            min_free=min_free,
            machine_ids=tuple(options.get("machine", ())),
            fetch_offers=lambda kind: adapter.list_offers(
                kind="region",
                regions=regions,
                models=gpu,
            ),
            reset_prefixes=reset_prefixes,
            credential_hint=hint,
            notifier=notifier,
        )

    regions = tuple(options.get("regions", ()))
    gpu = _gpu_tuple(options.get("gpu"))
    if len(regions) != 1 or not gpu:
        raise ValueError(
            f"{target.name} 机器级需要恰好一个地区和至少一个型号"
        )
    region = regions[0]
    model_names = [item.name for item in adapter.list_models()]
    missing = [
        model for model in gpu if model not in model_names
    ]
    if missing:
        raise ValueError(
            "AutoDL 型号不存在: " + ", ".join(missing)
        )

    known_regions = adapter.list_regions()
    matches = [
        item
        for item in known_regions
        if region
        in (item.region_name, item.data_center, item.region_sign)
    ]
    if not matches:
        raise ValueError(f"未找到匹配地区: {region}")

    region_name = matches[0].region_name
    return WatchJob(
        name=target.name,
        platform="autodl",
        kinds=("machine",),
        gpu_patterns=gpu,
        min_free=min_free,
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda kind: _fetch_by_models(
            gpu,
            lambda model: adapter.list_machines(
                region=region,
                gpu_model=model,
                min_idle=min_free,
                **_autodl_machine_filters(options),
            ),
        ),
        reset_prefixes=tuple(
            f"autodl|machine|{region_name}|{model}|"
            for model in gpu
        ),
        credential_hint=hint,
        notifier=notifier,
    )


def _autodl_machine_filters(options) -> dict:
    """只传递已配置的过滤条件，保持旧调用形态兼容。"""
    filters = {
        "max_price": options.get("max_price"),
        "min_vram_gb": options.get("min_vram"),
        "min_ram_gb": options.get("min_ram"),
        "min_cuda": options.get("min_cuda"),
    }
    return {
        name: value
        for name, value in filters.items()
        if value is not None
    }


def _autodl_region_prefixes(adapter, regions) -> tuple:
    if not regions:
        return ("autodl|region|",)
    known = adapter.list_regions()
    names = {
        item.region_name
        for item in known
        if any(
            pattern
            in (
                item.region_name,
                item.data_center,
                item.region_sign,
            )
            for pattern in regions
        )
    }
    if not names:
        raise ValueError(
            "未找到匹配地区: " + ", ".join(regions)
        )
    return tuple(
        f"autodl|region|{name}|" for name in names
    )


def _gongji_job(target, adapter, notifier, token_file) -> WatchJob:
    options = target.options
    gpu = _gpu_tuple(options.get("gpu"))
    region = options.get("region")
    min_free = options["min_free"]
    reset_prefixes = _gongji_prefixes(adapter, gpu, region)

    return WatchJob(
        name=target.name,
        platform="gongji",
        kinds=("region",),
        gpu_patterns=gpu,
        min_free=min_free,
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda kind: _fetch_by_models(
            gpu,
            lambda model: adapter.list_resources(
                gpu_model=model,
                region=region,
                min_free=min_free,
                max_price=options.get("max_price"),
                min_vram_gb=options.get("min_vram"),
                min_ram_gb=options.get("min_ram"),
            ),
        ),
        reset_prefixes=reset_prefixes,
        credential_hint=_credential_hint(
            "gongji", token_file=token_file
        ),
        notifier=notifier,
    )


def _gongji_prefixes(adapter, gpu, region) -> tuple:
    if not gpu and not region:
        return ("gongji|region|",)

    region_names = None
    if region:
        regions = adapter.list_regions()
        region_names = [
            item["name"]
            for item in regions
            if region.casefold() in item["name"].casefold()
        ]
        if not region_names:
            raise ValueError(f"共绩地区不存在: {region}")

    model_names = _matching_model_names(
        adapter, gpu, label="共绩"
    )

    if region_names is not None and model_names is None:
        return tuple(
            f"gongji|region|{name}|"
            for name in region_names
        )

    if region_names is None:
        regions = adapter.list_regions()
        region_names = [item["name"] for item in regions]
        if not region_names:
            raise ValueError("共绩没有可用地区")

    return tuple(
        f"gongji|region|{region_name}|{model}|"
        for region_name in region_names
        for model in model_names
    )


def _matpool_job(target, adapter, notifier) -> WatchJob:
    options = target.options
    gpu = _gpu_tuple(options.get("gpu"))
    region = options.get("region")
    min_free = options["min_free"]
    reset_prefixes = _matpool_prefixes(adapter, gpu, region)

    return WatchJob(
        name=target.name,
        platform="matpool",
        kinds=("machine",),
        gpu_patterns=gpu,
        min_free=min_free,
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda kind: _fetch_by_models(
            gpu,
            lambda model: adapter.list_machines(
                gpu_model=model,
                region=region,
                min_free=min_free,
                max_price=options.get("max_price"),
                min_vram_gb=options.get("min_vram"),
                min_ram_gb=options.get("min_ram"),
            ),
        ),
        reset_prefixes=reset_prefixes,
        notifier=notifier,
    )


def _matpool_prefixes(adapter, gpu, region) -> tuple:
    if not gpu and not region:
        return ("matpool|machine|",)

    region_names = None
    if region:
        regions = adapter.list_regions()
        region_names = [
            item["name"]
            for item in regions
            if region.casefold() in item["name"].casefold()
        ]
        if not region_names:
            raise ValueError(f"矩池云地区不存在: {region}")

    model_names = _matching_model_names(
        adapter, gpu, label="矩池云"
    )

    if region_names is not None and model_names is None:
        return tuple(
            f"matpool|machine|{name}|"
            for name in region_names
        )

    if region_names is None:
        regions = adapter.list_regions()
        region_names = [item["name"] for item in regions]
        if not region_names:
            raise ValueError("矩池云没有可用地区")

    return tuple(
        f"matpool|machine|{region_name}|{model}|"
        for region_name in region_names
        for model in model_names
    )


def _gpugeek_job(target, adapter, notifier) -> WatchJob:
    options = target.options
    gpu = _gpu_tuple(options.get("gpu"))
    region = options.get("region")
    min_free = options["min_free"]
    kind = options.get("kind", "cloud")
    kinds = (
        ("cloud", "bms") if kind == "both" else (kind,)
    )
    reset_prefixes = _gpugeek_prefixes(
        adapter, gpu, region, kinds
    )

    return WatchJob(
        name=target.name,
        platform="gpugeek",
        kinds=kinds,
        gpu_patterns=gpu,
        min_free=min_free,
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda offer_kind: _gpugeek_fetch(
            adapter,
            offer_kind,
            gpu,
            region,
            min_free,
            options,
        ),
        reset_prefixes=reset_prefixes,
        notifier=notifier,
    )


def _gpugeek_fetch(
    adapter, kind, gpu, region, min_free, options
):
    if kind == "bms":
        return _fetch_by_models(
            gpu,
            lambda model: adapter.list_bms_offers(
                gpu_model=model,
                region=region,
                min_available=min_free,
                max_price=options.get("max_price"),
                min_vram_gb=options.get("min_vram"),
                min_ram_gb=options.get("min_ram"),
            ),
        )
    return _fetch_by_models(
        gpu,
        lambda model: adapter.list_offers(
            gpu_model=model,
            region=region,
            min_free=min_free,
            max_price=options.get("max_price"),
            min_vram_gb=options.get("min_vram"),
            min_ram_gb=options.get("min_ram"),
        ),
    )


def _gpugeek_prefixes(adapter, gpu, region, kinds) -> tuple:
    prefixes = []
    for kind in kinds:
        try:
            prefixes.extend(
                _gpugeek_kind_prefixes(
                    adapter, gpu, region, kind
                )
            )
        except ValueError:
            if len(kinds) == 1:
                raise
            # 型号/地区只存在于另一个市场时，不能把整个
            # target 变成坏 job；该市场用宽前缀，告警仍由
            # gpu_patterns/region 过滤。
            prefixes.append(f"gpugeek|{kind}|")
    return tuple(dict.fromkeys(prefixes))


def _gpugeek_kind_prefixes(
    adapter, gpu, region, kind
) -> tuple:
    if not gpu and not region:
        return (f"gpugeek|{kind}|",)

    if kind == "bms":
        offers = adapter.list_bms_offers(min_available=0)
    else:
        offers = adapter.list_offers(min_free=0)
    if not offers:
        if kind == "cloud":
            return _gpugeek_cloud_catalog_prefixes(
                adapter, gpu, region
            )
        return (f"gpugeek|{kind}|",)

    region_names = None
    if region:
        region_names = sorted(
            {
                offer.region
                for offer in offers
                if _gpugeek_region_matches(offer, region)
            }
        )
        if not region_names:
            raise ValueError(f"GPUGeek 地区不存在: {region}")

    model_names = None
    if gpu:
        model_names = sorted(
            {
                offer.gpu_model
                for offer in offers
                if any(
                    pattern.casefold()
                    in offer.gpu_model.casefold()
                    for pattern in gpu
                )
            }
        )
        if not model_names:
            raise ValueError(
                "GPUGeek 型号不存在: " + ", ".join(gpu)
            )

    if region_names is not None and model_names is None:
        return tuple(
            f"gpugeek|{kind}|{name}|"
            for name in region_names
        )

    if region_names is None:
        region_names = sorted(
            {
                offer.region
                for offer in offers
                if offer.region
            }
        )
        if not region_names:
            raise ValueError("GPUGeek 没有可用地区")

    return tuple(
        f"gpugeek|{kind}|{region_name}|{model}|"
        for region_name in region_names
        for model in model_names
    )


def _gpugeek_region_matches(offer, pattern: str) -> bool:
    extra = offer.extra or {}
    haystack = (
        f"{offer.region or ''} "
        f"{extra.get('region_name') or ''} "
        f"{extra.get('dc_id') or ''}"
    ).casefold()
    return pattern.casefold() in haystack


def _gpugeek_cloud_catalog_prefixes(adapter, gpu, region) -> tuple:
    region_names = None
    if region:
        regions = adapter.list_regions()
        region_names = [
            item["name"]
            for item in regions
            if region.casefold() in item["name"].casefold()
        ]
        if not region_names:
            raise ValueError(f"GPUGeek 地区不存在: {region}")

    model_names = _matching_model_names(
        adapter, gpu, kind="cloud", label="GPUGeek"
    )

    if region_names is not None and model_names is None:
        return tuple(
            f"gpugeek|cloud|{name}|"
            for name in region_names
        )

    if region_names is None:
        regions = adapter.list_regions()
        region_names = [item["name"] for item in regions]
        if not region_names:
            raise ValueError("GPUGeek 没有可用地区")

    return tuple(
        f"gpugeek|cloud|{region_name}|{model}|"
        for region_name in region_names
        for model in model_names
    )


def _gpushare_job(target, adapter, notifier, token_file) -> WatchJob:
    options = target.options
    gpu = _gpu_tuple(options.get("gpu"))
    region = options.get("region")
    min_free = options["min_free"]
    reset_prefixes = _gpushare_prefixes(adapter, gpu, region)

    return WatchJob(
        name=target.name,
        platform="gpushare",
        kinds=("machine",),
        gpu_patterns=gpu,
        min_free=min_free,
        machine_ids=tuple(options.get("machine", ())),
        fetch_offers=lambda kind: _fetch_by_models(
            gpu,
            lambda model: adapter.list_machines(
                gpu_model=model,
                region=region,
                min_free=min_free,
                max_price=options.get("max_price"),
                min_vram_gb=options.get("min_vram"),
                min_ram_gb=options.get("min_ram"),
                min_cuda=options.get("min_cuda"),
            ),
        ),
        reset_prefixes=reset_prefixes,
        credential_hint=_credential_hint(
            "gpushare", token_file=token_file
        ),
        notifier=notifier,
    )


def _gpushare_prefixes(adapter, gpu, region) -> tuple:
    if not gpu and not region:
        return ("gpushare|machine|",)

    region_names = None
    if region:
        regions = adapter.list_regions()
        region_names = [
            item["name"]
            for item in regions
            if region.casefold() in item["name"].casefold()
        ]
        if not region_names:
            raise ValueError(f"恒源云地区不存在: {region}")

    model_names = _matching_model_names(
        adapter, gpu, label="恒源云"
    )

    if region_names is not None and model_names is None:
        return tuple(
            f"gpushare|machine|{name}|"
            for name in region_names
        )

    if region_names is None:
        regions = adapter.list_regions()
        region_names = [item["name"] for item in regions]
        if not region_names:
            raise ValueError("恒源云没有可用地区")

    return tuple(
        f"gpushare|machine|{region_name}|{model}|"
        for region_name in region_names
        for model in model_names
    )
