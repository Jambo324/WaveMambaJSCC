"""models/config_utils.py

这个文件专门负责：
1. 解析配置文件里的“结构开关 / 消融开关”；
2. 统一处理每个 stage 的字符串模式；
3. 提供一些训练日志和实验命名会用到的辅助函数。

这样做的好处是：
- 编码器、解码器、总模型不用各自重复写一遍配置解析逻辑；
- 做消融实验时，只改 YAML，不改源码；
- 以后新增开关，也只需要在这里集中维护。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


VALID_BRANCH_MODES = {"local", "global", "hybrid"}


def _to_bool(value: Any, default: bool = False) -> bool:
    """把配置项稳妥地转成布尔值。"""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def expand_per_stage(value: Any, num_stages: int, default: Any = None) -> List[Any]:
    """把单值配置扩展成每个 stage 一份。

    例如：
    - value = "hybrid" -> ["hybrid", "hybrid", "hybrid"]
    - value = ["local", "global", "hybrid"] -> 原样返回
    """
    if value is None:
        value = default
    if isinstance(value, (list, tuple)):
        assert len(value) == num_stages, f"Expected {num_stages} stage values, got {len(value)}"
        return list(value)
    return [value for _ in range(num_stages)]


def normalize_branch_mode(mode: Any, default: str = "hybrid") -> str:
    """把 stage 模式统一为 local / global / hybrid 三种之一。"""
    if mode is None:
        mode = default
    mode = str(mode).strip().lower()

    aliases = {
        "l": "local",
        "g": "global",
        "h": "hybrid",
        "mix": "hybrid",
        "mixed": "hybrid",
        "local_only": "local",
        "global_only": "global",
        "lg": "hybrid",
    }
    mode = aliases.get(mode, mode)
    if mode not in VALID_BRANCH_MODES:
        raise ValueError(
            f"Unsupported stage mode: {mode}. Supported modes are: {sorted(VALID_BRANCH_MODES)}"
        )
    return mode


def resolve_stage_modes(model_cfg: Dict[str, Any], key: str, num_stages: int, default: str = "hybrid") -> List[str]:
    """读取某个 stage 列表配置，并统一规范化字符串。"""
    raw_modes = expand_per_stage(model_cfg.get(key, None), num_stages, default=default)
    return [normalize_branch_mode(mode, default=default) for mode in raw_modes]


def get_feature_snr_adapt(model_cfg: Dict[str, Any]) -> bool:
    """是否在网络特征流中启用 SNR 条件调制。

    为了兼容旧配置：
    - 老字段 use_snr_adapt 仍然可用；
    - 新字段 use_snr_feature_adapt 优先级更高。
    """
    if "use_snr_feature_adapt" in model_cfg:
        return _to_bool(model_cfg.get("use_snr_feature_adapt"), default=False)
    return _to_bool(model_cfg.get("use_snr_adapt"), default=False)


def get_model_switches(model_cfg: Dict[str, Any]) -> Dict[str, bool]:
    """读取和结构消融相关的总开关。"""
    return {
        "enable_cross_stage": _to_bool(model_cfg.get("enable_cross_stage"), default=True),
        "enable_ll_guided_hf": _to_bool(model_cfg.get("enable_ll_guided_hf"), default=True),
        "enable_cross_band_mix": _to_bool(model_cfg.get("enable_cross_band_mix"), default=True),
        "enable_idwt_refine": _to_bool(model_cfg.get("enable_idwt_refine"), default=True),
    }


def get_power_allocator_switches(config: Dict[str, Any]) -> Dict[str, bool]:
    """读取功率分配模块的开关。

    这部分是为了支持：
    - Full（SNR + Content）
    - SNR-only
    - Power-only（这里只表示只看内容 / 或只看某一类信号）
    - No Adaptive（固定功率分配）
    """
    channel_cfg = config.get("channel", {})
    model_cfg = config.get("model", {})

    # 默认策略：
    # 只要你开启了特征级 SNR 自适应，默认就把动态功率分配也开着，保持与旧代码一致。
    use_adaptive_power = _to_bool(
        channel_cfg.get("use_adaptive_power"),
        default=get_feature_snr_adapt(model_cfg),
    )

    return {
        "use_adaptive_power": use_adaptive_power,
        "use_snr_for_power": _to_bool(channel_cfg.get("power_allocator_use_snr"), default=True),
        "use_content_for_power": _to_bool(channel_cfg.get("power_allocator_use_content"), default=True),
    }


def describe_ablation(config: Dict[str, Any]) -> str:
    """生成一段简短的实验结构摘要，方便写日志。"""
    model_cfg = config.get("model", {})
    switches = get_model_switches(model_cfg)
    power = get_power_allocator_switches(config)
    feature_adapt = get_feature_snr_adapt(model_cfg)

    parts = [
        f"feat_snr={'on' if feature_adapt else 'off'}",
        f"cross_stage={'on' if switches['enable_cross_stage'] else 'off'}",
        f"ll_guide={'on' if switches['enable_ll_guided_hf'] else 'off'}",
        f"cross_band={'on' if switches['enable_cross_band_mix'] else 'off'}",
        f"power={'adaptive' if power['use_adaptive_power'] else 'static'}",
    ]
    if power["use_adaptive_power"]:
        parts.append(f"power_snr={'on' if power['use_snr_for_power'] else 'off'}")
        parts.append(f"power_content={'on' if power['use_content_for_power'] else 'off'}")
    return ", ".join(parts)
