"""Build external HF models and optionally attach the supplied accel package.

All deployment modes run in one Python process. TP/EP implementation and graph
policy belong to accel; this module only loads assets and forwards configuration.
"""
from __future__ import annotations
import os
import json
import logging
from contextlib import nullcontext
from typing import Any, Dict

import torch
from .base import DeploymentMode, BuildResult
from .registry import register_mode
from core.external_o5 import canonical_module, checkpoint_path, checkpoint_state

logger = logging.getLogger("deploy.modes")
_DEFAULT_DUP = {
    "generate_audio": True, "ls_mode": "explicit", "max_new_speak_tokens_per_chunk": 20,
    "temperature": 0.7, "top_k": 20, "top_p": 0.8, "force_listen_count": 3,
}

def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw not in {"0", "false", "False", "no", "NO", "off", "OFF"}


def _mk_config(cfg: Dict[str, Any]):
    MiniCPMOConfig = canonical_module("configuration_minicpmo").MiniCPMOConfig

    c = MiniCPMOConfig.from_pretrained(cfg["model_path"])
    c._attn_implementation = cfg.get("attn_implementation", "sdpa")
    c._name_or_path = cfg["model_path"]; c.name_or_path = cfg["model_path"]
    return c


def _load_o5_processor(model_path: str):
    """Load processor/tokenizer code from the configured external HF checkout."""
    processing = canonical_module("processing_minicpmo")
    tokenizer_class = canonical_module("tokenization_minicpmo_fast").MiniCPMOTokenizerFast
    return processing.MiniCPMOProcessor(
        image_processor=processing.MiniCPMVImageProcessor.from_pretrained(model_path),
        audio_processor=processing.MiniCPMAAudioProcessor.from_pretrained(model_path),
        tokenizer=tokenizer_class.from_pretrained(model_path),
    )


def _load_full(cfg: Dict[str, Any], device: str):
    """Load the full checkpoint on CPU, then place weights before initialization."""
    from accelerate import init_empty_weights
    from modeling.external_o5_facade import MiniCPMO
    config = _mk_config(cfg)
    sd = checkpoint_state(checkpoint_path(cfg))
    checkpoint_vocab_size = _checkpoint_vocab_size(sd)
    configured_vocab_size = int(
        getattr(config, "vocab_size", checkpoint_vocab_size)
    )
    if checkpoint_vocab_size != configured_vocab_size:
        logger.warning(
            "Checkpoint/config vocabulary mismatch: checkpoint=%d, config=%d. "
            "Building the single-card O5 LLM with checkpoint vocabulary size.",
            checkpoint_vocab_size,
            configured_vocab_size,
        )
        config.vocab_size = checkpoint_vocab_size
    with init_empty_weights():
        model = MiniCPMO(config)
    info = model.load_state_dict(sd, strict=False, assign=True)
    unexpected = [key for key in info.unexpected_keys if not key.startswith("llm.mtp.")]
    if info.missing_keys or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={info.missing_keys[:10]}, unexpected={unexpected[:10]}")
    model._checkpoint_load_report = {"missing": [], "unexpected": [],
                                     "excluded_training_keys": info.unexpected_keys}
    for param in model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(torch.bfloat16)
    model.eval().requires_grad_(False)
    _place_loaded_model(model, device, stage_experts=cfg.get("_stage_experts_on_cpu", False))
    model._checkpoint_load_report["expert_staging"] = (
        "cpu_until_accel_attach" if cfg.get("_stage_experts_on_cpu", False) else "disabled"
    )
    del sd
    model.processor = _load_o5_processor(cfg["model_path"])
    return model


def _place_loaded_model(model, device: str, *, stage_experts: bool):
    """Move dense/modal weights while retaining raw experts for accel sharding.

    This changes placement only. No forward runs until initialization and TP
    attachment finish, and every temporarily removed module is restored even if
    placement fails. The accel backend remains responsible for expert sharding.
    """
    if not stage_experts:
        model.to(device)
        return
    parked = []
    try:
        for layer in model.llm.model.layers:
            mlp = layer.mlp
            experts = mlp._modules.get("experts")
            if experts is None:
                raise ValueError("Expert staging requires routed experts in every LLM layer")
            if any(value.device.type != "cpu"
                   for value in (*experts.parameters(), *experts.buffers())):
                raise ValueError("Expert staging requires CPU-loaded expert weights")
            parked.append((mlp, mlp._modules.pop("experts")))
        model.to(device)
    finally:
        for mlp, experts in parked:
            mlp.add_module("experts", experts)
    logger.info("Staged %d expert modules on CPU until accel attachment", len(parked))


def _checkpoint_vocab_size(state_dict: Dict[str, Any]) -> int:
    """读取完整 O5 PT 中 embedding 与 lm_head 的共同词表行数。

    参数:
        state_dict: 完整 O5 checkpoint state_dict。

    返回:
        embedding 与 lm_head 一致的词表行数。
    """

    embedding_key = "llm.model.embed_tokens.weight"
    lm_head_key = "llm.lm_head.weight"
    if embedding_key not in state_dict or lm_head_key not in state_dict:
        raise KeyError(
            "完整 O5 PT 缺少 embedding/lm_head: "
            f"{embedding_key}, {lm_head_key}"
        )
    embedding_rows = int(state_dict[embedding_key].shape[0])
    lm_head_rows = int(state_dict[lm_head_key].shape[0])
    if embedding_rows != lm_head_rows:
        raise ValueError(
            "O5 PT embedding/lm_head 词表行数不一致: "
            f"embedding={embedding_rows}, lm_head={lm_head_rows}"
        )
    return embedding_rows


def _acceleration_config(accel, *, tp: bool, cfg: Dict[str, Any], model):
    """Build one config shared by initialization staging and attachment."""
    # Deployment-wide backend options, with an explicit caller config taking
    # precedence. The public accel factory validates accepted backend fields.
    raw_options = os.environ.get("O5_ACCELERATION_CONFIG_JSON", "")
    env_options = json.loads(raw_options) if raw_options else {}
    if not isinstance(env_options, dict):
        raise ValueError("O5_ACCELERATION_CONFIG_JSON must contain a JSON object")
    options = dict(env_options)
    options.update(cfg.get("acceleration_config", {}))
    options.setdefault("hardware", os.environ.get("O5_ACCELERATION_HARDWARE", "auto"))
    for option, env in (("llm_graph", "O5_LLM_GRAPH"), ("tts_graph", "O5_TTS_GRAPH"),
                        ("t2w_graph", "O5_VOCODER_GRAPH"), ("compact_logits", "O5_COMPACT_LOGITS"),
                        ("merge_unit_feed", "CANONICAL_UNIT_PREFILL_BATCH")):
        options.setdefault(option, _env_flag(env, True))
    for option, env in (("tts_fa2_whole_decode", "O5_TTS_FA2_WHOLE_DECODE"),
                        ("canvas_window_exact_chain", "O5_CANVAS_WINDOW_EXACT_CHAIN")):
        options.setdefault(option, _env_flag(env, False))
    for option, env in (("prefill_graph_max_graphs", "O5_PREFILL_GRAPH_MAX_GRAPHS"),
                        ("t2w_max_graphs", "O5_T2W_MAX_GRAPHS")):
        if os.environ.get(env) and option not in options:
            options[option] = int(os.environ[env])
    options.setdefault("mode", cfg.get("parallel", "tp") if tp else "single")
    if tp:
        owner = int(cfg.get("gpu_id", 0))
        options.setdefault("devices", (f"cuda:{owner}", f"cuda:{owner + 1}"))
    else:
        options.setdefault("devices", (str(next(model.llm.parameters()).device),))
    factory = getattr(accel, "make_config", None)
    return factory(**options) if factory is not None else accel.AccelerationConfig(**options)


def _acceleration_setup(model, *, tp: bool, cfg: Dict[str, Any]):
    """Resolve optional accel once, returning its init context and attach config."""
    if not os.environ.get("O5_ACCELERATION_PATH"):
        return nullcontext(), None, None
    from core.external_o5 import acceleration_module
    accel = acceleration_module()
    config = _acceleration_config(accel, tp=tp, cfg=cfg, model=model)
    context_factory = getattr(accel, "initialization_context", None)
    context = context_factory(model.llm, config) if context_factory is not None else nullcontext()
    return context, accel, config


def _enable_engine(model, *, tp: bool, cfg: Dict[str, Any], prepared=None):
    """Enable the deployed CUDA-graph optimization engine. Returns an engine-info dict.
    TP synchronization is handled by the LLM/graph runner, not by decoder-level
    sampling synchronization or backend method mirroring."""
    if prepared is None:
        _, accel, config = _acceleration_setup(model, tp=tp, cfg=cfg)
    else:
        accel, config = prepared
    if accel is None or config is None:
        return {"acceleration": "disabled", "tp": 2 if tp else 1}
    if getattr(config, "pro5000_persistent_head_split", False):
        # A fresh native FC decoder starts with its window switch enabled even
        # when its configured window mode is off. H1 owns append/reset only, so
        # establish that explicit deployment policy before any graph or hook.
        for name in ("duplex", "fc_duplex"):
            capability = getattr(model, name, None)
            if capability is not None:
                capability.decoder.set_window_enabled(False)
    accel.attach(model, config)
    return {"acceleration": os.environ["O5_ACCELERATION_PATH"], "tp": 2 if tp else 1,
            "acceleration_info": dict(model._acceleration_info)}


def _init_unified(model, cfg: Dict[str, Any]):
    model.init_unified(
        preload_both_tts=cfg.get("preload_both_tts", True),
        duplex_config=cfg.get("duplex_config", _DEFAULT_DUP),
        device=str(next(model.llm.parameters()).device),
        chat_vocoder=cfg.get("chat_vocoder", "token2wav"),
    )


def build_single_eager(cfg, rank=0, world_size=1) -> BuildResult:
    _validate_single_placement(cfg)
    dev = f"cuda:{cfg.get('gpu_id', 0)}"
    model = _load_full(cfg, dev)
    _init_unified(model, cfg)
    return BuildResult(model=model, world_size=1, rank=0, is_driver=True,
                       engine={"mode": "single_eager"})


def build_single_opt(cfg, rank=0, world_size=1) -> BuildResult:
    _validate_single_placement(cfg)
    dev = f"cuda:{cfg.get('gpu_id', 0)}"
    model = _load_full(cfg, dev)
    context, accel, config = _acceleration_setup(model, tp=False, cfg=cfg)
    with context:
        _init_unified(model, cfg)
    eng = _enable_engine(model, tp=False, cfg=cfg, prepared=(accel, config))
    eng["mode"] = "single_opt"
    return BuildResult(model=model, world_size=1, rank=0, is_driver=True, engine=eng)


def build_tp2(cfg, rank=0, world_size=2) -> BuildResult:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("External O5 TP/EP uses one process; launch without torchrun")
    if not os.environ.get("O5_ACCELERATION_PATH"):
        raise RuntimeError("External TP/EP requires O5_ACCELERATION_PATH")
    cfg = dict(cfg)
    staging = cfg.get("stage_experts_on_cpu")
    if staging is None:
        staging = _env_flag("O5_STAGE_EXPERTS_ON_CPU", False)
    cfg["_stage_experts_on_cpu"] = bool(staging)
    cfg.setdefault("parallel", os.environ.get("O5_MOE_PARALLEL", "tp").lower())
    if cfg["parallel"] not in {"tp", "ep"}:
        raise ValueError("O5_MOE_PARALLEL must be tp or ep")
    owner = int(cfg.get("gpu_id", 0))
    torch.cuda.set_device(owner)
    if owner + 1 >= torch.cuda.device_count():
        raise RuntimeError("External TP/EP requires two visible GPUs")
    fraction = os.environ.get("O5_GPU_MEMORY_FRACTION")
    if fraction is not None:
        fraction = float(fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError("O5_GPU_MEMORY_FRACTION must be in (0, 1]")
        for index in (owner, owner + 1):
            torch.cuda.set_per_process_memory_fraction(fraction, index)
    model = _load_full(cfg, f"cuda:{owner}")
    context, accel, config = _acceleration_setup(model, tp=True, cfg=cfg)
    with context:
        _init_unified(model, cfg)
    eng = _enable_engine(model, tp=True, cfg=cfg, prepared=(accel, config))
    eng["mode"] = cfg["parallel"]
    eng["expert_staging"] = "cpu_until_accel_attach" if staging else "disabled"
    if fraction is not None:
        eng["gpu_memory_fraction"] = fraction
    return BuildResult(model=model, world_size=1, rank=0, is_driver=True, engine=eng)


def _validate_single_placement(cfg):
    staging = cfg.get("stage_experts_on_cpu")
    if staging is None:
        staging = _env_flag("O5_STAGE_EXPERTS_ON_CPU", False)
    if staging:
        raise ValueError("stage_experts_on_cpu requires tp2 with external accel")

register_mode(DeploymentMode("single_eager", 1, False, build_single_eager,
                             "External HF on one GPU, without accel."))
register_mode(DeploymentMode("single_opt", 1, False, build_single_opt,
                             "External HF on one GPU with optional external accel."))
register_mode(DeploymentMode("tp2", 1, False, build_tp2,
                             "External HF with two-GPU TP/EP managed by accel in one process."))
register_mode(DeploymentMode("tp2_llm", 1, False, build_tp2, "Alias for tp2."))
