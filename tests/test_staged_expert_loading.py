"""CPU placement/lifecycle gate for native TP expert staging; no HF/GPU load."""
from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


SOURCE = Path(__file__).resolve().parents[1] / "core/deploy/modes.py"
names = {"_env_flag", "_place_loaded_model", "_validate_single_placement", "build_tp2"}
functions = [node for node in ast.parse(SOURCE.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
ns = {"os": os, "logger": logging.getLogger(__name__), "BuildResult": SimpleNamespace}
exec(compile(ast.Module(functions, type_ignores=[]), str(SOURCE), "exec"), ns)


class Model(torch.nn.Module):
    def __init__(self, *, missing_layer=False):
        super().__init__()
        self.llm = torch.nn.Module()
        self.llm.model = torch.nn.Module()
        self.llm.model.layers = torch.nn.ModuleList()
        for index in range(2):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.shared = torch.nn.Linear(2, 2)
            if not (missing_layer and index == 1):
                layer.mlp.experts = torch.nn.Linear(2, 3)
            self.llm.model.layers.append(layer)
        self.experts = [layer.mlp.experts for layer in self.llm.model.layers
                        if hasattr(layer.mlp, "experts")]
        self.visible_during_move = None

    def to(self, device):
        self.visible_during_move = [name for name, _ in self.named_parameters()]
        if device == "simulate-placement-failure":
            raise RuntimeError("simulated placement failure")
        return super().to(device)


place = ns["_place_loaded_model"]
for staged in (False, True):
    model = Model()
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    place(model, "cpu", stage_experts=staged)
    assert any("experts" in name for name in model.visible_during_move) is not staged
    assert all(layer.mlp.experts is expert
               for layer, expert in zip(model.llm.model.layers, model.experts))
    assert all(torch.equal(weights[name], value) for name, value in model.state_dict().items())

model = Model()
try:
    place(model, "simulate-placement-failure", stage_experts=True)
except RuntimeError:
    pass
else:
    raise AssertionError("placement failure was swallowed")
assert all(layer.mlp.experts is expert
           for layer, expert in zip(model.llm.model.layers, model.experts))

model = Model(missing_layer=True)
try:
    place(model, "cpu", stage_experts=True)
except ValueError:
    pass
else:
    raise AssertionError("unsupported layer layout was accepted")
assert model.llm.model.layers[0].mlp.experts is model.experts[0]
assert model.visible_during_move is None

events = []
fractions = []
cuda = SimpleNamespace(set_device=lambda device: None, device_count=lambda: 2,
                       set_per_process_memory_fraction=lambda value, device: fractions.append((value, device)))
ns.update(
    torch=SimpleNamespace(cuda=cuda),
    _load_full=lambda cfg, device: events.append(("load", dict(cfg), device)) or model,
    _acceleration_setup=lambda *args, **kwargs: (patch.dict(os.environ, {}), "accel", "config"),
    _init_unified=lambda *args: events.append(("init",)),
    _enable_engine=lambda *args, **kwargs: events.append(("attach",)) or {},
)
with patch.dict(os.environ, {"O5_ACCELERATION_PATH": "/accel",
                            "O5_STAGE_EXPERTS_ON_CPU": "1"}, clear=True):
    original = {"stage_experts_on_cpu": None}
    result = ns["build_tp2"](original)
    assert original == {"stage_experts_on_cpu": None}
    assert events[0][1]["_stage_experts_on_cpu"] is True
    assert [event[0] for event in events] == ["load", "init", "attach"]
    assert result.engine["expert_staging"] == "cpu_until_accel_attach"
    events.clear()
    ns["build_tp2"]({"stage_experts_on_cpu": False})
    assert events[0][1]["_stage_experts_on_cpu"] is False
    try:
        ns["_validate_single_placement"]({})
    except ValueError:
        pass
    else:
        raise AssertionError("single-card staging must be rejected")
    ns["_validate_single_placement"]({"stage_experts_on_cpu": False})
    os.environ["O5_GPU_MEMORY_FRACTION"] = "0.95"
    result = ns["build_tp2"]({"stage_experts_on_cpu": True})
    assert fractions == [(0.95, 0), (0.95, 1)]
    assert result.engine["gpu_memory_fraction"] == 0.95
    for invalid in ("0", "1.1", "nan"):
        events.clear()
        os.environ["O5_GPU_MEMORY_FRACTION"] = invalid
        try:
            ns["build_tp2"]({})
        except ValueError:
            pass
        else:
            raise AssertionError("invalid memory fraction accepted")
        assert not events, "invalid configuration must fail before checkpoint loading"
print("STAGED_EXPERT_CPU_GATE_PASS: placement, unchanged weights, failure restoration, TP order, config precedence")
