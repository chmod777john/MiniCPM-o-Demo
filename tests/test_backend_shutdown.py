"""CPU gate: backend shutdown detaches acceleration before dropping model refs."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def method(path, cls, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    node = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


events = []
ns = {"torch": SimpleNamespace(cuda=SimpleNamespace(
    is_available=lambda: True, empty_cache=lambda: events.append("empty_cache")))}
release = method("core/processors/unified.py", "UnifiedProcessor", "_release_resources", ns)
shutdown = method("core/processors/pytorch_backend.py", "PyTorchBackend", "shutdown", ns)
model = SimpleNamespace(_minicpm_accel_backend="pro5000-tp")
processor = SimpleNamespace(model=model, _is_initialized=True,
                            _chat_view=model, _half_duplex_view=model,
                            _duplex_view=model, _fc_duplex_view=model, _deploy=model)
processor._release_resources = lambda: release(processor)
backend = SimpleNamespace(processor=processor, status="ready")


def detach(target):
    assert target is model and processor.model is model
    assert processor._deploy is model and backend.processor is processor
    events.append("detach")


module = ModuleType("core.external_o5")
module.acceleration_module = lambda: SimpleNamespace(detach=detach)
with patch.dict(sys.modules, {"core.external_o5": module}):
    shutdown(backend)
    shutdown(backend)
assert events == ["detach", "empty_cache"]
assert processor.model is None and not processor._is_initialized
assert all(getattr(processor, name) is None for name in (
    "_chat_view", "_half_duplex_view", "_duplex_view", "_fc_duplex_view", "_deploy"))
assert backend.processor is None and backend.status == "stopped"

# If draining fails, retain the model and expose the failure for the supervisor.
processor.model, backend.processor = model, processor
module.acceleration_module = lambda: SimpleNamespace(
    detach=lambda target: (_ for _ in ()).throw(RuntimeError("drain failed")))
with patch.dict(sys.modules, {"core.external_o5": module}):
    try:
        shutdown(backend)
    except RuntimeError:
        pass
    else:
        raise AssertionError("acceleration drain failure was hidden")
assert backend.processor is processor and processor.model is model
print("BACKEND_SHUTDOWN_CPU_GATE_PASS: drain order, reference cleanup, idempotence, failure propagation")
