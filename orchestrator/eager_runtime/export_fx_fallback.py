"""Graph fallback for forward models the Hugging Face FX tracer cannot trace.

transformers.utils.fx.symbolic_trace only supports a fixed list of
architectures (MobileNetV2ForImageClassification is not on it, and its
TF-style padding also breaks plain torch.fx.symbolic_trace). For such a model
the graph is taken with torch.export(strict=False) on meta / FakeTensor inputs
-- the same extraction the Generate path uses -- and rewritten into a
torch.fx GraphModule in the form the existing FX parser reads:

  * aten.conv2d / conv1d / linear / batch_norm / layer_norm / embedding whose
    weight belongs to a submodule -> call_module of that submodule
    (so Conv2d / Linear / BatchNorm2d ... are routed exactly as when traced
    by the HF tracer)
  * adaptive_avg_pool2d / max_pool2d -> call_module of a pooling module
  * pad / constant_pad_nd -> torch.nn.functional.pad (memory traffic)
  * hardtanh(0, 6) -> relu6, relu / gelu / silu / sigmoid / tanh -> functional
  * add / sub / mul / div -> operator, mean / sum -> torch, softmax -> functional
  * dropout (inference) -> removed; flatten / view / reshape -> kept as-is

Nothing else of the predictor changes: the rewritten graph goes through the
same parser, routers and calibration as a traced one.
"""
from __future__ import annotations

import operator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

TRACE_METHOD = "torch.export(strict=False) on meta/FakeTensor, rewritten to module graph"

_MODULE_OPS = {
    "conv2d": (nn.Conv2d,),
    "conv1d": (nn.Conv1d,),
    "linear": (nn.Linear,),
    "batch_norm": (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d),
    "layer_norm": (nn.LayerNorm,),
    "embedding": (nn.Embedding,),
}
_FUNCTIONS = {
    "relu": F.relu,
    "relu6": F.relu6,
    "relu_": F.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "softmax": F.softmax,
    "_softmax": F.softmax,
    "add": operator.add,
    "add_": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "mean": torch.mean,
    "sum": torch.sum,
    "flatten": torch.flatten,
    "cat": torch.cat,
}
_METHODS = {"view", "reshape", "permute", "transpose", "contiguous", "unsqueeze", "squeeze", "expand"}
_DROPOUT = {"dropout", "dropout_", "native_dropout", "feature_dropout", "alpha_dropout"}


class ExportFallbackError(RuntimeError):
    pass


def _aten_name(node: torch.fx.Node) -> str:
    text = str(node.target)
    if text.startswith("aten."):
        return text.split(".")[1]
    return getattr(node.target, "__name__", text)


def _owner(gm: torch.fx.GraphModule, weight: Any, kinds: tuple) -> str | None:
    """Path of the submodule of type `kinds` owning the get_attr parameter `weight`."""
    if not isinstance(weight, torch.fx.Node) or weight.op != "get_attr":
        return None
    path = str(weight.target).rsplit(".", 1)[0]
    try:
        module = gm.get_submodule(path)
    except AttributeError:
        return None
    return path if isinstance(module, kinds) else None


def export_module_graph(model: nn.Module, example: torch.Tensor | dict[str, torch.Tensor]) -> torch.fx.GraphModule:
    """torch.export(strict=False) graph of `model(example)` (or `model(**example)` for the
    HF dict input) as a module-level FX graph with one tensor placeholder."""
    model = model.eval()
    with torch.no_grad():
        if isinstance(example, dict):
            exported = torch.export.export(model, (), dict(example), strict=False)
        else:
            exported = torch.export.export(model, (example,), strict=False)
    source = exported.module()  # parameters as get_attr, same dotted names as `model`
    graph = torch.fx.Graph()
    env: dict[torch.fx.Node, Any] = {}
    # the original model is the new graph's root: its submodules keep their
    # types (nn.Conv2d, nn.BatchNorm2d, ...), which the parser routes on
    root = model
    extra = 0

    def arg(value):
        return torch.fx.node.map_arg(value, lambda n: env[n])

    for node in source.graph.nodes:
        if node.op == "placeholder":
            env[node] = graph.placeholder(node.name)
            continue
        if node.op == "get_attr":
            env[node] = graph.get_attr(node.target)
            continue
        if node.op == "output":
            graph.output(arg(node.args[0]))
            continue
        if node.op == "call_module" and str(node.target).startswith("_guards"):
            continue  # torch.export input guard check (shape asserts), no computation
        if node.op != "call_function":
            raise ExportFallbackError(f"unexpected node op {node.op} ({node.target})")
        name = _aten_name(node)
        args, kwargs = node.args, node.kwargs
        if name in _MODULE_OPS and len(args) >= 2:
            weight_index = {"embedding": 0, "layer_norm": 2}.get(name, 1)
            weight = args[weight_index] if len(args) > weight_index else None
            path = _owner(root, weight, _MODULE_OPS[name])
            if path is None:
                raise ExportFallbackError(f"{name} without an owning {_MODULE_OPS[name][0].__name__} module")
            data = args[1] if name == "embedding" else args[0]
            env[node] = graph.call_module(path, (arg(data),))
        elif name in _DROPOUT:
            env[node] = env[args[0]]
        elif name in {"pad", "constant_pad_nd"}:
            value = args[2] if len(args) > 2 else kwargs.get("value", 0.0)
            if name == "pad":
                mode = args[2] if len(args) > 2 else kwargs.get("mode", "constant")
                value = args[3] if len(args) > 3 else kwargs.get("value", None)
                env[node] = graph.call_function(F.pad, (arg(args[0]), list(args[1])), {"mode": mode, "value": value})
            else:
                env[node] = graph.call_function(F.pad, (arg(args[0]), list(args[1])), {"value": value})
        elif name in {"hardtanh", "hardtanh_"}:
            low = args[1] if len(args) > 1 else -1.0
            high = args[2] if len(args) > 2 else 1.0
            if (float(low), float(high)) != (0.0, 6.0):
                raise ExportFallbackError(f"hardtanh({low}, {high}) is not relu6")
            env[node] = graph.call_function(F.relu6, (arg(args[0]),))
        elif name in {"adaptive_avg_pool2d", "max_pool2d", "avg_pool2d"}:
            if name == "adaptive_avg_pool2d":
                module = nn.AdaptiveAvgPool2d(tuple(args[1]))
            elif name == "max_pool2d":
                module = nn.MaxPool2d(*args[1:])
            else:
                module = nn.AvgPool2d(*args[1:])
            target = f"_cgf_export_pool_{extra}"
            extra += 1
            root.add_module(target, module)
            env[node] = graph.call_module(target, (arg(args[0]),))
        elif name in _FUNCTIONS:
            env[node] = graph.call_function(_FUNCTIONS[name], arg(args), arg(dict(kwargs)))
        elif name in _METHODS:
            env[node] = graph.call_method(name, arg(args), arg(dict(kwargs)))
        else:
            raise ExportFallbackError(f"operation {node.target} has no module-graph rewrite")
    graph.lint()
    return torch.fx.GraphModule(root, graph)
