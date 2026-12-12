"""Build the CPU models with python -m tools.optimize_voice_models (onnx 1.23.2).

Only the pinned source graphs have the branch structure and reduction order
used here. Compare outputs with the original models before updating the hashes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import onnx
from onnx import helper, numpy_helper

from ground_control.models import SPEAKER_MODELS, VAD_FILE, VAD_SHA256, verified_path

MODELS = Path(__file__).resolve().parents[1] / "models"


def prune(graph, nodes):
    """Keep only nodes that contribute to a graph output."""
    needed = {out.name for out in graph.output}
    kept = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            needed.update(node.input)
            kept.append(node)
    del graph.node[:]
    graph.node.extend(reversed(kept))


def inline_branches(graph, choices):
    for node in graph.node:
        if node.op_type != "If":
            yield node
            continue
        branch = "then_branch" if next(choices) else "else_branch"
        sub = next(a.g for a in node.attribute if a.name == branch)
        yield from inline_branches(sub, choices)
        for source, target in zip(sub.output, node.output, strict=True):
            yield helper.make_node("Identity", [source.name], [target])


def specialize_vad(graph):
    """One 16 kHz stream, one 512-sample frame plus 64 samples of context."""
    shapes = {"input": [1, 576], "state": [2, 1, 128]}
    for inp in list(graph.input):
        if inp.name == "sr":
            graph.input.remove(inp)
        else:
            for dim, n in zip(inp.type.tensor_type.shape.dim, shapes[inp.name], strict=True):
                dim.dim_value = n
    # 16 kHz, squeeze the encoder output, use the supplied state, skip the
    # three unbatched LSTM conversions and squeeze the final singleton axis.
    choices = iter([True, True, True, False, False, False, True])
    prune(graph, list(inline_branches(graph, choices)))
    assert next(choices, None) is None


def split_sums(graph):
    """Weight each branch before adding it to the sum to avoid stacking all branches."""
    producers = {out: node for node in graph.node for out in node.output}
    weights = {w.name: w for w in graph.initializer}
    replacements = {}
    for node in graph.node:
        if node.op_type != "ReduceSum" or not node.name.startswith("/backbone/"):
            continue
        mul = producers[node.input[0]]
        cat = producers[mul.input[1]]
        w = weights[mul.input[0]]
        a = numpy_helper.to_array(w)
        assert mul.op_type == "Mul" and cat.op_type == "Concat" and cat.attribute[0].i == 1
        assert a.shape == (1, len(cat.input), a.shape[2], 1)
        assert numpy_helper.to_array(producers[node.input[1]].attribute[0].t).tolist() == [1]
        graph.initializer.remove(w)
        parts = []
        for j, src in enumerate(cat.input):
            branch = producers[src]
            assert branch.op_type == "Unsqueeze"
            prefix = f"{node.name}_part{j}"
            weight = prefix + "_weight"
            graph.initializer.append(numpy_helper.from_array(a[:, j], weight))
            product = node.output[0] if len(cat.input) == 1 else prefix + "_product"
            parts.append(helper.make_node("Mul", [branch.input[0], weight], [product], name=prefix))
            if j == 0:
                total = product
            else:
                target = node.output[0] if j == len(cat.input) - 1 else prefix + "_sum"
                parts.append(helper.make_node("Add", [total, product], [target], name=prefix + "_add"))
                total = target
        replacements[node.name] = parts
    assert len(replacements) == 7
    prune(graph, [part for node in graph.node for part in replacements.get(node.name, [node])])


def build(file, sha256, optimize):
    model = onnx.load(verified_path(MODELS, file, sha256))
    optimize(model.graph)
    onnx.checker.check_model(model)
    path = MODELS / "cpu" / file
    path.parent.mkdir(exist_ok=True)
    onnx.save(model, path)
    print(file, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    build(VAD_FILE, VAD_SHA256, specialize_vad)
    for spec in SPEAKER_MODELS.values():
        build(spec.file, spec.sha256, split_sums)
