"""D118: fold each activation clamp (a TFLite MINIMUM with a constant) into the tensor it clamps. Runs INSIDE the
conversion environment (D51), on the full-integer file: `python -m app.fit.fold_clamp <in.tflite> <out.tflite>`.

In int8 the clamp needs no op of its own: the input tensor takes the MINIMUM output's scale and zero point, so its
values saturate at the bound; its readers read it instead, and the op is removed. With the ops left in, the N6's
compiler ran 334 of 471 epochs in software for m1 (builder 9, 2026-11-29); folded, it places as the unclamped model
(117 + 2 + 0 of 119) and the AE3's estimate is the unclamped 28.07 ms, with the same outputs on the check tiles. A
clamp whose input is also read elsewhere, or is a model output, is left in place. Prints one JSON line."""

from __future__ import annotations

import json
import sys


def fold(src: str, dst: str) -> dict:
    import numpy as np
    from tensorflow.lite.python import schema_py_generated as schema
    from tensorflow.lite.tools import flatbuffer_utils as fu
    m = fu.read_model(src)
    g = m.subgraphs[0]

    def code(op):
        c = m.operatorCodes[op.opcodeIndex]
        return max(c.builtinCode, c.deprecatedBuiltinCode)

    def const(t):
        data = m.buffers[g.tensors[t].buffer].data
        return data is not None and len(data) > 0

    keep, folded, kept = [], 0, 0
    for op in g.operators:
        if code(op) == schema.BuiltinOperator.MINIMUM and len(op.inputs) == 2 and const(op.inputs[1]) \
                and not const(op.inputs[0]):
            x, y = int(op.inputs[0]), int(op.outputs[0])
            if any(p is not op and x in list(p.inputs) for p in g.operators) or x in list(g.outputs):
                keep.append(op)
                kept += 1
                continue
            g.tensors[x].quantization = g.tensors[y].quantization
            for p in g.operators:
                if p is not op:
                    p.inputs = np.array([x if i == y else i for i in p.inputs], dtype=np.int32)
            g.outputs = np.array([x if i == y else i for i in g.outputs], dtype=np.int32)
            folded += 1
        else:
            keep.append(op)
    g.operators = keep
    fu.write_model(m, dst)
    return {"folded": folded, "left_in_place": kept}


if __name__ == "__main__":
    print(json.dumps(fold(sys.argv[1], sys.argv[2])))
