"""Runs in the conversion environment, which has LiteRT (the app's own has not): the 8-bit model on batches of windows.

stdin: a line {"n": k}, then k x 256 x 256 x 3 bytes (RGB). stdout: one line {"outputs": [{"shape", "dtype", "quant"}]}
at the start; per batch every window's output tensors, raw, in that order. Ends when stdin does."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from app.bench.agent.bench_agent import LiteRT


def main() -> None:
    out, rt = sys.stdout.buffer, LiteRT()
    many = max(1, min(4, (os.cpu_count() or 2) // 2))
    models = [rt.open(sys.argv[1], 1) for _ in range(many)]       # one interpreter a thread: LiteRT's is not shared
    shape = rt.describe(models[0])
    out.write((json.dumps(shape) + "\n").encode())
    out.flush()
    with ThreadPoolExecutor(many) as pool:
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return
            n, size = json.loads(line)["n"], 256 * 256 * 3
            raw = [sys.stdin.buffer.read(size) for _ in range(n)]

            def share(k):
                return [(i, rt.infer(models[k], raw[i], (256, 256, 3))) for i in range(k, n, many)]
            done = dict(x for part in pool.map(share, range(many)) for x in part)
            for i in range(n):
                for _, _, data in done[i]:
                    out.write(data)
            out.flush()


if __name__ == "__main__":
    main()
