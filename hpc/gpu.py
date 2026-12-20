"""Search scoring as CUDA kernels written in Python with Numba (Lab 11).

score[i] = sigmoid(text[i]) + alpha * rank[i]: one independent calculation per
page, so each GPU thread handles one page.

    python -m hpc.gpu --pages 1000003            needs an NVIDIA GPU
    python -m hpc.gpu --simulate --pages 1003    correctness only, on the CPU

Steps follow the host/device model: create arrays on the host, copy them to the
device, launch kernel[blocks, threads], synchronize, copy back, compare with
NumPy. Times are printed only on a real GPU; simulator times mean nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

ALPHA = 2.5
cuda = None  # numba.cuda, imported on first use; the simulator needs it as a module global


def blocks_for(n: int, threads: int) -> int:
    """Blocks needed to cover n elements (round up)."""
    return (n + threads - 1) // threads


def reference(text: np.ndarray, rank: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-text)) + np.float32(ALPHA) * rank).astype(np.float32)


def make_kernels():
    @cuda.jit
    def thread_map(block, thread, formula, shortcut):
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        if i < formula.size:
            block[i], thread[i] = cuda.blockIdx.x, cuda.threadIdx.x
            formula[i], shortcut[i] = i, cuda.grid(1)

    @cuda.jit
    def add(a, b, out):
        i = cuda.grid(1)
        if i < out.size:  # bounds check: the last block is usually not full
            out[i] = a[i] + b[i]

    @cuda.jit(device=True)
    def sigmoid(v):  # device function: called by kernels, returns a value
        return 1.0 / (1.0 + math.exp(-v))

    @cuda.jit
    def squash(x, out):
        i = cuda.grid(1)
        if i < out.size:
            out[i] = sigmoid(x[i])

    @cuda.jit
    def saxpy(a, x, y):  # grid-stride loop: any launch size covers the array
        for i in range(cuda.grid(1), y.size, cuda.gridsize(1)):
            y[i] = a * x[i] + y[i]

    return thread_map, add, squash, saxpy


def run(n: int, threads: int, reps: int, simulate: bool) -> dict:
    global cuda
    if simulate:
        os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
    from numba import cuda as numba_cuda

    cuda = numba_cuda

    if not simulate and not cuda.is_available():
        raise SystemExit("no CUDA GPU available; use --simulate, or run on Google Colab (T4)")
    thread_map, add, squash, saxpy = make_kernels()
    rng = np.random.default_rng(440)
    text = rng.uniform(-10, 10, n).astype(np.float32)
    rank = rng.random(n).astype(np.float32)
    blocks = blocks_for(n, threads)

    maps = [np.zeros(8, dtype=np.int32) for _ in range(4)]
    index_ok = True
    for shape in ((1, 8), (2, 4), (4, 2)):
        device = [cuda.to_device(m) for m in maps]
        thread_map[shape[0], shape[1]](*device)
        cuda.synchronize()
        b, t, formula, shortcut = (d.copy_to_host() for d in device)
        index_ok &= bool((formula == np.arange(8)).all() and (shortcut == formula).all() and (b * shape[1] + t == formula).all())

    total = cuda.device_array(n, dtype=np.float32)
    add[blocks, threads](cuda.to_device(text), cuda.to_device(rank), total)
    add_ok = bool(np.allclose(total.copy_to_host(), text + rank, rtol=1e-6))

    ref = reference(text, rank)
    result: dict = {"cmd": "gpu-score", "pages": n, "threads_per_block": threads, "blocks": blocks,
                    "idle_threads": blocks * threads - n, "simulated": simulate, "index_ok": index_ok, "add_ok": add_ok}
    times = []
    for rep in range(reps + 1):  # rep 0 compiles the kernels and is not counted
        events = None if simulate else [cuda.event() for _ in range(4)]
        if events:
            events[0].record()
        d_text, d_rank = cuda.to_device(text), cuda.to_device(rank)
        d_score = cuda.device_array(n, dtype=np.float32)
        if events:
            events[1].record()
        squash[blocks, threads](d_text, d_score)
        saxpy[min(blocks, 32), threads](np.float32(ALPHA), d_rank, d_score)
        if events:
            events[2].record()
        score = d_score.copy_to_host()
        if events:
            events[3].record()
            events[3].synchronize()
            if rep:
                times.append([events[i].elapsed_time(events[i + 1]) for i in range(3)])
        if simulate:
            break
    result["ok"] = index_ok and add_ok and bool(np.allclose(score, ref, rtol=1e-5))
    if times:
        t0 = time.perf_counter()
        for _ in range(reps):
            reference(text, rank)
        result["numpy_ms"] = (time.perf_counter() - t0) * 1000 / reps
        result["to_device_ms"], result["kernel_ms"], result["to_host_ms"] = np.mean(times, axis=0).tolist()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU page scoring.")
    ap.add_argument("--pages", type=int, default=1_000_003)
    ap.add_argument("--threads", type=int, default=256, help="threads per block (max 1024)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--simulate", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.threads <= 1024 or args.pages < 1:
        ap.error("threads per block must be 1..1024 and pages >= 1")
    result = run(args.pages, args.threads, args.reps, args.simulate)
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
