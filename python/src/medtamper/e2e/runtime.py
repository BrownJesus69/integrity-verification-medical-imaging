"""Subprocess measurements and a CPU reference using the training preprocessing."""

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
from numpy.typing import NDArray

from medtamper.e2e.config import E2EError
from medtamper.tamper.io import read_ct


def execute(args: list[str | Path]) -> tuple[int, dict[str, Any] | None, float, int]:
    """Measure child wall time and peak RSS with 20 ms polling and unblocked pipes."""
    start = time.perf_counter()
    peak = 0
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen([str(a) for a in args], stdout=stdout, stderr=stderr) as child:
            process = psutil.Process(child.pid)
            while True:
                try:
                    memory = process.memory_info()
                    peak = max(peak, memory.rss, getattr(memory, "peak_wset", 0))
                except psutil.NoSuchProcess:
                    # Termination can race the final measurement.
                    break
                if child.poll() is not None:
                    break
                time.sleep(0.02)
            code = child.wait()
        seconds = time.perf_counter() - start
        stdout.seek(0)
        stderr.seek(0)
        output, error = stdout.read(), stderr.read()
    if code not in (0, 10, 20, 30):
        raise E2EError(f"Command exited {code}: {error.decode(errors='replace').strip()}")
    try:
        value = json.loads(output) if output.strip() else None
    except ValueError as exc:
        raise E2EError("Command did not emit JSON") from exc
    return code, value, seconds, peak


def python_logits(
    series: Path, model: Path, slab: int, batch: int
) -> tuple[NDArray[np.float32], list[str]]:
    """Read CT, assert the lossless rescale contract, normalize, then infer on CPU."""
    from medtamper.data.slabs import normalize, slab_indices

    volume = read_ct(series)
    if any(
        float(d.RescaleSlope) != 1 or not float(d.RescaleIntercept).is_integer()
        for d in volume.datasets
    ):
        raise E2EError("Parity requires lossless CT rescale")
    hu = volume.values().transpose(2, 1, 0)
    image = normalize(hu, "ct", "branch")
    if any(d % 16 for d in image.shape[-2:]):
        raise E2EError("Parity requires H/W multiples of sixteen")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    depth = len(image)
    outputs = []
    for start in range(0, depth, batch):
        inputs = np.stack(
            [
                image[slab_indices(z, depth, slab)].reshape(slab, *image.shape[-2:])
                for z in range(start, min(start + batch, depth))
            ]
        )
        outputs.append(session.run(["slice_logit"], {"image": inputs})[0].reshape(-1))
    return np.concatenate(outputs), [str(d.SOPInstanceUID) for d in volume.datasets]
