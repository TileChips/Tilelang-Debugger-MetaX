"""Capture the six pinned ed742c0 examples with their C500 TileLang ports."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from ..analysis import manifest, save
from ..source import load


# SHA-256 of canonical JSON [original driver text, kernel text, parsed monitor].
# The signatures are pinned independently of any local changes to examples/.
FIXTURES = {
    "eb4f9f0a9d4f5029a6c93b7122cf0712cdbd52dc2f82381c30ec606398ad5f82": "gemm",
    "f8e92d1c823c273917fe13f433dfab3b0d3cb644d782ac8756d348875b2ec17c": "gemm-k",
    "027633d2d986665e94889c5e4e92d8c28d175e5774f092438b148113223bc1cd": "gelu",
    "311a63dcfd6186b7c329194eddfabbc0a03572ef12f40b165e2b58dbf3b6a421": "sum-257",
    "5c4a25d7c18e68cb44807c1dd5edd67cdb7f3602b32e17a63510fb87cec56b9c": "sum-256",
    "992777704c5e6301b568abe05644a168a90b96e564361431c6d2f873f0b4a2cf": "gqa",
}


def resolve(driver, monitor, source):
    kernel, _, origin = load(monitor, source)
    driver_text = Path(driver).read_text(encoding="utf-8")
    config = origin["original_config"]
    packed = json.dumps([driver_text, kernel, config], sort_keys=True, ensure_ascii=False,
                        separators=(",", ":"), allow_nan=False).encode("utf-8")
    signature = hashlib.sha256(packed).hexdigest()
    if signature not in FIXTURES:
        raise ValueError("MACA fixture mismatch: the driver, kernel and complete monitor must match "
                         "one of the ed742c0 built-in GEMM, GELU, Sum or GQA examples")
    return FIXTURES[signature], signature, driver_text, kernel, config


def run(driver, monitor, source, output, timeout, engine):
    from ..reporting.load import load as load_report
    if timeout <= 0:
        raise ValueError("--timeout must be positive")
    case, signature, driver_text, kernel, config = resolve(driver, monitor, source)
    if engine == "reviewed" and case == "gemm":
        raise ValueError("the schema-3 quickstart GEMM uses --engine source")
    if sys.platform != "linux":
        raise ValueError("MACA capture requires the Linux C500 environment")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"capture output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".maca-run-") as temporary:
        capture = Path(temporary) / "capture"
        command = [sys.executable, "-m", __spec__.name, case, str(capture)]
        process = subprocess.Popen(command, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException as exc:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise ValueError(f"MACA capture exceeded {timeout}s") from None
            raise
        if code:
            raise ValueError(f"MACA fixture worker exited {code}")
        data = load_report(capture)
        matched = data["analysis"]["matched"]
        identical = data["run"]["cross_run"]["status"] == "identical"
        # Preserve the upstream request alongside the actual backend kernel.
        (capture / "upstream_driver.py").write_text(driver_text, encoding="utf-8")
        (capture / "upstream_kernel.py").write_text(kernel, encoding="utf-8")
        save(capture / "upstream_monitor.json", config)
        settings = json.loads((capture / "run.json").read_text(encoding="utf-8"))
        settings["metadata"]["upstream_fixture"] = dict(case=case, commit="ed742c0", signature=signature)
        save(capture / "run.json", settings)
        hashes = manifest(capture)
        hashes.pop("capture-manifest.json")
        save(capture / "capture-manifest.json", hashes)
        capture.rename(output)
    return dict(status="passed" if matched and identical else "failed",
                numerical_status="passed" if matched else "failed", identical_outputs=identical,
                backend="maca", case=case, output=str(output))


def worker(case, output):
    examples = Path(__file__).resolve().parents[3] / "examples" / "c500"
    if not (examples / "aligned_gemm.py").is_file():
        raise RuntimeError("MACA fixed examples require the C500 project checkout with examples/c500")
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    try:
        import torch
        import tilelang
    except ImportError as exc:
        raise RuntimeError("MACA fixtures require tilelang-metax and MetaX PyTorch; "
                           "from the project root set repo=$PWD and source examples/c500/maca_env.sh") from exc
    if not torch.cuda.is_available() or "C500" not in torch.cuda.get_device_name(0):
        raise RuntimeError("MACA fixtures require a visible MetaX C500")
    sys.path.insert(0, str(examples))
    if case in ("gemm", "gemm-k"):
        from aligned_gemm import run as capture
    else:
        from aligned_base import run as capture
    capture(case, Path(output))


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2])
