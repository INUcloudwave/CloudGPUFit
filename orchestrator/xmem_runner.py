"""Invokes the VRAM predictor (vram_final/predict.py, the final CPU-trace + xMem
method) inside the xmem-cpu container and classifies the outcome.

Never builds a shell string from user input — the model name is user-supplied
and subprocess here always takes an argv list (no shell=True), so it can't be
used for command injection.
"""

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

CONTAINER_NAME = "xmem-cpu"
SCRIPT_PATH = "/work/xMem/vram_final/predict.py"
WORKDIR = "/work/xMem"

# The final predictor downloads the model weights once (HF cache is mounted
# from the host, so later runs reuse them), runs ONE real invocation on the
# CPU and replays the recorded requests per GPU. CPU time scales with model
# size x batch x sequence length; override with CGF_VRAM_TIMEOUT_SECONDS.
TIMEOUT_SECONDS = int(os.environ.get("CGF_VRAM_TIMEOUT_SECONDS", "1800"))

# Host environment variables forwarded to the predictor process when set:
# HF_TOKEN for gated models, CGF_VRAM_CPU_MODE (auto|fp16_real|fp32_shadow)
# and CGF_THREADS (torch threads of the CPU run).
FORWARDED_ENV = ("HF_TOKEN", "CGF_VRAM_CPU_MODE", "CGF_THREADS")

# Keys the predictor's --json request reads. Everything else on the
# incoming payload (type, deployment, warnings, ...) is dropped before it ever
# reaches the subprocess.
XMEM_KEYS = {
    "model",
    "batch_size",
    "seq_len",
    "encoder_seq_len",
    "decoder_seq_len",
    "resolution",
    "dtype",
    "mode",
    "max_new_tokens",
    "model_config",
    "workload_type",
    "threads",
    "gpu_name",
}

PHASE_PREPARING = "VRAM 예측 준비 중…"
PHASE_PREFIX = "CGF_PHASE "


def build_xmem_args(payload: dict[str, Any]) -> dict[str, Any]:
    params = payload.get("params") or {}
    # dtype lives on the top-level payload, not in params — it must be applied
    # after the **params spread so it can't be shadowed by a stray params
    # entry. The predictor supports FP16 only and rejects anything else
    # with a message instead of silently predicting FP16.
    merged = {
        "model": payload["model"],
        "batch_size": payload["batch_size"],
        **params,
        "dtype": payload["dtype"],
        # Same reasoning as dtype above: applied after **params so it can't be
        # shadowed (the predictor reads image_size from it when a vision
        # request has no resolution).
        "model_config": payload.get("model_config_snapshot"),
        # Decides the AutoModel class, the synthetic input and generate vs
        # forward in the predictor.
        "workload_type": payload.get("type"),
    }
    return {k: v for k, v in merged.items() if k in XMEM_KEYS and v is not None}


def cache_key_for(xmem_args: dict[str, Any]) -> str:
    import hashlib

    from cache_key import VRAM_PREDICTOR_VERSION, vram_code_fingerprint
    return hashlib.sha256(json.dumps({"version":VRAM_PREDICTOR_VERSION,"source":vram_code_fingerprint(),"args":xmem_args}, sort_keys=True).encode("utf-8")).hexdigest()


def parse_result(stdout: str) -> Optional[dict]:
    # The predictor prints json.dumps(result, indent=2) — a multi-line block.
    # Find the last line that starts a top-level object (a "\n{" at column 0)
    # and parse from there instead of assuming the JSON is on the last line.
    idx = stdout.rfind("\n{")
    start = 0 if stdout.lstrip().startswith("{") and idx == -1 else idx + 1
    try:
        return json.loads(stdout[start:])
    except json.JSONDecodeError:
        return None


@dataclass
class RunOutcome:
    status: str  # "succeeded" | "failed"
    result: Optional[dict] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


def _tail(stdout: str, stderr: str) -> str:
    return f"{stdout[-2000:]}\n{stderr[-2000:]}".strip()


def _phase_for_line(line: str) -> Optional[str]:
    if line.startswith(PHASE_PREFIX):
        return "VRAM 예측: " + line[len(PHASE_PREFIX):].strip()
    return None


def run_xmem(xmem_args: dict[str, Any], on_progress: Optional[Callable[[str], None]] = None) -> RunOutcome:
    """Streams the subprocess's stdout so on_progress can relay the
    predictor's "CGF_PHASE ..." lines (download, CPU trace, replay)."""
    report = on_progress or (lambda _msg: None)
    report(PHASE_PREPARING)

    try:
        # The args go in over stdin, not as an argv string: model_config alone is
        # ~60 KB for a vision model (id2label/label2id carry 1000 ImageNet class
        # names), which blows past Windows' 32 KB command-line limit.
        env_args = []
        for name in FORWARDED_ENV:
            if os.environ.get(name):
                env_args += ["-e", name]
        proc = subprocess.Popen(
            [
                "docker", "exec", "-i", "-w", WORKDIR, *env_args, CONTAINER_NAME,
                "python", SCRIPT_PATH,
                "--json", "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError as exc:
        return RunOutcome(status="failed", error_code="internal", error_message=f"'docker'를 찾을 수 없습니다: {exc}")

    # Closed immediately: the predictor reads stdin to EOF before it does
    # anything else, so leaving it open would hang the run.
    proc.stdin.write(json.dumps(xmem_args))
    proc.stdin.close()

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _pump(stream, sink: list[str], watch_for_phase: bool) -> None:
        for line in stream:
            sink.append(line)
            if watch_for_phase:
                phase = _phase_for_line(line)
                if phase:
                    report(phase)
        stream.close()

    reader_out = threading.Thread(target=_pump, args=(proc.stdout, stdout_chunks, True), daemon=True)
    reader_err = threading.Thread(target=_pump, args=(proc.stderr, stderr_chunks, False), daemon=True)
    reader_out.start()
    reader_err.start()

    try:
        proc.wait(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return RunOutcome(
            status="failed",
            error_code="timeout",
            error_message=(
                f"CPU 프로파일링이 {TIMEOUT_SECONDS // 60}분을 초과했습니다. "
                "네트워크가 아니라 모델 크기·배치 크기·시퀀스 길이에 비례해 CPU 연산 시간이 늘어나는 것이니, "
                "더 작은 설정으로 다시 시도해보세요."
            ),
        )
    finally:
        reader_out.join(timeout=5)
        reader_err.join(timeout=5)

    stdout = "".join(stdout_chunks)
    stderr = "".join(stderr_chunks)

    parsed = parse_result(stdout)

    # Success/failure is judged from the JSON body, never from the exit code:
    # the predictor prints {"status": "error", ...} AND calls sys.exit(1) on
    # its own caught errors, so returncode alone can't distinguish that from a
    # crash with no JSON at all.
    if parsed and parsed.get("status") == "ok":
        return RunOutcome(status="succeeded", result=parsed)

    if parsed and parsed.get("status") == "error":
        return RunOutcome(
            status="failed",
            error_code="model_load_failed",
            error_message=str(parsed.get("error", "VRAM 예측에 실패했습니다.")),
        )

    if proc.returncode == -9 or "Killed" in stderr:
        return RunOutcome(
            status="failed",
            error_code="oom",
            error_message="CPU 메모리 부족으로 프로파일링 프로세스가 종료되었습니다.",
        )

    return RunOutcome(status="failed", error_code="internal", error_message=_tail(stdout, stderr))
