"""
cudnn_fix.py — make a ComfyUI-Zluda server survive headless (API) image generation
on AMD RDNA2 cards.

The problem: recent ComfyUI revisions enable cuDNN, which RDNA2/ZLUDA can't satisfy for
the VAE-decode / U-Net convs. In the browser the ovum-cudnn-wrapper node auto-patches cuDNN
via JavaScript on page load, so the GUI works — but a script driving ComfyUI over its HTTP
API never triggers that JS, so generation crashes with:

    RuntimeError: GET was unable to find an engine to execute this computation   (VAE decode)
    cuDNN error: CUDNN_STATUS_EXECUTION_FAILED                                    (sampler)

The fix: call the wrapper's global disable endpoint once after the server is up, which sets
torch.backends.cudnn.enabled = False for the server process.

Drop this next to your ComfyUI API client and call ensure_cudnn_disabled() (or wait_for_server(),
which calls it for you) before you submit workflows. Best-effort + idempotent: if the endpoint
isn't present (e.g. a non-ZLUDA ComfyUI), it silently does nothing.

Stdlib only. MIT-licensed. No warranty.
"""
import time
import urllib.request

DEFAULT_HOST = "http://127.0.0.1:8188"
_cudnn_disabled_hosts: set = set()


def server_is_up(host: str = DEFAULT_HOST) -> bool:
    try:
        with urllib.request.urlopen(f"{host}/system_stats", timeout=2):
            return True
    except Exception:
        return False


def ensure_cudnn_disabled(host: str = DEFAULT_HOST) -> None:
    """Disable cuDNN on the ComfyUI-Zluda server (RDNA2 fix). Idempotent per host."""
    if host in _cudnn_disabled_hosts:
        return
    try:
        with urllib.request.urlopen(
            f"{host}/ovum-cudnn-wrapper/cudnn/disable", timeout=10
        ):
            pass
    except Exception:
        pass  # endpoint absent (non-ZLUDA ComfyUI) or already off — safe to ignore
    _cudnn_disabled_hosts.add(host)


def wait_for_server(host: str = DEFAULT_HOST, timeout_sec: int = 120) -> None:
    """Block until ComfyUI answers, then apply the cuDNN fix. Raises on timeout."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if server_is_up(host):
            ensure_cudnn_disabled(host)
            return
        time.sleep(1)
    raise RuntimeError(f"ComfyUI server at {host} did not respond within {timeout_sec}s.")


if __name__ == "__main__":
    print("waiting for ComfyUI...")
    wait_for_server()
    print("server up; cuDNN disabled. Safe to submit workflows.")
