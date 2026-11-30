"""Start the probabilistic farm field explorer from this repository: fetch the release asset (checkpoint and test
scenes) if it is not here yet, then serve the app.

    python3 start_demo.py                  fetch, then serve http://127.0.0.1:8050 and open it in the browser
    python3 start_demo.py --no-browser --port 8060 --device cpu

From a notebook (explorer_colab.ipynb): ``fetch()``, ``server = start()``, then ``colab_open()``.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "FPWRasmussen/ProbabilisticFarmField-Demo"
TAG, ASSET = "data-v1", "pff_demo_data.zip"
PFF = HERE / "WakeModels" / "ProbabilisticFarmField"
CHECKPOINT = PFF / "outputs" / "runs" / "pff_unc_dvec_s1" / "model.pt"


def fetch() -> None:
    """The release asset (checkpoint, test scenes, PF15's C_T table) unpacked into WakeModels/, unless it is there."""
    if CHECKPOINT.exists():
        return
    import urllib.request

    target = HERE / ASSET
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{ASSET}"
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, target)
    with zipfile.ZipFile(target) as z:
        z.extractall(HERE)
    target.unlink()
    print("checkpoint and test scenes in", PFF / "outputs", flush=True)


def environment() -> dict:
    """The explorer's environment: the vendored CorRESWakeSurrogate on the path, the vendored deck style."""
    path = str(HERE / "WakeModels" / "CorRESWakeSurrogate" / "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (path, os.environ.get("PYTHONPATH")) if p),
            "PFF_DECK_STYLE": str(HERE / "WakeModels" / "deck_style"), "MPLBACKEND": "Agg"}


def start(port: int = 8050, device: str = "auto", log: Path = HERE / "explorer.log",
          wait: float = 300.0) -> subprocess.Popen:
    """The explorer serving on *port* in the background (its output in *log*), once it answers."""
    out = open(log, "w")
    server = subprocess.Popen([sys.executable, "app/explorer.py", "--no-browser", "--port", str(port), "--device",
                               device], cwd=PFF, env=environment(), stdout=out, stderr=subprocess.STDOUT)
    began = time.time()
    while time.time() - began < wait:
        if server.poll() is not None:
            raise RuntimeError(f"the explorer stopped:\n{log.read_text()[-3000:]}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                print(log.read_text().splitlines()[0], flush=True)
                return server
        time.sleep(1.0)
    server.terminate()
    raise TimeoutError(f"the explorer did not answer on port {port} within {wait:.0f} s:\n{log.read_text()[-3000:]}")


def colab_open(port: int = 8050, height: int = 1300) -> None:
    """In Colab: a link to the app in a new tab through the port proxy, and the app inside the notebook."""
    from google.colab import output

    output.serve_kernel_port_as_window(port, anchor_text="Open the explorer in a new tab")
    output.serve_kernel_port_as_iframe(port, height=height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto: cuda where there is one")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    fetch()
    command = [sys.executable, "app/explorer.py", "--port", str(args.port), "--device", args.device]
    os.chdir(PFF)
    os.execve(sys.executable, command + (["--no-browser"] if args.no_browser else []), environment())


if __name__ == "__main__":
    main()
