import json
import platform
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.request import urlopen

from scripts.metal_validation.run import platform_info

from .core import Client

START_INTERVAL = 1
SHUTDOWN_TIMEOUT = 20


def hardware(backend):
    host = {
        "backend": backend,
        "machine": platform.machine(),
        "os": platform.system() + " " + platform.release(),
    }
    if backend == "metal":
        host.update(platform_info())
    elif backend == "cuda":
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        )
        host["devices"] = gpu.strip().splitlines()
    return host


@contextmanager
def server(args, precision, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        str(args.binary.resolve()),
        "serve",
        "--host",
        "127.0.0.1",
        "-p",
        str(port),
        "-m",
        str(args.weights),
        "--dtype",
        args.dtype,
        "--max-model-len",
        str(args.limit),
    ]
    if args.backend == "cpu":
        cmd.append("--cpu")
    if precision != "none":
        cmd.extend(["--isq", precision])
    base = f"http://127.0.0.1:{port}"
    with log.open("x") as handle:
        process = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Server exited with {process.returncode}, see {log}"
                    )
                try:
                    with urlopen(
                        base + "/v1/models", timeout=START_INTERVAL
                    ) as response:
                        if json.load(response)["data"]:
                            break
                except OSError:
                    pass
                time.sleep(START_INTERVAL)
            else:
                raise TimeoutError(f"Server startup timeout, see {log}")
            yield Client(base, timeout=args.timeout), process.pid
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=SHUTDOWN_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def inventory(client, backend):
    def get(path):
        with urlopen(
            client.base.rstrip("/") + path, timeout=client.timeout
        ) as response:
            return json.load(response)

    host = get("/v1/system/info")
    if backend not in {d["kind"] for d in host["devices"]}:
        raise ValueError(f"Server did not report a {backend} device")
    if backend != "cpu" and not host["build"][backend]:
        raise ValueError(f"Missing server feature {backend}")
    models = get("/v1/models")["data"]
    limits = {m["id"]: m.get("max_model_len") for m in models}
    if client.model not in limits:
        raise ValueError(f"Server does not list {client.model}")
    return {
        "build": host["build"],
        "devices": host["devices"],
        "max_model_len": limits[client.model],
    }
