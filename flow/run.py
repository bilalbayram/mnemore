"""One short, isolated L4 comparison via the existing Colab MCP bridge."""

import base64
import gzip
import json
import sys
import time
import uuid
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCALE = HERE.parent / "scale"
sys.path.insert(0, str(SCALE))
from run_colab import LAUNCH, PROGRESS, SETUP, START, log, release, rpc, upload

# Allow over two minutes for cleanup within the 900 second allocation.
DEADLINE = 720


def plan():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    archive = (HERE / "work/prompts.json.gz").read_bytes()
    digest = sha256(gzip.decompress(archive)).hexdigest()
    assert digest == json.loads((HERE / "evidence.json").read_bytes())["payload_sha256"]
    assert not (HERE / "predictions.json").exists(), "Keep each new run in a separate folder"
    for entry in (HERE / "protocol.sha256").read_text().splitlines():
        expected, path = entry.split()
        assert sha256((HERE / path).read_bytes()).hexdigest() == expected, path
    filename = "flow-" + uuid.uuid4().hex + ".gz"
    scripts = {
        "inference.py": HERE / "infer.py",
        "common.py": SCALE / "inference.py",
        "prefix.py": SCALE / "prefix.py",
    }
    write = "".join(
        f"(scale_work/{name!r}).write_text({path.read_text()!r})\n"
        for name, path in scripts.items()
    )
    launch = write + LAUNCH.replace("INPUT_FILE", filename).replace(
        "ARCHIVE_HASH", sha256(archive).hexdigest()
    ).replace("PAYLOAD_HASH", digest)
    for snippet in (SETUP, launch, PROGRESS):
        compile(snippet, "colab", "exec")
    return archive, digest, filename, launch


def main():
    archive, digest, filename, launch = plan()
    if sys.argv[1:] != ["run"]:
        print("Verified. The run argument uses Colab credits.")
        return
    assert not rpc("list_runtimes").get("runtimes", []), "Existing runtime is active"
    spec = {"accelerator": "L4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}
    assert any(
        s["key"] == spec and s.get("eligible") for s in rpc("list_runtime_specs")["runtimeSpecs"]
    )
    log("Requesting one L4")
    runtime = rpc(
        "create_runtime", {"runtime": {"runtimeSpec": spec}, "requestId": str(uuid.uuid4())}
    )["name"]
    session = runtime + "/sessions/flow-" + uuid.uuid4().hex

    def execute(code):
        result = rpc(
            "execute_code", {"session": session, "executionId": str(uuid.uuid4()), "code": code}
        )
        if result.get("executionError") or result.get("outputTruncated"):
            raise RuntimeError("Colab execution failed or output truncated")
        lines = result.get("stdout", "").splitlines()
        for line in lines:
            if line.startswith(("RUN", "EXIT", "ERROR", "STARTED")):
                log(line[:150])
        return lines

    try:
        made = rpc("create_session", {"parent": runtime, "sessionId": session.split("/")[-1]})
        assert made["name"] == session
        seconds = int(DEADLINE - (time.monotonic() - START))
        if seconds < 240:
            raise TimeoutError("Provisioning took too long")
        assert any(
            "NVIDIA L4" in line for line in execute(SETUP.replace("TIME_LIMIT", str(seconds)))
        )
        upload(runtime, archive, filename)
        log("Uploaded unlabeled archive", len(archive))
        assert any(line.startswith("STARTED") for line in execute(launch))
        while time.monotonic() - START < DEADLINE:
            lines = execute(PROGRESS)
            if any(line.startswith("PACKAGE ") for line in lines):
                raw = gzip.decompress(
                    base64.b64decode(
                        next(line[8:] for line in lines if line.startswith("PACKAGE ")),
                        validate=True,
                    )
                )
                check = sha256(raw).hexdigest()
                assert "SHA256 " + check in lines
                result = json.loads(raw)
                assert result["input_sha256"] == digest
                partial = HERE / "work/predictions.partial"
                partial.write_bytes(raw)
                counts = [len(rows) for rows in result["runs"].values()]
                log("Saved", counts)
            if any(line.startswith("EXIT ") for line in lines):
                assert "EXIT 0" in lines and counts == [85, 85]
                partial.replace(HERE / "predictions.json")
                (HERE / "predictions.sha256").write_text(check + "\n")
                log("Finished", check)
                return
        raise TimeoutError("Colab compute time limit")
    finally:
        release(runtime, session if "made" in locals() else None)


if __name__ == "__main__":
    main()
