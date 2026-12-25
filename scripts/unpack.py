"""Restore one Colab cell's plain-text output to a byte-identical JSON archive."""

import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

from experiments.paths import output_file


def unpack(log):
    checksum = re.search(r"SHA256\s+([a-f0-9]{64})", log)[1]
    total = int(re.search(r"END128\s+(\d+)", log)[1])
    data = ""
    for pos, part in re.findall(r"DATA128\s+(\d+)\s+([0-9A-Za-z+/=]+)", log):
        if int(pos) != len(data):
            raise ValueError("Missing or duplicated data segment")
        data += part
    if len(data) != total:
        raise ValueError("Incomplete output")
    raw = gzip.decompress(base64.b64decode(data, validate=True))
    assert hashlib.sha256(raw).hexdigest() == checksum
    json.loads(raw)
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", type=Path)
    parser.add_argument("name", choices=["gpu", "extra"])
    args = parser.parse_args()
    content = args.cell.read_text()
    raw = unpack(content)
    output_file(args.name + ".json").write_bytes(raw)
    output_file(args.name + ".log").write_text(
        "\n".join(s for s in content.splitlines() if "DATA128" not in s) + "\n"
    )
