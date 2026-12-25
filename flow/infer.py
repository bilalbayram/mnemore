"""Qwen paired evaluation. Only the unlabeled input archive is available to the model."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import torch
import transformers
from common import MAX_NEW, MODEL, REV, frame, greedy
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def main():
    raw = gzip.decompress(Path("inputs.json.gz").read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == sys.argv[1]
    jobs = json.loads(raw)
    assert len(jobs) == 85 and all(
        set(job) == {"question", "contexts"} and set(job["contexts"]) == {"windows", "function"}
        for job in jobs.values()
    )
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    print("RUN Loading", MODEL, torch.cuda.get_device_name(), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, token=False)
    enc, prefix, suffix = frame(tok)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REV,
            token=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .eval()
        .to("cuda")
    )
    stops = set(model.generation_config.eos_token_id)
    assert stops == {151643, 151645}
    record = {
        "input_sha256": digest,
        "model": MODEL,
        "revision": REV,
        "decode": MAX_NEW,
        "device": torch.cuda.get_device_name(),
        "dtype": str(model.dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "runs": {"windows": {}, "function": {}},
    }

    def save():
        p = Path("predictions.tmp")
        p.write_text(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        p.replace("predictions.json")

    for i, (key, case) in enumerate(jobs.items()):
        for method, context in case["contexts"].items():
            source = enc(context)
            assert 0 < len(source) <= 1533
            ids = torch.tensor([prefix + source + suffix(case["question"])], device="cuda")
            out = greedy(model, ids, stops)
            record["runs"][method][key] = {
                "answer": tok.decode(out, skip_special_tokens=True),
                "source": len(source),
                "new": len(out),
            }
        if (i + 1) % 5 == 0:
            save()
            print("RUN Paired", i + 1, flush=True)
    assert all(len(rows) == 85 for rows in record["runs"].values())
    print("RUN Verified 170 predictions", flush=True)


if __name__ == "__main__":
    main()
