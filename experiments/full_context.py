"""Paired supplementary trial with a controlled line count and exact CPU-backed KV."""

import gc
import hashlib
import json
import time
import traceback

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.audit import coverage, questions
from experiments.benchmark import CAP, DECODE, b, norm, split_mlps
from experiments.corpus import LIMIT, MODEL, PROJECTS, REV, UPSTREAM, make_corpus
from experiments.paths import DATASETS, RAW, output_file
from mnemore import Memory
from mnemore.prefix import PrefixCache, check_cache


def matched(mem, query, limit, enc):
    ranked = mem.search(query, len, 2**20, top_k=100000)
    lines = ranked.text.splitlines(keepends=True)
    assert len(lines) == len(ranked.sources)
    lo, hi = 0, len(lines) + 1
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if len(enc("".join(lines[-mid:]))) > limit:
            hi = mid
        else:
            lo = mid
    if not lo:
        return [], []
    return enc("".join(lines[-lo:])), [(p, i, i) for p, i in ranked.sources[-lo:]]


@torch.no_grad()
def extra(model, tok, data, samples, method, arm, save):
    text, ids, docs, _, _ = data
    fr = b.build_chat_framing(tok)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    prefix = enc(fr.user_prefix)
    stops = b.get_stop_token_ids(model, tok)
    x = lambda s: torch.tensor([s], device="cuda")

    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()

    def elapsed(t):
        return round(1000 * (tick() - t), 2)

    arm["rows"] = []
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    if method == "full":
        length = len(ids) + len(prefix)
        assert len(ids) == LIMIT and length + 128 < model.config.max_position_embeddings
        kv = PrefixCache(model.config)
        with split_mlps(model):
            model(input_ids=x(prefix + ids), past_key_values=kv, use_cache=True, logits_to_keep=1)
        assert len(kv.layers) == model.config.num_hidden_layers and all(
            l.get_seq_length() == length for l in kv.layers
        )
        gc.collect()
        torch.cuda.empty_cache()
        n_gpu = max(0, min(len(kv.layers), int((torch.cuda.mem_get_info()[0] / 2**30 - 6) / 0.501)))
        kv.move_prefix(model.device, n_gpu)
        arm.update(
            cache_tokens=length,
            kv_bytes=sum(t.nbytes for l in kv.layers for t in (l.keys, l.values)),
            cache_layers_gpu=n_gpu,
            cache_layers_cpu=len(kv.layers) - n_gpu,
        )
        print("RUN Full KV", length, "tokens", n_gpu, "GPU layers", flush=True)
    else:
        mem = Memory()
        mem.commit(0, docs)
        arm["source_json_bytes"] = mem.stored_bytes
    arm["build_ms"] = elapsed(start)
    arm["build_peak_bytes"] = torch.cuda.max_memory_allocated()
    limits = json.loads((RAW / "matched.json").read_text())
    for case in samples:
        q = case["question"]
        suffix = enc(b.format_query_text(q, fr))
        t = tick()
        extra = {}
        if method == "full":
            assert kv.get_seq_length() == length
            out = b._greedy_decode_loop(model, tok, x(suffix), kv, length, DECODE, stops)
            assert kv.get_seq_length() >= length + len(suffix)
            kv.crop(length)
            assert all(l.get_seq_length() == length for l in kv.layers)
        else:
            spec = limits[case["id"]]
            body, ranges = matched(mem, q, spec["limit"], enc)
            assert len(body) == spec["tokens"] and len(body) + len(prefix) <= CAP
            extra.update(ranges=ranges, search_ms=elapsed(t))
            length = len(prefix) + len(body)
            out = b.greedy_generate_zero_context(
                model, tok, x(prefix + body + suffix), DECODE, stops
            )
        ms = elapsed(t)
        ans = out.decoded_text
        expected = case["answer"]
        if "ranges" in extra:
            extra["anchors_found"] = coverage(extra.pop("ranges"), case["evidence"])
            assert extra["anchors_found"] == spec["matches"]
            extra["lines_selected"] = spec["selected"]
        arm["rows"].append(
            dict(
                id=case["id"],
                answer=ans,
                expected=expected,
                strict=ans.strip() == expected,
                normalized=norm(ans) == expected,
                query_ms=ms,
                context_tokens=length,
                question_tokens=len(suffix),
                **extra,
            )
        )
        arm["peak_bytes"] = torch.cuda.max_memory_allocated()
        save()
        if len(arm["rows"]) % 4 == 0:
            print("RUN Queries", case["id"], method, len(arm["rows"]), flush=True)


def main():
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    assert torch.cuda.is_available()
    print("RUN GPU", torch.cuda.get_device_name(), torch.__version__, flush=True)
    manifest = json.loads((DATASETS / "manifest.json").read_text())
    assert (
        hashlib.sha256((DATASETS / "questions.tsv").read_bytes()).hexdigest()
        == manifest["questions_sha256"]
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, token=False)
    print("RUN Loading", MODEL, flush=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REV,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
            token=False,
        )
        .eval()
        .to("cuda")
    )
    meta = dict(
        gpu=torch.cuda.get_device_name(),
        gpu_memory=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__,
        transformers=transformers.__version__,
        model=MODEL,
        revision=REV,
        dtype=str(model.dtype),
        model_bytes=sum(t.nbytes for t in model.parameters()),
        upstream=UPSTREAM,
        max_position_embeddings=model.config.max_position_embeddings,
        decode=DECODE,
        cap=CAP,
        question_digest=manifest["questions_sha256"],
        projects={},
    )
    result = output_file("extra.json")

    def save():
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        tmp.replace(result)

    meta["cache_check"] = check_cache(model, model.device)
    print("RUN Cache check", meta["cache_check"], flush=True)
    for project in PROJECTS:
        data = make_corpus(tok, project)
        src, ids, docs, offsets, digest = data
        spec = manifest["projects"][project]
        assert digest == spec["sha256"] and offsets == spec["file_starts"] and len(ids) == LIMIT
        samples = questions(project, docs)
        block = dict(tokens=len(ids), sha256=digest, files=len(docs), methods={})
        meta["projects"][project] = block
        for method in ("matched", "full"):
            gc.collect()
            torch.cuda.empty_cache()
            print("RUN Start", project, len(ids), method, flush=True)
            arm = block["methods"][method] = {}
            try:
                extra(model, tok, data, samples, method, arm, save)
                print(
                    "RUN Done",
                    project,
                    method,
                    sum(r["strict"] for r in arm["rows"]),
                    len(arm["rows"]),
                    "build_ms",
                    arm["build_ms"],
                    "peak_MiB",
                    round(arm["peak_bytes"] / 2**20),
                    flush=True,
                )
            except Exception as exc:
                arm["error"] = str(exc)[:440]
                print("RUN ERROR", project, method, repr(exc)[:440], flush=True)
                traceback.print_exc(limit=3)
            save()


if __name__ == "__main__":
    main()
