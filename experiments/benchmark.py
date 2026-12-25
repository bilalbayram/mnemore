"""Paired 128 Ki-token repository QA. No tested project's code is imported."""

import gc
import hashlib
import json
import sys
import time
import traceback
from contextlib import contextmanager

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.audit import coverage, questions
from experiments.corpus import LIMIT, MODEL, PROJECTS, REV, UPSTREAM, make_corpus
from experiments.paths import CACHE, DATASETS, output_file
from mnemore.memory import Memory
from mnemore.retrieval import Neighborhoods

sys.path.insert(0, str(CACHE / "upstream"))
from benchmarks import bench_generative_suite as b

CAP = 1536
DECODE = 24
METHODS = ("closed", "tail", "lines", "windows", "full", "cls")


def norm(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
        return s[1:-1]
    return s


@contextmanager
def split_mlps(model, step=4096):
    # Only the pointwise feed-forward computation is split. Attention sees all tokens.
    old = []
    for layer in model.model.layers:
        mlp = layer.mlp
        old.append((mlp, mlp.forward))

        def f(x, fn=mlp.forward):
            return torch.cat([fn(y) for y in x.split(step, dim=1)], dim=1)

        mlp.forward = f
    try:
        yield
    finally:
        for module, fn in old:
            module.forward = fn


def full_cache(model, x):
    with split_mlps(model):
        result = model(input_ids=x, use_cache=True, logits_to_keep=1)
    kv = result.past_key_values
    assert len(kv.layers) == model.config.num_hidden_layers
    assert all(kv.get_seq_length(i) == x.shape[1] for i in range(len(kv.layers)))
    size = sum(t.nbytes for layer in kv.layers for t in (layer.keys, layer.values))
    return kv, size


@torch.no_grad()
def evaluate(model, tok, project, data, samples, method, arm, save):
    source, ids, docs, offsets, digest = data
    fr = b.build_chat_framing(tok)
    stops = b.get_stop_token_ids(model, tok)
    dev = model.device
    gpu = dev.type == "cuda"

    def enc(t):
        return tok.encode(t, add_special_tokens=False)

    def tensor(seq):
        return torch.tensor([seq], device=dev)

    def tick():
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    def elapsed(t):
        return round(1000 * (tick() - t), 2)

    prefix = enc(fr.user_prefix)
    budget = CAP - len(prefix)
    context = prefix + ids
    n = len(context)
    assert n + 128 < model.config.max_position_embeddings
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = tick()
    arm["rows"] = []
    if method in ("lines", "windows"):
        mem = Memory()
        rev = mem.commit(0, docs)
        arm["source_json_bytes"] = mem.stored_bytes
        if method == "windows":
            index = Neighborhoods(mem.snapshot()[1])
    if method == "full":
        cache, arm["kv_bytes"] = full_cache(model, tensor(context))
        arm["cache_tokens"] = cache.get_seq_length()
    if method == "cls":
        engine = b.CLSV2Engine(b.CLSV2Config(chunk_size=1024, max_hippocampus_tokens=CAP))

        def lex(s):
            return tok(s, add_special_tokens=False, return_offsets_mapping=True)

        a, z = lex(fr.user_prefix), lex(source)
        assert a.input_ids + z.input_ids == context
        k = len(fr.user_prefix)
        off = a.offset_mapping + [(s + k, e + k) for s, e in z.offset_mapping]
        reg = engine.prefill(
            model,
            tensor(context),
            source_text=fr.user_prefix + source,
            offset_mapping=off,
            repo_id=project,
        )
        arm.update(
            register_bytes=reg.exact_bytes(),
            ttt_steps=reg.meta["ttt_steps_run"],
            prefill_ms=elapsed(start),
        )
        session = engine.materialize_session(model, reg, device=dev)
        arm.update(
            kv_bytes=session.session_kv_bytes(),
            adapter_bytes=sum(
                t.nbytes for pair in session.neocortex_adapters.values() for t in pair
            ),
        )
    arm["build_ms"] = elapsed(start)
    if gpu:
        arm["build_peak_bytes"] = torch.cuda.max_memory_allocated()
    for sample in samples:
        text = sample["question"]
        suffix = enc(b.format_query_text(text, fr))
        begin = tick()
        extra = {}
        if method == "full":
            length = n
            assert cache.get_seq_length() == length
            out = b._greedy_decode_loop(model, tok, tensor(suffix), cache, length, DECODE, stops)
            assert cache.get_seq_length() >= length + len(suffix)
            cache.crop(length)
            assert all(cache.get_seq_length(i) == length for i in range(len(cache.layers)))
        elif method == "cls":
            length = session.hippocampus_token_count
            out = b.greedy_generate_cls_v2(
                engine, model, tok, session, tensor(suffix), [], DECODE, stops
            )
            extra.update(flagged=bool(out.escalated), spill=out.spill_reason)
        else:
            source_ids = []
            if method == "tail":
                source_ids = ids[-budget:]
            if method in ("lines", "windows"):
                count = lambda s: len(enc(s))
                if method == "lines":
                    hit = mem.search(text, count, budget, revision=rev)
                    body, ranges = hit.text, [(p, i, i) for p, i in hit.sources]
                else:
                    body, ranges = index.search(text, count, budget)
                source_ids = enc(body)
                extra.update(ranges=ranges, search_ms=elapsed(begin))
            chosen = prefix + source_ids
            length = len(chosen)
            assert length <= CAP
            out = b.greedy_generate_zero_context(model, tok, tensor(chosen + suffix), DECODE, stops)
        ms = elapsed(begin)
        answer = out.decoded_text
        target = sample["answer"]
        if "ranges" in extra:
            extra["anchors_found"] = coverage(extra["ranges"], sample["evidence"])
        arm["rows"].append(
            dict(
                id=sample["id"],
                answer=answer,
                expected=target,
                strict=answer.strip() == target,
                normalized=norm(answer) == target,
                context_tokens=length,
                question_tokens=len(suffix),
                query_ms=ms,
                **extra,
            )
        )
        if gpu:
            arm["peak_bytes"] = torch.cuda.max_memory_allocated()
        save()


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    manifest = json.loads((DATASETS / "manifest.json").read_text())
    assert (
        manifest["questions_sha256"]
        == hashlib.sha256((DATASETS / "questions.tsv").read_bytes()).hexdigest()
    )
    print("RUN GPU", torch.cuda.get_device_name(), "torch", torch.__version__, flush=True)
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
    result = output_file("gpu.json")

    def save():
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        tmp.replace(result)

    print("RUN Model ready", model.config.max_position_embeddings, flush=True)
    for project in PROJECTS:
        data = make_corpus(tok, project)
        src, ids, docs, offsets, digest = data
        spec = manifest["projects"][project]
        assert digest == spec["sha256"] and offsets == spec["file_starts"] and len(ids) == LIMIT
        samples = questions(project, docs)
        block = dict(tokens=len(ids), sha256=digest, files=len(docs), methods={})
        meta["projects"][project] = block
        for method in METHODS:
            gc.collect()
            torch.cuda.empty_cache()
            print("RUN Start", project, len(ids), method, flush=True)
            arm = block["methods"][method] = {}
            try:
                evaluate(model, tok, project, data, samples, method, arm, save)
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
