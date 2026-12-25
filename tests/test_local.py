import json
import unittest

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from experiments.audit import manifest, questions
from experiments.benchmark import METHODS, evaluate
from experiments.corpus import MODEL, PROJECTS, make_corpus
from experiments.paths import CACHE, DATASETS
from mnemore import Memory, Neighborhoods


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(CACHE / MODEL.split("/")[1], local_files_only=True)

    def test_manifest(self):
        self.assertEqual(manifest(self.tok), json.loads((DATASETS / "manifest.json").read_text()))

    def test_smoke(self):
        torch.set_num_threads(2)
        torch.manual_seed(888)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=32,
                intermediate_size=48,
                vocab_size=len(self.tok),
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                num_hidden_layers=2,
                max_position_embeddings=2048,
                attn_implementation="sdpa",
            )
        ).eval()
        source = "class Gadget:\n    def get(self):\n        return 1024\n" * 7
        ids = self.tok.encode(source, add_special_tokens=False)
        docs = {"a.py": source}
        data = (source, ids, docs, {"a.py": 0}, "")
        sample = dict(
            question="What number does Gadget.get return?",
            id="T",
            answer="1024",
            evidence=[("a.py", 3)],
        )
        for method in METHODS:
            with self.subTest(method):
                arm = {}
                evaluate(model, self.tok, "test", data, [sample, sample], method, arm, lambda: None)
                self.assertEqual(len(arm["rows"]), 2)
                self.assertEqual(arm["rows"][0]["answer"], arm["rows"][1]["answer"])
                if method == "full":
                    self.assertGreater(arm["kv_bytes"], 0)

    def test_limits(self):
        for project in PROJECTS:
            _, ids, docs, _, _ = make_corpus(self.tok, project)
            mem = Memory()
            mem.commit(0, docs)
            windows = Neighborhoods(docs)
            for row in questions(project, docs):
                count = lambda s: len(self.tok.encode(s, add_special_tokens=False))
                body, refs = windows.search(row["question"], count, 1532)
                self.assertLessEqual(count(body), 1532)
                self.assertTrue(refs)
                for p, a, z in refs:
                    self.assertIn("\n".join(docs[p].splitlines()[a - 1 : z]), body)


if __name__ == "__main__":
    unittest.main()
