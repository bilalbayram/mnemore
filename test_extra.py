import unittest,json,torch
from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
from supplement import matched
from prefix import check_cache
from corpus import BASE,MODEL,PROJECTS,make_corpus
from memory import Memory
from audit import coverage,questions

class Tests(unittest.TestCase):
    def test_lossless(self):
        torch.manual_seed(2026)
        torch.set_num_threads(2)
        model=Qwen3ForCausalLM(Qwen3Config(hidden_size=32,intermediate_size=48,vocab_size=256,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,num_hidden_layers=2,max_position_embeddings=2048,
            attn_implementation='sdpa')).eval()
        self.assertTrue(check_cache(model,torch.device('cpu')))
    def test_matching(self):
        tok=AutoTokenizer.from_pretrained(BASE/MODEL.split('/')[1],local_files_only=True)
        limits=json.loads((BASE/'matched.json').read_text())
        for project in PROJECTS:
            _,_,docs,_,_=make_corpus(tok,project)
            mem=Memory()
            mem.commit(0,docs)
            for sample in questions(project,docs):
                spec=limits[sample['id']]
                body,ranges=matched(mem,sample['question'],spec['limit'],lambda s: tok.encode(s,add_special_tokens=False))
                self.assertLessEqual(len(body),spec['limit'])
                self.assertEqual(len(body),spec['tokens'])
                self.assertEqual(coverage(ranges,sample['evidence']),spec['matches'])
if __name__=='__main__':
    unittest.main()
