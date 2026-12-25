from corpus_large import *
from prepare_inputs import Lines
from memory import Memory
from prefix import check_cache
import json, gzip, hashlib, torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from inference import frame, greedy, split_mlps,PrefixCache
from collections import Counter
def test():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    model=Qwen3ForCausalLM(Qwen3Config(hidden_size=32,intermediate_size=48,vocab_size=256,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,num_hidden_layers=2,max_position_embeddings=2048,
        attn_implementation='sdpa')).eval()
    with torch.no_grad():
        assert check_cache(model,torch.device('cpu'))
        x=torch.arange(64).view(1,-1)
        out=greedy(model,x,{255})
        kv=PrefixCache(model.config)
        with split_mlps(model,7):
            model(input_ids=x[:,:40],past_key_values=kv,use_cache=True,logits_to_keep=1)
        assert greedy(model,x[:,40:],{255},kv)==out
        kv.crop(40)
        assert greedy(model,x[:,40:],{255},kv)==out
    tok=tokenizer()
    enc,prefix,suffix=frame(tok)
    evidence=json.loads((BASE/'evidence.json').read_text())
    questions=json.loads((BASE/'questions.json').read_text())
    raw=gzip.decompress((WORK/'inputs.json.gz').read_bytes())
    assert evidence['payload_hash']==hashlib.sha256(raw).hexdigest()
    assert evidence['question_hash']==sha((BASE/'questions.json').read_text())
    payload=json.loads(raw)
    assert len(payload['prompts'])==300 and len(prefix)==3
    for name in LOCK:
        small=json.loads((WORK/f'{name}-{SMALL}.json').read_text())
        docs=json.loads((WORK/f'{name}-{LARGE}.json').read_text())
        assert len(enc(payload['prefixes'][name]))==SMALL
        group=[r for r in questions if r['project']==name]
        assert len(group)==60
        for r in group:
            p=payload['prompts'][r['id']]
            assert p['q']==r['question'] and set(p)=={'q','contexts'}
            assert r['expected'] and len(enc(r['expected']))<24
            for (path,line),digest in zip(r['evidence'],r['line_hashes'],strict=True):
                assert sha(docs[path].splitlines()[line-1])==digest
                if r['small']:assert sha(small[path].splitlines()[line-1])==digest
            methods=evidence['inputs'][r['id']]
            assert set(methods)==set(p['contexts'])
            assert methods['matched']['tokens']<=methods['windows']['tokens']<=1533
            for method,v in methods.items():
                text=p['contexts'][method]
                ids=enc(text)
                assert sha(text)==v['sha256'] and len(ids)==v['tokens']<=1533
                assert not set(tok.all_special_ids).intersection(ids)
                for (path,line),hit in zip(r['evidence'],v['hits'],strict=True):
                    assert any(k==path and a<=line<=z for k,a,z in v['ranges'])==hit
                    if hit:assert docs[path].splitlines()[line-1].strip() in text
        store=Memory()
        store.commit(0,small)
        index=Lines(small)
        for r in [s for s in group if s['small']][:2]:
            count=lambda s:len(enc(s))
            full=store.search(r['question'],len,2**20,top_k=100000)
            body,refs=index.search(r['question'],1300,count)
            assert full.text.endswith(body) and [(p,n) for p,n,_ in refs]==list(full.sources[-len(refs):])
        print(name,'verified',len(group),'questions',flush=True)
    print('All checks passed',flush=True)
if __name__=='__main__':test()
