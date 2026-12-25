"""Generate predictions for the unlabeled bundle. Requires only prefix.py and a CUDA runtime."""
import gc, gzip, hashlib, json, os, sys, time
from contextlib import contextmanager
from pathlib import Path
import torch,transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from prefix import PrefixCache, check_cache

MODEL='Qwen/Qwen3-4B-Instruct-2507'
REV='cdbee75f17c01a7cc42f958dc650907174af0554'
HERE=Path(__file__).resolve().parent
SMALL=131072
BUDGET=1536
MAX_NEW=24

def frame(tok):
    template=tok.apply_chat_template([dict(role='user',content='__MARK__')],tokenize=False,
             add_generation_prompt=True,enable_thinking=False)
    before,after=template.split('__MARK__')
    enc=lambda t:tok.encode(t,add_special_tokens=False,verbose=False)
    prefix=enc(before)
    assert len(prefix)==3
    def question(q):
        return enc(f'\n\nQuestion: {q}\nRespond with ONLY the exact final answer and nothing else.'+after)
    return enc,prefix,question

@contextmanager
def split_mlps(model, size=4096):
    old=[]
    for layer in model.model.layers:
        m=layer.mlp
        old.append((m,m.forward))
        def forward(x,fn=m.forward):
            return torch.cat([fn(a) for a in x.split(size,dim=1)],dim=1)
        m.forward=forward
    try: yield
    finally:
        for m,orig in old:m.forward=orig

def greedy(model,x,stops,cache=None):
    output=[]
    for _ in range(MAX_NEW):
        result=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=result.past_key_values
        nxt=int(result.logits[0,-1,:].float().argmax().item())
        if nxt in stops:break
        output.append(nxt)
        x=x.new_tensor([[nxt]])
    return output

@torch.no_grad()
def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(3);torch.manual_seed(2026)
    raw=gzip.decompress((HERE/'inputs.json.gz').read_bytes())
    digest=hashlib.sha256(raw).hexdigest()
    if len(sys.argv)>1:assert sys.argv[1]==digest
    src=json.loads(raw);del raw
    jobs=src['prompts']
    assert len(jobs)==300 and len(src['prefixes'])==5
    assert all(set(v)=={'q','contexts'} for v in jobs.values())
    assert sum('small' in x['contexts'] for x in jobs.values())==60
    print('RUN Loading',MODEL,torch.cuda.get_device_name(),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,token=False)
    enc,prefix,question=frame(tok)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,token=False,dtype=torch.bfloat16,
                   attn_implementation='sdpa',use_safetensors=True).eval().to('cuda')
    stops=set(model.generation_config.eos_token_id)
    assert stops=={151643,151645}
    meta=dict(model=MODEL,rev=REV,torch=torch.__version__,transformers=transformers.__version__,
      device=torch.cuda.get_device_name(),dtype=str(model.dtype),capacity=model.config.max_position_embeddings,
      gpu_bytes=torch.cuda.get_device_properties(0).total_memory,input_sha256=digest,decode=MAX_NEW,stops=sorted(stops),
      cache_check=check_cache(model,model.device),runs={},full={})
    print('RUN Cache check',meta['cache_check'],flush=True)
    def save():
        tmp=HERE/'predictions.tmp'
        tmp.write_text(json.dumps(meta,separators=(',',':'),ensure_ascii=False))
        tmp.replace(HERE/'predictions.json')
    def reset():
        gc.collect();torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()
    def tensor(a):return torch.tensor([a],device='cuda')
    # Keep the timing warmup separate from recorded rows.
    greedy(model,tensor(prefix+question('Give the number 2.')),stops)
    for method in ('windows','matched','closed','small','full128'):
        group=meta['runs'][method]=dict(rows={})
        def run_one(key,context,kv=None):
            task=jobs[key]
            suffix=question(task['q'])
            n=len(context) if kv is None else kv.get_seq_length()
            if kv is None:assert n<=BUDGET
            else:assert n==SMALL+len(prefix)
            assert n+len(suffix)+MAX_NEW<model.config.max_position_embeddings
            start=tick()
            generated=greedy(model,tensor(context+suffix),stops,kv)
            if kv is not None:
                assert kv.get_seq_length()>=n+len(suffix)
                kv.crop(n)
                assert all(layer.get_seq_length()==n for layer in kv.layers)
            ms=(tick()-start)*1000
            group['rows'][key]=dict(answer=tok.decode(generated,skip_special_tokens=True),tokens=n,
                      suffix=len(suffix),new=len(generated),ms=round(ms,2))
            group['peak_bytes']=max(group.get('peak_bytes',0),torch.cuda.max_memory_allocated())
            count=len(group['rows'])
            if count%10==0 or kv is not None:save()
            if count%50==0 or (kv is not None and count%6==0):print('RUN',method,count,flush=True)
        reset()
        if method!='full128':
            for key,task in jobs.items():
                if method=='closed':context=prefix
                elif method not in task['contexts']:continue
                else:context=prefix+enc(task['contexts'][method])
                run_one(key,context)
        else:
            for name,text in src['prefixes'].items():
                reset()
                ids=prefix+enc(text)
                assert len(ids)==SMALL+3
                print('RUN Full prefill',name,len(ids),flush=True)
                start=tick()
                kv=PrefixCache(model.config)
                with split_mlps(model):
                    model(input_ids=tensor(ids),past_key_values=kv,use_cache=True,logits_to_keep=1)
                assert len(kv.layers)==36 and all(l.get_seq_length()==len(ids) for l in kv.layers)
                torch.cuda.empty_cache()
                gpu_layers=max(0,min(len(kv.layers),int((torch.cuda.mem_get_info()[0]/2**30-6)/.501)))
                kv.move_prefix(model.device,gpu_layers)
                meta['full'][name]=dict(cache_tokens=len(ids),gpu_layers=gpu_layers,cpu_layers=len(kv.layers)-gpu_layers,
                   kv_bytes=sum(t.nbytes for l in kv.layers for t in (l.keys,l.values)),prefill_s=round(tick()-start,3))
                print('RUN Full ready',name,gpu_layers,'GPU layers',flush=True)
                for key,task in jobs.items():
                    if key.startswith(name+'-') and 'small' in task['contexts']:run_one(key,[],kv)
                del kv
        assert len(group['rows'])==(60 if method in ('small','full128') else 300)
        save()
        print('RUN Complete',method,len(group['rows']),flush=True)
    print('RUN Verified row count',sum(len(g['rows']) for g in meta['runs'].values()),flush=True)
if __name__=='__main__':main()
