"""Fixed source prefixes, shared by the two retrieval sizes. Never import the sample."""
from fetch import BASE,LOCK
import os, hashlib, json
from pathlib import Path
from transformers import AutoTokenizer
SMALL=131072
LARGE=1048576
MODEL='Qwen/Qwen3-4B-Instruct-2507'
REV='cdbee75f17c01a7cc42f958dc650907174af0554'
FROZEN='d451ced04689e34d2cd84fa63d6387ecfdc56cfb'
WORK=BASE/'work'
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
def tokenizer():
    tokpath=Path(os.environ.get('QWEN_TOKENIZER',BASE.parent.parent/'real128'/MODEL.split('/')[1]))
    if tokpath.exists():return AutoTokenizer.from_pretrained(tokpath,local_files_only=True)
    return AutoTokenizer.from_pretrained(MODEL,revision=REV,token=False)
def source(tok,name):
    root=BASE/'repos'/name
    owner,tag,folder,commit=LOCK[name]
    assert (root/'.revision').read_text()==commit
    files=sorted((p.relative_to(root).as_posix() for p in (root/folder).rglob('*.py')
            if not {'test','tests','testing','testdata','benchmarks','examples','third_party','vendored','_vendor'} & set(p.parts)
            and not p.name.startswith(('test_','conftest.')) and not p.name.endswith(('_test.py','_test_util.py','_test_base.py'))),key=sha)
    docs={}; known=set(); parts=[]; starts=[]; charpos=0;ntoks=0
    for path in files:
        try: body=(root/path).read_text(encoding='utf-8')
        except UnicodeDecodeError:continue
        if not body.strip() or sha(body) in known:continue
        # Do not include chat control tokens in source code.
        if any(s in body for s in tok.all_special_tokens):continue
        known.add(sha(body))
        label=f'\n# File: {path}\n'
        starts.append((charpos+len(label),path,len(body)))
        parts.extend((label,body))
        charpos+=len(label)+len(body)
        ntoks+=len(tok.encode(label+body,add_special_tokens=False,verbose=False))
        if ntoks>LARGE+2000:break
    text=''.join(parts)
    ids=tok.encode(text,add_special_tokens=False,verbose=False)
    assert len(ids)>=LARGE,(name,len(ids))
    result={}
    for size in (SMALL,LARGE):
        trimmed=tok.decode(ids[:size],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert text.startswith(trimmed) and tok.encode(trimmed,add_special_tokens=False,verbose=False)==ids[:size],name
        docs={p:trimmed[pos:pos+n] for pos,p,n in starts if pos<len(trimmed)}
        result[str(size)]=dict(sha256=sha(trimmed),files=len(docs),bytes=len(trimmed.encode()),tokens=size,
          paths=list(docs),partial=[p for pos,p,n in starts if pos<len(trimmed)<pos+n])
        (WORK/f'{name}-{size}.json').write_text(json.dumps(docs,ensure_ascii=False,separators=(',',':')))
        if size==SMALL:
            (WORK/f'{name}-small.txt').write_text(trimmed)
        print(name,size,len(docs),len(trimmed.encode()),result[str(size)]['partial'],flush=True)
    return result
if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    tok=tokenizer()
    data={name:source(tok,name) for name in LOCK}
    (BASE/'sources.json').write_text(json.dumps(data,indent=2)+'\n')
