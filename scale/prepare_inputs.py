"""Freeze retrieval locally. Send only unlabeled prompts to Colab."""
from corpus_large import *
from retrieval import Neighborhoods
from memory import Memory,words
from collections import Counter,defaultdict
import time, math, gzip,gc,sys
CAP=1536
BUDGET=1533

class Lines:
    """Inverted index for the published line BM25 score. Same sort and tie break."""
    def __init__(self,docs):
        self.lines=[]
        self.post=defaultdict(list)
        self.lengths=[]
        for path,doc in docs.items():
            for i,line in enumerate(doc.splitlines(),1):
                line=line.strip()
                if not line: continue
                n=len(self.lines)
                self.lines.append((path,i,line))
                c=Counter(words(line))
                self.lengths.append(sum(c.values()))
                for w,tf in c.items():self.post[w].append((n,tf))
        avg=max(1,sum(self.lengths)/len(self.lines))
        self.norm=[1.2*(.25+.75*v/avg) for v in self.lengths]
    def search(self,question,limit,count):
        scores=defaultdict(float)
        for word in sorted(set(words(question))):
            post=self.post.get(word,[])
            weight=math.log((len(self.lines)+1)/(len(post)+.5))
            for i,tf in post:
                scores[i]+=weight*2.2*tf/(tf+self.norm[i])
        rank=sorted(scores,key=lambda i:(scores[i],i),reverse=True)
        def fmt(n):
            return ''.join(self.lines[x][2]+'\n' for x in reversed(rank[:n]))
        lo,hi=0,min(256,len(rank)+1)
        while hi<=len(rank) and count(fmt(hi))<=limit:lo,hi=hi,min(hi*2,len(rank)+1)
        while hi>lo+1:
            mid=(lo+hi)//2
            if count(fmt(mid))<=limit:lo=mid
            else:hi=mid
        return fmt(lo),[(self.lines[x][0],self.lines[x][1],self.lines[x][1]) for x in reversed(rank[:lo])]

def prepare(name,samples,tok,sources):
    prompts={r['id']:{'q':r['question'],'contexts':{}} for r in samples}
    evidence={r['id']:{} for r in samples}
    meta={}
    count=lambda text:len(tok.encode(text,add_special_tokens=False,verbose=False))
    for size in (SMALL,LARGE):
        disk=json.loads((WORK/f'{name}-{size}.json').read_text())
        assert list(disk)==sources[str(size)]['paths']
        store=Memory(max_bytes=8*2**20)
        store.commit(0,disk)
        del disk
        docs=store.snapshot()[1]
        if size==SMALL:
            body=(WORK/f'{name}-small.txt').read_text()
            assert sha(body)==sources[str(size)]['sha256'] and count(body)==SMALL
        for method in (['small'] if size==SMALL else ['windows','matched']):
            t=time.perf_counter()
            index=Lines(docs) if method=='matched' else Neighborhoods(docs)
            meta[method]={'build_s':round(time.perf_counter()-t,3),'stored_bytes':store.stored_bytes}
            for r in samples:
                if size==SMALL and not r['small']:continue
                key=r['id']
                question=r['question']
                start=time.perf_counter()
                if method=='matched':
                    cap=evidence[key]['windows']['tokens']
                    text,ranges=index.search(question,cap,count)
                else:
                    cap=BUDGET
                    text,ranges=index.search(question,count,cap)
                tokens=count(text)
                dt=(time.perf_counter()-start)*1000
                assert 0<tokens<=cap
                # Only now inspect the reference lines. They play no role in ranking.
                hits=[any(path==p and lo<=i<=hi for path,lo,hi in ranges) for p,i in r['evidence']]
                prompts[key]['contexts'][method]=text
                evidence[key][method]={'tokens':tokens,'sha256':sha(text),'hits':hits,'ms':round(dt,3),'ranges':ranges}
            print(name,size,method,round(time.perf_counter()-t,1),'s',flush=True)
            del index
            gc.collect()
        del docs,store
    return prompts,evidence,meta
def build():
    tok=tokenizer()
    q=(BASE/'questions.json').read_text()
    data=json.loads(q)
    meta=json.loads((BASE/'sources.json').read_text())
    payload={'prompts':{},'prefixes':{}}
    report={'question_hash':sha(q),'index':{},'inputs':{}}
    for name in LOCK:
        selected=[r for r in data if r['project']==name]
        items,audit,timing=prepare(name,selected,tok,meta[name])
        payload['prompts'].update(items)
        payload['prefixes'][name]=(WORK/f'{name}-small.txt').read_text()
        report['index'][name]=timing
        report['inputs'].update(audit)
    assert len(report['inputs'])==300 and len([x for x in report['inputs'].values() if 'small'in x])==60
    raw=json.dumps(payload,separators=(',',':'),ensure_ascii=False)
    report['payload_hash']=sha(raw)
    (WORK/'inputs.json.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))
    (BASE/'evidence.json').write_text(json.dumps(report,separators=(',',':'))+'\n')
    print('Ready',report['payload_hash'],(WORK/'inputs.json.gz').stat().st_size)
if __name__=='__main__':build()
