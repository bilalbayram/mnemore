from corpus_large import *
import re,csv
from collections import Counter
def choose(name):
    rows=json.loads((WORK/(name+'-pool.json')).read_text())
    byanswer=Counter()
    samples=[]; subjects=set()
    used=Counter(); anchors=Counter()
    for kind,small,quota in [('link',False,12)]+[(k,s,4 if s else 12) for s in (True,False) for k in ('branch','description','default')]:
        candidates=[r for r in rows if r['kind']==kind and r['small']==small and len(r['question'])<365]
        for _ in range(quota):
            pool=[r for r in candidates if (r['path'],r['scope']) not in subjects]
            def priority(row):
                return (anchors[tuple(row['evidence'][-1])],byanswer[row['expected']],used[row['path']],
                        sha('scale-v1|'+name+'|'+row['question']))
            assert pool,(name,kind,small,len(candidates))
            row=min(pool,key=priority)
            samples.append(row)
            subjects.add((row['path'],row['scope']))
            byanswer[row['expected']]+=1
            used[row['path']]+=1
            anchors[tuple(row['evidence'][-1])]+=1
    samples.sort(key=lambda r:sha('order|'+r['question']))
    docs=json.loads((WORK/f'{name}-{LARGE}.json').read_text())
    lines={k:v.splitlines() for k,v in docs.items()}
    owner,tag,folder,rev=LOCK[name]
    for i,r in enumerate(samples,1):
        r['id']=name+'-'+str(i).zfill(2)
        r['project']=name
        r['links']=[f'https://github.com/{owner}/blob/{rev}/{p}#L{n}' for p,n in r['evidence']]
        r['line_hashes']=[sha(lines[p][n-1]) for p,n in r['evidence']]
        assert len({p for p,n in r['evidence']})==1+int(r['kind']=='link')
        assert r['expected'] in lines[r['evidence'][-1][0]][r['evidence'][-1][1]-1] or r['kind']=='description'
    assert len(samples)==len({r['question'] for r in samples})==60
    assert sum(r['small'] for r in samples)==12
    return samples
if __name__=='__main__':
    selected=[r for name in LOCK for r in choose(name)]
    assert len({r['id'] for r in selected})==len(set(r['question'] for r in selected))==300
    out=json.dumps(selected,ensure_ascii=False,indent=2)+'\n'
    path=BASE/'questions.json'
    if path.exists():assert path.read_text()==out
    else:path.write_text(out)
    print('Questions',sha(out),Counter(r['kind'] for r in selected))
    for name in LOCK:
        sample=[r for r in selected if r['project']==name]
        print(name,len(set(r['path'] for r in sample)),len(set(r['expected'] for r in sample)))
