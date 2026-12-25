"""Build source-backed, deterministic candidates. No sampled code is run."""
from collections import Counter,defaultdict
import re, ast, json, warnings
from corpus_large import WORK,BASE,LOCK,LARGE,SMALL,sha
F=(ast.FunctionDef,ast.AsyncFunctionDef)
C=(ast.ClassDef,)
def walk(node):
    for c in ast.iter_child_nodes(node):
        if isinstance(c,F+C+(ast.Lambda,)):continue
        yield c
        yield from walk(c)
def body_walk(node):
    for c in node.body:
        if isinstance(c,F+C):continue
        yield c
        yield from walk(c)
def module(path):
    return path.removeprefix('src/').removeprefix('python/').removesuffix('.py').replace('/','.').removesuffix('.__init__')
def extract(name):
    data=json.loads((WORK/f'{name}-{LARGE}.json').read_text())
    small=json.loads((WORK/f'{name}-{SMALL}.json').read_text())
    short={p:len(s.splitlines())-1 for p,s in small.items()}
    docs={p:s.splitlines() for p,s in data.items()}
    head={}; references=defaultdict(list); methods=[]; raw=[]; defs={}
    def add(kind,p,scope,q,a,anchors,why):
        if len(a)>55 or len(a)<1 or a.lower() in {'true','false','none','self','cls','0','1','-1','x','y','args','kwargs'}:return
        if re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',q,re.I):return
        if any(not (0<n<=len(docs[path])) or not docs[path][n-1].strip() for path,n in anchors):return
        if re.search(r'(?i)crypt|encrypt|password|secret|exploit|authenticat|access.token|vulnerab|malware|hmac|private.key|key.derivation|shell.command',q+' '+p+' '+a):return
        anchors=list(dict.fromkeys(anchors))
        raw.append(dict(kind=kind,path=p,scope=scope,question=q,expected=a,evidence=anchors,
                   small=all(n<=short.get(path,0) for path,n in anchors),
                   note=why))
    for p,s in data.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                tree=ast.parse(s)
        except (SyntaxError,ValueError):continue
        globals_=Counter(n.name for n in tree.body if isinstance(n,F+C))
        for item in tree.body:
            if isinstance(item,ast.ImportFrom):
                parts=module(p).split('.')
                prefix=parts[:len(parts)-item.level+int(p.endswith('/__init__.py'))] if item.level else []
                mod='.'.join(prefix+([item.module] if item.module else []))
                for imp in item.names:
                    references[p,imp.asname or imp.name].append((mod,imp.name,item.lineno))
            if not isinstance(item,F+C) or globals_[item.name]!=1:continue
            defs[module(p),item.name]=(p,item)
            if isinstance(item,C):
                unique=Counter(n.name for n in item.body if isinstance(n,F))
                for node in item.body:
                    if isinstance(node,F) and unique[node.name]==1:
                        methods.append((p,item.name+'.'+node.name,node))
            else:methods.append((p,item.name,item))
    def resolve(path,sym):
        refs=references[path,sym]
        if len(refs)!=1:return
        mod,target,line=refs[0]
        other,obj=defs.get((mod,target),(None,None))
        if other and other!=path:return other,obj,line
    doc_index=Counter()
    counts=Counter((p.split('/')[-1],scope) for p,scope,node in methods)
    for p,scope,node in methods:
        text=ast.get_docstring(node)
        if text:doc_index[text.strip().split('\n')[0]]+=1
    for p,scope,node in methods:
        loc=f"In {p.split('/')[-1]}, {scope}"
        if counts[p.split('/')[-1],scope]>1:
            loc=f'In {p}, {scope}'
        args=node.args
        pos=args.posonlyargs+args.args
        defs_here=list(zip(pos[len(pos)-len(args.defaults):],args.defaults))+list(zip(args.kwonlyargs,args.kw_defaults))
        for arg,value in defs_here:
            if not isinstance(value,ast.Constant) or type(value.value) not in (str,int,float):continue
            if value.end_lineno!=value.lineno:continue
            if type(value.value)==str:
                if not re.fullmatch('[A-Za-z0-9_./-]{2,38}',value.value):continue
                a=value.value
                hint='Give just the string without quotes.'
            else:
                a=docs[p][value.lineno-1].encode()[value.col_offset:value.end_col_offset].decode()
                if not re.fullmatch(r'[0-9_]+(?:\.[0-9]+)?(?:e-?\d+)?',a):continue
                hint='Copy the exact numeric literal as written.'
            add('default',p,scope,f'{loc} has a parameter named {arg.arg}. What is its declared default? {hint}',a,
                list(dict.fromkeys([(p,node.lineno),(p,value.lineno)])),'signature')
        text=ast.get_docstring(node)
        if text:
            first=text.strip().split('\n')[0]
            if 32<=len(first)<=124 and doc_index[first]==1 and first[-1] in '.?!' and not node.name.startswith('__') and len(node.name)>3 and node.name.lower() not in first.lower():
                doc_line=next((i for i in range(node.body[0].lineno,node.body[0].end_lineno+1) if first in docs[p][i-1]),None)
                if not doc_line:continue
                add('description',p,scope,f'Which Python function or method in {p.split("/")[-1]} has a docstring beginning "{first}"? Give its bare name without parentheses.',node.name,
                    [(p,node.lineno),(p,doc_line)],'docstring')
        branch_count=Counter(ast.unparse(c.test) for c in body_walk(node) if isinstance(c,ast.If))
        for b in body_walk(node):
            if not isinstance(b,ast.If):continue
            test=ast.unparse(b.test)
            if len(test)>78 or branch_count[test]!=1 or len(test)<3:continue
            stmt=b.body[0]
            if not isinstance(stmt,ast.Return) or not isinstance(stmt.value,ast.Call):continue
            call=stmt.value.func
            if not isinstance(call,(ast.Name,ast.Attribute)):continue
            label=getattr(call,'attr',getattr(call,'id',''))
            if len(label)<3:continue
            add('branch',p,scope,f'{loc} tests `{test}`. When that branch is taken, which outermost function or method does its first return expression call? Give the bare name.',label,[(p,b.lineno),(p,call.lineno)],'return call')
        calls=defaultdict(dict)
        for c in body_walk(node):
            if not isinstance(c,ast.Call):continue
            if isinstance(c.func,ast.Name):
                target=resolve(p,c.func.id)
                if target:
                    other,obj,line=target
                    calls[other][c.func.id]=(obj,line,c.lineno)
            elif isinstance(c.func,ast.Attribute) and isinstance(c.func.value,ast.Name):
                base=c.func.value.id
                refs=references[p,base]
                if len(refs)!=1:continue
                mod,package,line=refs[0]
                other,obj=defs.get((mod+'.'+package,c.func.attr),(None,None))
                if other and other!=p:calls[other][base+'.'+c.func.attr]=(obj,line,c.lineno)
        for other,funcs in calls.items():
            if len(funcs)!=1:continue
            symbol,(obj,line,call_line)=next(iter(funcs.items()))
            if isinstance(obj,C):
                init=[n for n in obj.body if isinstance(n,F) and n.name=='__init__']
                if len(init)!=1:continue
                target=init[0]
                desc="class"
                ask="the first positional parameter after self in its __init__ definition"
            else:
                target=obj
                desc="function"
                ask="the first positional parameter in its definition"
            args=target.args.posonlyargs+target.args.args
            if isinstance(obj,C):args=args[1:]
            if not args or len(args[0].arg)<3:continue
            q=f'{loc} calls a {desc} defined in {module(other)}. What is the name of {ask}? Return only the parameter name.'
            add('link',p,scope,q,args[0].arg,[(p,call_line),(other,target.lineno),(other,args[0].lineno)],'call -> definition')
    for (mod,key),(p,node) in defs.items():
        if not isinstance(node,C) or not node.bases or not isinstance(node.bases[0],ast.Name):continue
        target=resolve(p,node.bases[0].id)
        if not target:continue
        other,parent,line=target
        if not isinstance(parent,C) or not parent.bases:continue
        base=parent.bases[0]
        if not isinstance(base,(ast.Name,ast.Attribute)):continue
        label=base.id if isinstance(base,ast.Name) else base.attr
        if label in ('object','ABC','Module','Generic'):continue
        add('link',p,key,f'In {p.split("/")[-1]}, follow the first declared base of class {key} to its definition in {module(other)}. What is the first base listed there? Return just its bare name.',label,
            [(p,node.bases[0].lineno),(other,base.lineno)],'inheritance')
    return raw
if __name__=='__main__':
    for name in LOCK:
        raw=extract(name)
        (WORK/(name+'-pool.json')).write_text(json.dumps(raw))
        print(name,Counter((r['kind'],r['small']) for r in raw),len(set((r['path'],r['scope']) for r in raw if r['kind']=='link')),flush=True)
