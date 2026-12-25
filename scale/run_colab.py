"""Execute through the user's configured Colab MCP stdio bridge. No credentials in the bundle."""
from pathlib import Path
import sys,os,json,base64,hashlib,gzip,uuid,subprocess,time,tempfile
import requests
BASE=Path(__file__).resolve().parent
START=time.monotonic()
BRIDGE=Path(os.environ.get('COLAB_MCP_DIR',Path.home()/'.local/share/t3-colab-mcp'))
def log(*args):print(round(time.monotonic()-START),'s',*args,flush=True)

class MCPError(Exception):pass
def rpc(tool,args=None):
    request={'jsonrpc':'2.0','id':1,'method':'tools/call','params':dict(name=tool,arguments=args or {})}
    for attempt in range(5):
        proc=subprocess.run([str(BRIDGE/'venv/bin/python'),'-I','-u',str(BRIDGE/'bridge.py')],input=json.dumps(request)+'\n',stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        reply=json.loads(proc.stdout)
        result=reply.get('result',{})
        if 'error' in reply or result.get('isError'):
            msg=str(reply.get('error',{}))+str(result.get('content',[]))
            code=next((w for w in ('FAILED_PRECONDITION','RESOURCE_EXHAUSTED','DEADLINE_EXCEEDED','UNAVAILABLE','INVALID_ARGUMENT','PERMISSION_DENIED','NOT_FOUND','ABORTED','Caller does not have required permission','timed out','connection failed') if w in msg),'error')
            if 'precondition check failed' in msg.lower():code='FAILED_PRECONDITION'
            log(tool,code)
            if code=='error':
                import re
                if not re.search('token|connectionInfo|Bearer|secret|password|cookie',msg,re.I):
                    log('Reason',re.sub(r'https?://\S+|[^ ]+@[^ ]+|[a-zA-Z0-9_./=-]{18,}', '[redacted]',msg[:390]))
            if code=='NOT_FOUND' and tool=='delete_runtime':return {}
            if code not in ('PERMISSION_DENIED','Caller does not have required permission','DEADLINE_EXCEEDED','UNAVAILABLE','RESOURCE_EXHAUSTED','timed out','connection failed'):raise MCPError(code)
            if tool=='create_runtime' and code=='RESOURCE_EXHAUSTED':raise MCPError(code)
            time.sleep(min(12,2**attempt))
            continue
        if 'structuredContent' in result:return result['structuredContent']
        return json.loads((result.get('content') or [{}])[0].get('text','{}') or '{}')
    raise MCPError('Retry limit '+tool)

def upload(runtime,local,filename):
    # Use the runtime-specific file service returned by the official MCP for this session.
    for _ in range(3):
        connection=rpc('get_runtime',{'name':runtime})['connectionInfo']
        url=connection['url'].rstrip('/')
        assert url.startswith('https://')
        try:
            r=requests.put(url+'/api/contents/content/'+filename,timeout=60,
               headers={'X-Colab-Runtime-Proxy-Token':connection['token']},
               json={'type':'file','format':'base64','content':base64.b64encode(local).decode()},allow_redirects=False)
            if r.status_code in (200,201):return
            log('Transfer status',r.status_code)
        except requests.RequestException as e:log('Transfer failed',type(e).__name__)
        time.sleep(2)
    raise MCPError('File transfer failed')

SETUP="""from google.colab import runtime
import os,sys,time,subprocess,tempfile,threading,json,hashlib,gzip,base64
from pathlib import Path
if 'scale_work' not in globals():
    scale_work=Path(tempfile.mkdtemp(prefix='scale-'))
    expires=time.monotonic()+TIME_LIMIT
    timer=threading.Timer(TIME_LIMIT+90,runtime.unassign)
    timer.daemon=True
    timer.start()
    env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DOWNLOAD_TIMEOUT='100',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',USE_TF='0',USE_FLAX='0',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    results=scale_work/'predictions.json'
    logfile=scale_work/'run.log'
    pos=0
print('RUNTIME',subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader']).decode().strip())
"""
LAUNCH="""if 'scale_process' not in globals():
    incoming=Path('/content/INPUT_FILE')
    assert hashlib.sha256(incoming.read_bytes()).hexdigest()=='ARCHIVE_HASH'
    (scale_work/'inputs.json.gz').write_bytes(incoming.read_bytes())
    deps=scale_work/'deps'
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--quiet','--target',str(deps),'--no-deps',
         'transformers==4.57.3','huggingface-hub==0.36.2','tokenizers==0.22.2','safetensors>=0.4.5'],env=env,timeout=120,check=True)
    env['PYTHONPATH']=str(deps)+os.pathsep+env.get('PYTHONPATH','')
    remaining=int(expires-time.monotonic())
    assert remaining>0
    with logfile.open('w') as stream:
        scale_process=subprocess.Popen(['timeout','-k','4s',str(remaining)+'s',sys.executable,'-u','inference.py','PAYLOAD_HASH'],cwd=scale_work,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print('STARTED',scale_process.pid)
"""
PROGRESS="""try:
    scale_process.wait(timeout=38)
except subprocess.TimeoutExpired:
    pass
with logfile.open(errors='replace') as stream:
    stream.seek(pos)
    delta=stream.read()
    pos=stream.tell()
for line in delta.splitlines():
    if line.startswith('RUN '):print(line[:200])
if results.exists():
    raw=results.read_bytes()
    print('SHA256',hashlib.sha256(raw).hexdigest())
    print('PACKAGE',base64.b64encode(gzip.compress(raw)).decode())
if scale_process.poll() is not None:
    print('EXIT',scale_process.returncode)
    if scale_process.returncode:
        import re
        for line in logfile.read_text(errors='replace').splitlines()[-7:]:
            if not re.search('Bearer|token|credential|cookie|connectionInfo|http',line,re.I):print('ERROR',line[:200])
"""

def execute_run():
    import re
    payload=(BASE/'work/inputs.json.gz').read_bytes()
    archive_hash=hashlib.sha256(payload).hexdigest()
    digest=hashlib.sha256(gzip.decompress(payload)).hexdigest()
    assert digest==json.loads((BASE/'evidence.json').read_text())['payload_hash']
    file='qa-'+uuid.uuid4().hex+'.gz'
    launch='\n'.join(f"(scale_work/{p!r}).write_text({(BASE/p).read_text()!r})" for p in ('prefix.py','inference.py'))+'\n'+LAUNCH.replace('INPUT_FILE',file).replace('ARCHIVE_HASH',archive_hash).replace('PAYLOAD_HASH',digest)
    for source in (SETUP,launch,PROGRESS):compile(source,'remote','exec')
    if sys.argv[1:]!=['run']:
        print('Validated. Use run to start a dedicated Colab GPU session.')
        return
    if (BASE/'predictions.json').exists():raise FileExistsError('Move recorded predictions before a new paid run.')
    specs=rpc('list_runtime_specs')['runtimeSpecs']
    assert not rpc('list_runtimes').get('runtimes',[]),'An existing runtime is active'
    for kind,shape in [('A100','SHAPE_HIGHMEM'),('L4','SHAPE_STANDARD'),('H100','SHAPE_STANDARD')]:
        spec=dict(accelerator=kind,shape=shape,variant='VARIANT_GPU')
        if not any(s.get('eligible') and s['key']==spec for s in specs):continue
        try:
            log('Requesting',kind)
            r=rpc('create_runtime',{'runtime':{'runtimeSpec':spec},'requestId':str(uuid.uuid4())})
            break
        except MCPError as e:
            if str(e)!='FAILED_PRECONDITION' or rpc('list_runtimes').get('runtimes',[]):raise
    else:raise MCPError('No GPU available')
    name=r['name']
    session=name+'/sessions/qa-'+str(uuid.uuid4())
    def execute(code):
        reply=rpc('execute_code',dict(session=session,executionId=str(uuid.uuid4()),code=code))
        if reply.get('executionError'):
            e=reply['executionError']
            log('Kernel error',e.get('name','error') if isinstance(e,dict) else 'unknown')
            raise RuntimeError('Colab execution failed')
        assert not reply.get('outputTruncated')
        out=reply.get('stdout','')
        for line in out.splitlines():
            if line.startswith(('RUN','EXIT','ERROR','STARTED')):log(line[:200])
        return out
    try:
        made=rpc('create_session',dict(parent=name,sessionId=session.split('/')[-1]))
        assert made['name']==session
        secs=int(2700-(time.monotonic()-START))
        out=execute(SETUP.replace('TIME_LIMIT',str(secs)))
        assert any(x in out for x in ('A100','L4','H100'))
        upload(name,payload,file)
        log('Uploaded unlabeled inputs',len(payload))
        assert 'STARTED' in execute(launch)
        while time.monotonic()-START<2800:
            out=execute(PROGRESS)
            lines=out.splitlines()
            if 'PACKAGE ' in out:
                packed=next(l.split()[1] for l in lines if l.startswith('PACKAGE '))
                raw=gzip.decompress(base64.b64decode(packed,validate=True))
                checksum=next(l.split()[1] for l in lines if l.startswith('SHA256 '))
                assert hashlib.sha256(raw).hexdigest()==checksum
                obj=json.loads(raw)
                assert obj['input_sha256']==digest
                counts={m:len(r['rows']) for m,r in obj['runs'].items()}
                log('Saved',counts)
                tmp=BASE/'predictions.tmp'
                tmp.write_bytes(raw)
                tmp.replace(BASE/'predictions.partial')
                (BASE/'predictions.sha256').write_text(checksum+'\n')
            if 'EXIT ' in out:
                assert 'EXIT 0' in out and 'PACKAGE ' in out
                assert counts==dict(windows=300,matched=300,closed=300,small=60,full128=60)
                (BASE/'predictions.partial').replace(BASE/'predictions.json')
                log('Finished',checksum)
                break
        else:raise TimeoutError('Wall-clock limit')
    finally:
        release(name, session if 'made' in locals() else None)


def release(name, session):
    # A transient session cleanup error must never prevent runtime deletion.
    try:
        if session:
            rpc('delete_session', {'name': session})
    except MCPError:
        log('Session cleanup failed. Checking deletion of the parent runtime.')
    finally:
        rpc('delete_runtime', {'name': name, 'allowMissing': True})
        active = rpc('list_runtimes').get('runtimes', [])
        if any(item['name'] == name for item in active):
            raise MCPError('The experiment runtime is still active')
        log('Released, active runtimes', len(active))


if __name__=='__main__':execute_run()
