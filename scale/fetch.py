"""Read only regular Python files within each pinned distribution tree."""
from pathlib import Path, PurePosixPath
import subprocess,tarfile,concurrent.futures,tempfile,shutil
BASE=Path(__file__).resolve().parent
LOCK={line.split()[0]:tuple(line.split()[1:]) for line in (BASE/'projects.lock').read_text().splitlines() if line.strip()}
def fetch(name):
    owner,tag,folder,sha=LOCK[name]
    dest=BASE/'repos'/name
    if (dest/'.revision').is_file():
        assert (dest/'.revision').read_text()==sha
        return
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp=Path(td)
        archive=tmp/'files.tgz'
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','3','--max-time','300','-o',str(archive),
                        f'https://codeload.github.com/{owner}/tar.gz/{sha}'],check=True)
        stage=tmp/'tree'
        count=0
        with tarfile.open(archive,'r|gz') as tar:
            for f in tar:
                if not f.isfile() or not f.name.endswith('.py'):continue
                p=PurePosixPath(f.name)
                if p.is_absolute() or '..' in p.parts:raise ValueError(f.name)
                rel=PurePosixPath(*p.parts[1:])
                if not rel.is_relative_to(folder):continue
                path=stage/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('wb') as out:
                    shutil.copyfileobj(tar.extractfile(f),out)
                count+=1
        assert count>100
        (stage/'.revision').write_text(sha)
        stage.rename(dest)
        print(name,tag,count,'Python files',flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,LOCK))
