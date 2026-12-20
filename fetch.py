"""Fetch DriveRender's two checkpoints from HF in ranges and verify the LFS digests."""
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent
items = [item for item in json.loads((root/'assets/tree.json').read_text()) if item['path'] in
         ('1.3b_2step.safetensors', '1.3b_4step.safetensors')]
cache = root / 'tmp' / 'ranges'
block = 32 * 1024**2
rev = json.loads((root/'assets/repo.json').read_text())['sha']


def download(job):
    item, start = job
    name = item['path']
    n = min(block, item['size'] - start)
    prefix = root / (name + '.part')
    dest = cache / f'{name}.{start}'
    if (root/name).exists() or (prefix.exists() and prefix.stat().st_size >= start+n):
        return
    if dest.exists() and dest.stat().st_size == n:
        return
    url = f'https://huggingface.co/jxugl777/DriveRender/resolve/{rev}/{name}'
    for i in range(6):
        proc = subprocess.run(['curl.exe','--connect-timeout','20','--max-time','180',
                               '-fsSL','-r',f'{start}-{start+n-1}','-w','%{http_code}',
                               '-o',str(dest),url+f'?download=true&start={start}&try={i}'],
                               stdout=subprocess.PIPE)
        if proc.returncode == 0 and proc.stdout == b'206' and dest.stat().st_size == n:
            print(name, start//block, flush=True)
            return
        dest.unlink(missing_ok=True)
        time.sleep(2+i)
    raise RuntimeError(job)


def assemble(item):
    name = item['path']
    out = root/name
    target = root/(name+'.assembling')
    if not out.exists():
        with target.open('wb') as file:
            for start in range(0,item['size'],block):
                part = cache/f'{name}.{start}'
                if part.exists():
                    with part.open('rb') as src:
                        shutil.copyfileobj(src,file)
                else:
                    with (root/(name+'.part')).open('rb') as src:
                        src.seek(start)
                        file.write(src.read(min(block,item['size']-start)))
    with (out if out.exists() else target).open('rb') as file:
        if hashlib.file_digest(file,'sha256').hexdigest() != item['lfs']['oid']:
            raise ValueError(f'SHA256 mismatch for {name}')
    if not out.exists():
        target.rename(out)
    print('Verified:', name, flush=True)
    for start in range(0,item['size'],block):
        (cache/f'{name}.{start}').unlink(missing_ok=True)


if __name__ == '__main__':
    cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(14) as pool:
        jobs = [(item,start) for start in reversed(range(0,items[0]['size'],block)) for item in items]
        list(pool.map(download,jobs))
    for item in items:
        assemble(item)
