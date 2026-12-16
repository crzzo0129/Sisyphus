"""Verify or fetch the public G1 inputs listed in assets.json by digest."""
import argparse, json, hashlib, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

def verify(data,meta):
    return len(data)==meta["bytes"] and hashlib.sha256(data).hexdigest()==meta['sha256']

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('target',type=Path)
    ap.add_argument('--fetch',action='store_true')
    a=ap.parse_args()
    root=a.target.expanduser().resolve()
    files=json.loads(Path(__file__).with_name('assets.json').read_text())
    def one(key):
        meta=files[key]
        p=(root/key).resolve()
        assert root in p.parents
        if p.is_file():
            if not verify(p.read_bytes(),meta):
                raise ValueError(f'Unexpected checksum at {p}. Existing files are left untouched.')
            return
        if not a.fetch:raise FileNotFoundError(p)
        url=meta['source_url']
        if not url.startswith('https://raw.githubusercontent.com/google-deepmind/'):
            raise ValueError('Unexpected origin')
        for i in range(3):
            try:
                with urlopen(url,timeout=40) as resp:
                    data=resp.read(meta['bytes']+1)
                break
            except (TimeoutError,OSError):
                if i==2:raise
                time.sleep(1+i)
        if not verify(data,meta):raise ValueError(f'Upstream content has changed: {key}')
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(data)
        print(key,len(data),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,files))
    print('Verified',len(files),'public inputs in',root)
if __name__=='__main__':main()
