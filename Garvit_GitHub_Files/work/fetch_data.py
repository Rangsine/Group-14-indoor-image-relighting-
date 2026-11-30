"""Fetch only required MIT files with HTTP ranges, without a full dataset download."""
import argparse, concurrent.futures, io, json, pathlib, struct, zipfile, zlib
import requests

class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = requests.get(url, headers={'Range':'bytes=-65536'}, timeout=45)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError('Server must support HTTP range requests')
        self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.tail, self.tail_start = r.content, self.size-len(r.content)
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, n, whence=0):
        self.pos = n if whence==0 else self.pos+n if whence==1 else self.size+n
        return self.pos
    def read(self, n=-1):
        n = min(self.size-self.pos, n if n >= 0 else self.size-self.pos)
        if n <= 0: return b''
        if self.pos >= self.tail_start:
            b = self.tail[self.pos-self.tail_start:self.pos-self.tail_start+n]
        else:
            r=requests.get(self.url,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}'},timeout=45)
            r.raise_for_status()
            if r.status_code != 206: raise RuntimeError('Range response required')
            b=r.content
        self.pos += len(b)
        return b

def fetch_member(url, info, out):
    dst=out/info.filename
    if dst.is_file() and dst.stat().st_size==info.file_size: return info.filename
    # Local and central extra fields can differ. Fetch a small safety margin.
    last=info.header_offset+30+len(info.filename.encode())+info.compress_size+4096
    r=requests.get(url,headers={'Range':f'bytes={info.header_offset}-{last}'},timeout=60)
    r.raise_for_status()
    if r.status_code != 206: raise RuntimeError('Range response required')
    b=r.content
    if b[:4]!=b'PK\x03\x04': raise ValueError('Invalid local ZIP header')
    fn,ex=struct.unpack_from('<HH',b,26)
    start=30+fn+ex
    raw=b[start:start+info.compress_size]
    data=zlib.decompress(raw,-15) if info.compress_type==8 else raw
    if len(data)!=info.file_size or zlib.crc32(data)&0xffffffff != info.CRC:
        raise ValueError('ZIP size / CRC mismatch: '+info.filename)
    dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(data)
    return info.filename

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='work/data/mit');ap.add_argument('--limit',type=int,default=30)
    ap.add_argument('--train-scenes',type=int,default=0);a=ap.parse_args()
    out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
    url='https://data.csail.mit.edu/multilum/multi_illumination_test_mip2_jpg.zip'
    with zipfile.ZipFile(RangeReader(url)) as z: infos=z.infolist()
    scenes=sorted({pathlib.PurePosixPath(i.filename).parent.name for i in infos if i.filename.endswith('/dir_0_mip2.jpg')})[:a.limit]
    selected=[i for i in infos if pathlib.PurePosixPath(i.filename).parent.name in scenes and pathlib.PurePosixPath(i.filename).name in ['dir_0_mip2.jpg','dir_17_mip2.jpg','meta.json']]
    print('Test archive scenes:',len(scenes),'required files:',len(selected),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for name in pool.map(lambda i:fetch_member(url,i,out),selected):print(name,flush=True)
    if a.train_scenes:
        src=json.loads(pathlib.Path('work/multi_illumination/scenes.json').read_text())
        train=sorted(s['name'] for s in src if not s['name'].startswith('everett'))[:a.train_scenes]
        for scene in train:
            u=f'https://data.csail.mit.edu/multilum/{scene}/{scene}_mip2_jpg.zip'
            with zipfile.ZipFile(RangeReader(u)) as z: ii=z.infolist()
            needed=[i for i in ii if pathlib.PurePosixPath(i.filename).name in ['dir_0_mip2.jpg','dir_17_mip2.jpg','meta.json']]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for name in pool.map(lambda i:fetch_member(u,i,out),needed):print('train:',name,flush=True)
    manifest={'source':url,'test_scenes':scenes,'lighting_input':0,'lighting_target':17,'files':len(selected)}
    (out/'download_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
