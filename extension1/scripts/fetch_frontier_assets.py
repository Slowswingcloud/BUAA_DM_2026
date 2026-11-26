"""Fetch a pinned official AnomalyVFM-CLIP checkpoint and minimal source files.

Downloads only; does not import or run third-party source. All paths remain under
extension1. Large checkpoints are streamed, resumed and checked against HF LFS SHA.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

BASE = Path(__file__).resolve().parents[1]
HEADERS = {'User-Agent': 'course-anomaly-research/1.0'}
CODE_TREE = '4da96b493a0b12e4e380fa5bf6573c126342855c'
MODEL_REVISION = '557839ccb972b5d4fc7982ef6d9e129b1d1e6913'


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return json.load(r)


def stream(url, path, expected_sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        h = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hash_file(path)
        if expected_sha is None or h == expected_sha:
            return h
        raise RuntimeError(f'Existing file has wrong hash: {path}')
    tmp = path.with_suffix(path.suffix+'.partial')
    offset = tmp.stat().st_size if tmp.exists() else 0
    headers = {**HEADERS, **({'Range':f'bytes={offset}-'} if offset else {})}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
        resume = offset > 0 and r.status == 206
        n = offset if resume else 0
        total = n + int(r.headers.get('Content-Length',0))
        report = n
        with tmp.open('ab' if resume else 'wb') as f:
            while True:
                block = r.read(256*1024)
                if not block:
                    break
                f.write(block)
                n += len(block)
                if n-report >= 25*1024*1024:
                    print(f'{path.name}: {n/1e6:.1f}/{total/1e6:.1f} MB',flush=True)
                    report = n
    h = hash_file(tmp)
    if expected_sha and h != expected_sha:
        raise RuntimeError(f'SHA256 mismatch for {path}: {h} expected {expected_sha}')
    tmp.replace(path)
    return h


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    repo = 'MaticFuc/AnomalyVFM'
    tree = get_json(f'https://api.github.com/repos/{repo}/git/trees/{CODE_TREE}?recursive=1')
    commit = tree['sha']
    destination = BASE/'third_party'/'AnomalyVFM'
    sources = []
    for item in tree['tree']:
        name = item['path']
        allowed = name == 'decoder.py' or (name.startswith('peft_local/') and name.endswith('.py')) or name.upper().startswith('LICENSE')
        if not allowed or item['type'] != 'blob':
            continue
        target = (destination/name).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError('Unsafe source path')
        url = f'https://raw.githubusercontent.com/{repo}/{commit}/{name}'
        sha = stream(url,target)
        sources.append({'path':name,'url':url,'sha256':sha})
        print('source',name,flush=True)
    (destination/'source_manifest.json').write_text(json.dumps({'repository':repo,'git_tree':commit,'files':sources},indent=2),encoding='utf-8')
    model_id = 'MaticFuc/anomalyvfm_clip'
    meta = get_json(f'https://huggingface.co/api/models/{model_id}/revision/{MODEL_REVISION}?blobs=true')
    revision = meta['sha']
    if revision != MODEL_REVISION:
        raise RuntimeError('Unexpected model revision; do not silently change the evaluated checkpoint')
    folder = BASE/'weights'/'anomalyvfm_clip'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'hub_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    model_sources = []
    # Download and expose small config before starting the large checkpoint.
    for name in ['config.json','model.safetensors']:
        entry = next(v for v in meta['siblings'] if v['rfilename']==name)
        expected = entry.get('lfs',{}).get('sha256')
        if name.endswith('.safetensors') and not expected:
            raise ValueError('No authoritative LFS SHA256 found for checkpoint')
        url = f'https://huggingface.co/{model_id}/resolve/{revision}/{name}'
        sha = stream(url,folder/name,expected)
        model_sources.append({'path':name,'url':url,'sha256':sha})
        print('model_asset',json.dumps(model_sources[-1]),flush=True)
    (folder/'source_manifest.json').write_text(json.dumps({'model_id':model_id,'revision':revision,'files':model_sources},indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
