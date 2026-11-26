"""Download an explicit allowlist of official pretrained weights into this project."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

DEST = Path(__file__).resolve().parents[1] / 'weights'
SOURCES = {
    'resnet18': ('https://download.pytorch.org/models/resnet18-f37072fd.pth', 'resnet18-f37072fd.pth', 'f37072fd'),
    'wide_resnet50_2': ('https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth', 'wide_resnet50_2-95faca4d.pth', '95faca4d'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        url, filename, expected_prefix = SOURCES[model]
        path = DEST / filename
        if not path.exists():
            start = time.time()
            temp = path.with_suffix(path.suffix + '.partial')
            # Resume only if the server explicitly confirms a range response.
            offset = temp.stat().st_size if temp.exists() else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(req, timeout=180) as response:
                resume = offset > 0 and response.status == 206
                total = int(response.headers.get('Content-Length', 0)) + (offset if resume else 0)
                n = offset if resume else 0
                report = 0
                with open(temp, 'ab' if resume else 'wb') as f:
                    while True:
                        b = response.read(64 * 1024)
                        if not b:
                            break
                        f.write(b)
                        n += len(b)
                        if n - report >= 5 * 1024 * 1024:
                            print(f'{model}: {n/1e6:.1f}/{total/1e6:.1f} MB', flush=True)
                            report = n
            temp.replace(path)
            print(f'{model}: downloaded in {time.time()-start:.1f}s', flush=True)
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if not h.startswith(expected_prefix):
            raise RuntimeError(f'Weight hash verification failed: {path} {h}')
        metadata = {'model': model, 'url': url, 'filename': filename, 'sha256': h}
        path.with_suffix('.source.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
