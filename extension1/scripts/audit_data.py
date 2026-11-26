"""Read-only dataset audit; no extraction of raw images is required."""
from pathlib import Path
import collections
import csv
import hashlib
import io
import json
import platform
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'extension1' / 'results'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {'python': platform.python_version(), 'archives': {}, 'images': {}, 'thyroid': {}}
    for name in ['Image_Anomaly_Detection.zip', 'thyroid.zip']:
        audit['archives'][name] = {'sha256': sha256(ROOT / name), 'bytes': (ROOT / name).stat().st_size}
    image_rows = []
    with zipfile.ZipFile(ROOT / 'Image_Anomaly_Detection.zip') as z:
        labels = json.loads(z.read('Image_Anomaly_Detection/image_anomaly_labels.json'))
        for name in sorted(z.namelist()):
            if not name.endswith('.png') or name.startswith('__MACOSX/'):
                continue
            parts = name.split('/')
            category, split = parts[1:3]
            label = int(parts[3] == 'bad') if split == 'train' else int(labels['/'.join(parts[1:])]['label'] == 'bad')
            image_rows.append({'id': name, 'domain': category, 'split': split, 'label': label,
                               'sha256': hashlib.sha256(z.read(name)).hexdigest()})
    counts = collections.Counter((r['domain'], r['split'], r['label']) for r in image_rows)
    audit['images']['counts'] = [{'domain': d, 'split': s, 'label': y, 'n': n} for (d, s, y), n in sorted(counts.items())]
    hashes = collections.defaultdict(list)
    for row in image_rows:
        hashes[row['sha256']].append(row['id'])
    audit['images']['duplicate_groups'] = [v for v in hashes.values() if len(v) > 1]
    (OUT / 'image_manifest.json').write_text(json.dumps(image_rows, ensure_ascii=False, indent=2), encoding='utf-8')
    with zipfile.ZipFile(ROOT / 'thyroid.zip') as z:
        rows_by_split = {}
        for split in ['train', 'test']:
            rows = list(csv.DictReader(io.StringIO(z.read(f'thyroid/{split}-set.csv').decode('utf-8-sig'))))
            rows_by_split[split] = [tuple(float(r[f'feature_{i}']) for i in range(1, 7)) for r in rows]
            audit['thyroid'][split] = {'n': len(rows), 'features': 6,
                'labels': dict(collections.Counter(r.get('label', 'normal_by_design') for r in rows)),
                'duplicate_rows': len(rows) - len(set(rows_by_split[split]))}
        audit['thyroid']['train_test_identical_feature_vectors'] = len(set(rows_by_split['train']) & set(rows_by_split['test']))
    (OUT / 'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
