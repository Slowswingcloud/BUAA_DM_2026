"""Prepare a local review ZIP from an explicit source/results allowlist.

Never publishes, includes env files, raw datasets, cached features or models.
API receipts are retained so the existing shared budget survives a copy.
"""
import hashlib
import argparse
import json
import zipfile
from common import BASE,ROOT,save_json
from api_budget import total_spend


def selected_files():
    files=[ROOT/'.gitignore',BASE/'README.md',BASE/'requirements.txt']
    files+=list((BASE/'scripts').glob('*.py'))+list((BASE/'docs').glob('*.md'))
    for path in (BASE/'results').rglob('*'):
        if path.is_file() and path.suffix in ['.json','.jsonl','.npz'] and not any(part.startswith(('rebuilt_','images_dino_crossfit448_seed2026_delivery_check')) for part in path.relative_to(BASE/'results').parts):
            if path.name!='submission_package.json':files.append(path)
    files+=list((BASE/'report'/'figures').glob('*.png'))
    files+=[BASE/'report'/name for name in ['extension1-report.pdf','division-of-work.pdf']]
    files+=list((BASE/'report'/'latex').glob('*.tex'))+list((BASE/'report'/'latex'/'bib').glob('*.bib'))
    return sorted(set(p for p in files if p.is_file()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--archive-name',default='extension1-review-package.zip')
    args=parser.parse_args()
    if '/' in args.archive_name or '\\' in args.archive_name or not args.archive_name.endswith('.zip'):
        raise ValueError('Use a ZIP basename in the existing deliverables directory')
    from api_credentials import load_deepseek_key
    try:key=load_deepseek_key().encode('utf-8')
    except (RuntimeError,FileNotFoundError):key=None
    files=selected_files();destination=BASE/'deliverables'/args.archive_name
    destination.parent.mkdir(parents=True,exist_ok=True)
    manifest=[]
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files:
            relative=path.relative_to(ROOT).as_posix()
            if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):raise RuntimeError('Package entry leaves project root: '+relative)
            if path.name.endswith('.env') or path.suffix in ['.joblib','.pth','.safetensors','.npy']:raise RuntimeError('Non-source file selected: '+relative)
            data=path.read_bytes()
            if key and key in data:raise RuntimeError('Credential value found; do not package '+relative)
            archive.writestr(relative,data)
            manifest.append({'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    with zipfile.ZipFile(destination) as archive:
        bad=archive.testzip()
        if bad:raise RuntimeError('ZIP CRC check failed: '+bad)
        assert len(archive.namelist())==len(manifest)
    report={'archive':str(destination),'bytes':destination.stat().st_size,'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
            'files':manifest,'credential_value_scan_available':key is not None,'credential_value_findings':0,
            'raw_data_weights_models_env_and_feature_arrays_included':False,'zip_crc_verified':True,
            'frozen_training_coreset_location_indices_included':True,
            'api_budget_receipts_retained':True,'recorded_shared_cost_upper_usd':total_spend(),
            'external_publication':'none; local review package only','division_status':'named proposal: Wu Benzhao, Zhang Xutao, Zhu Xujin; student IDs and actual contributions still to confirm'}
    save_json(BASE/'results'/'submission_package.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='files'}),flush=True)


if __name__=='__main__':main()
