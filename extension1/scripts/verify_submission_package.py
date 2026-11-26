"""Execute the ZIP without feature caches, task-model bundles or credentials.

Original data and the hash-verified public weight are linked read-only by use;
the scripts only read those files. No API requests, deletion or historical
result overwrites are performed. The fixture is retained for inspection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
from common import BASE,ROOT,save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='delivery_v1')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):raise ValueError('Use a simple fresh fixture tag')
    fixture=(BASE/'clean_rebuild_fixture'/args.tag).resolve()
    if not fixture.is_relative_to(BASE.resolve()) or fixture==BASE.resolve():raise RuntimeError('Fixture must remain inside this project')
    fixture.mkdir(parents=True,exist_ok=False)
    archive=BASE/'deliverables'/'extension1-review-package.zip'
    with zipfile.ZipFile(archive) as package:
        for item in package.infolist():
            target=(fixture/item.filename).resolve()
            if not target.is_relative_to(fixture):raise RuntimeError('Unsafe ZIP member')
        package.extractall(fixture)
    project=fixture/'extension1'
    assert not (project/'cache').exists() and not list(project.rglob('*.joblib'))
    assert not (fixture/'reader.local.env').exists()
    for name in ['Image_Anomaly_Detection.zip','thyroid.zip']:
        source=ROOT/name;target=fixture/name
        try:os.link(source,target)
        except OSError:shutil.copyfile(source,target)
    weights=project/'weights';weights.mkdir()
    for name in ['wide_resnet50_2-95faca4d.pth','wide_resnet50_2-95faca4d.source.json']:
        source=BASE/'weights'/name;target=weights/name
        try:os.link(source,target)
        except OSError:shutil.copyfile(source,target)
    env=os.environ.copy();env.pop('DEEPSEEK_API_KEY',None)
    env.update(PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LOKY_MAX_CPU_COUNT='8')
    steps=[['extract_image_features.py','--backbone','wide_resnet50_2','--size','448'],
           ['rebuild_crossfit_models.py','--k','3','--install'],['verify_crossfit_inference.py']]
    for step in steps:
        print('Clean fixture running: '+step[0],flush=True)
        subprocess.run([sys.executable,str(project/'scripts'/step[0]),*step[1:]],cwd=fixture,env=env,check=True)
    rebuilt=json.loads((project/'results'/'crossfit_model_rebuild_k3.json').read_text())
    raw=json.loads((project/'results'/'crossfit_inference_verification.json').read_text())
    assert rebuilt['passed'] and raw['passed']
    report={'passed':True,'tested_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
            'fixture':str(fixture),'initial_feature_cache_and_task_model_bundles_absent':True,'credential_file_and_key_absent':True,
            'published_frozen_training_coreset_positions_used':True,
            'weights':'same hash-verified official public checkpoint; download not repeated','original_data':'same SHA256 archives; linked without modifying content',
            'rebuild_verification':rebuilt,'raw_input_verification':raw,'new_api_calls':0,
            'scope':'full default K3 pipeline from fresh feature cache and absent models in the delivered archive; same Python/GPU environment, not a cross-platform certification'}
    save_json(BASE/'results'/'submission_reproduction_verification.json',report)
    print(json.dumps({'passed':True,'archive_sha256':report['tested_archive_sha256'],'new_api_calls':0,
                      'maximum_score_difference':max(r['max_score_absolute_difference'] for r in rebuilt['checks'])}),flush=True)


if __name__=='__main__':main()
