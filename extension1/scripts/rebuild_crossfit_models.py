"""Restore ignored fitted models from published frozen plans, then verify scores.

Only verified ignored model files may be installed. Historical plans, splits,
freeze hashes, labels, metrics and prediction files are never overwritten.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from common import BASE,ROOT,digest,save_json
from cache_provenance import assert_cache_compatible
from run_crossfit import fit,evaluate


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda:handle.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--k',type=int,choices=[2,3,5],default=3)
    parser.add_argument('--install',action='store_true',help='Install verified ignored model files in the historical inference folders')
    args=parser.parse_args()
    source=BASE/'results'/f'crossfit_wrn448_k{args.k}_seed2026'
    destination=BASE/'results'/f'rebuilt_crossfit_k{args.k}_frozen'
    value=json.loads((source/'plan.json').read_text())
    implementation=digest({p.name:p.read_text(encoding='utf-8') for p in [BASE/'scripts'/'run_crossfit.py',BASE/'scripts'/'patch_memory.py',BASE/'scripts'/'detectors.py',BASE/'scripts'/'common.py']})
    if implementation!=value['implementation_hash']:raise RuntimeError('Training implementation differs from frozen code; reproduce in a separately registered study')
    audit=json.loads((BASE/'results'/'data_audit.json').read_text(encoding='utf-8'))
    for name in ['Image_Anomaly_Detection.zip','thyroid.zip']:
        if file_hash(ROOT/name)!=audit['archives'][name]['sha256']:raise RuntimeError('Original data archive changed: '+name)
    metadata=json.loads((BASE/'cache'/'wide_resnet50_2_448_d256'/'metadata.json').read_text())
    assert_cache_compatible(value['image_cache_metadata_digest'],metadata)
    protected=[p for p in source.rglob('*') if p.is_file() and p.suffix in ['.json','.npz']]
    before={str(p):file_hash(p) for p in protected}
    coreset_path=BASE/'results'/f'crossfit_memory_indices_k{args.k}.json'
    if coreset_path.exists():
        from frozen_coreset_restore import restore_images
        restore_images(destination,value,json.loads(coreset_path.read_text()),base=BASE)
    fit(destination,value)
    evaluate(destination,value)
    checks=[]
    for domain in value['domains']:
        for stage in ['development','holdout']:
            expected=np.load(source/domain/(stage+'_predictions.npz'))
            actual=np.load(destination/domain/(stage+'_predictions.npz'))
            assert np.array_equal(expected['y'],actual['y'])
            close=bool(np.allclose(expected['score'],actual['score'],rtol=.01,atol=.02))
            same=bool(np.array_equal(expected['pvalue']<=.05,actual['pvalue']<=.05))
            row={'domain':domain,'stage':stage,'n':len(expected['y']),'scores_close':close,'same_decisions':same,'max_score_absolute_difference':float(np.max(np.abs(expected['score']-actual['score'])))}
            checks.append(row)
            if not close or not same:raise RuntimeError('Rebuilt model differs from published '+stage+' predictions: '+domain)
    if args.install:
        for domain in value['domains']:
            shutil.copyfile(destination/domain/'models.joblib',source/domain/'models.joblib')
    unchanged=all(file_hash(Path(p))==sha for p,sha in before.items());assert unchanged
    report={'passed':True,'k':args.k,'installed':args.install,'historical_results_unchanged':unchanged,
            'checks':checks,'plan_hash':value['plan_hash'],'input_metadata_full_digest':digest(metadata),
            'frozen_training_coreset_positions_used':coreset_path.exists()}
    save_json(BASE/'results'/f'crossfit_model_rebuild_k{args.k}.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
