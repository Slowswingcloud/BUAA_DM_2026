"""One-reference local ablation matching the API's exact normal reference image.

Registered after the initial local holdout study, before API holdout responses.
No tuning: fixed WideResNet features and fixed top-1% patch score.
"""
import json
import joblib
import numpy as np
from common import BASE, save_json, digest, record_event, metrics, NormalCalibrator
from patch_memory import PatchMemory, aggregate_patch_scores


def main():
    plan=json.loads((BASE/'results'/'deepseek_flash'/'frozen_plan.json').read_text())
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    patches=np.load(BASE/'cache'/'wide_resnet50_2_224_d256'/'patches.npy',mmap_mode='r')
    root=BASE/'results'/'one_reference_local'
    root.mkdir(parents=True,exist_ok=True)
    freeze={'api_plan_hash':plan['plan_hash'],'reference_indices':plan['image_references'],
            'top_fraction':.01,'backbone':'wide_resnet50_2','image_size':224,
            'normal_reference_count_per_category':1,'tuning':'none; fixed previously declared aggregation',
            'scope':'follow-up after initial local holdout observation; frozen before API holdout',
            'api_holdout_predictions_seen':False}
    freeze['freeze_hash']=digest(freeze)
    save_json(root/'freeze.json',freeze)
    record_event('one_reference_local_ablation_registered',**freeze)
    result={}
    for domain in ['hazelnut','zipper']:
        split=json.loads((BASE/'results'/'images_wide_resnet50_2_224_seed2026'/domain/'split.json').read_text())
        reference=plan['image_references'][domain]
        memory=PatchMemory(memory_size=2048,seed=2026,selection='random').fit(np.asarray(patches[[reference]]))
        cal=aggregate_patch_scores(memory.patch_distances(np.asarray(patches[split['calibration']])),.01)
        c=NormalCalibrator().fit(cal)
        idx=np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='test'])
        y=np.array([manifest[i]['label'] for i in idx])
        s=aggregate_patch_scores(memory.patch_distances(np.asarray(patches[idx])),.01)
        result[domain]=metrics(y,s,c.p_values(s))
        np.savez_compressed(root/f'{domain}_predictions.npz',indices=idx,y=y,score=s,pvalue=c.p_values(s))
        joblib.dump({'memory':memory,'calibrator':c,'top_fraction':.01},root/f'{domain}_model.joblib',compress=3)
    save_json(root/'holdout_results.json',{'freeze_hash':freeze['freeze_hash'],'domains':result})
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
