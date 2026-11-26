"""Publish learned coreset vector locations, without feature vectors or pixels.

Greedy GPU selection can amplify tiny encoder rounding changes. Frozen training
image/patch positions restore the selected model rather than reselecting it.
"""
import argparse
import json
import joblib
import numpy as np
from common import BASE,digest,save_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--k',type=int,choices=[2,3,5],default=3)
    args=parser.parse_args();folder=BASE/'results'/f'crossfit_wrn448_k{args.k}_seed2026'
    plan=json.loads((folder/'plan.json').read_text());patches=np.load(BASE/'cache'/'wide_resnet50_2_448_d256'/'patches.npy',mmap_mode='r')
    result={}
    for domain in ['hazelnut','zipper']:
        part=plan['domains'][domain];core=np.array(part['core']);bundle=joblib.load(folder/domain/'models.joblib')
        result[domain]=[]
        for fold,cal in enumerate(part['calibration_folds']):
            training=core[~np.isin(core,cal)];n_patch=patches.shape[1]
            indices=np.random.default_rng(2026+fold).choice(len(training)*n_patch,min(20000,len(training)*n_patch),replace=False)
            candidates=np.asarray(patches[training[indices//n_patch],indices%n_patch])
            lookup={row.tobytes():int(index) for row,index in zip(candidates,indices)}
            bank=np.asarray(bundle['models'][fold].bank,dtype=np.float16)
            selected=np.array([lookup[row.tobytes()] for row in bank])
            image_indices=training[selected//n_patch];patch_indices=selected%n_patch
            restored=np.asarray(patches[image_indices,patch_indices],dtype=np.float32)
            assert np.array_equal(restored,bundle['models'][fold].bank)
            result[domain].append({'image_indices':image_indices.tolist(),'patch_indices':patch_indices.tolist(),
                                   'original_bank_digest':digest(restored.tolist())})
    save_json(BASE/'results'/f'crossfit_memory_indices_k{args.k}.json',{'plan_hash':plan['plan_hash'],'domains':result,
       'purpose':'restore frozen learned coreset positions; selected on training normals only; no pixels or feature vectors included',
       'exported_from':'original fitted banks, exactly matched to their original seeded training candidate rows'})
    print(json.dumps({'k':args.k,'exported_banks':2*args.k,'all_original_banks_exactly_restored':True}),flush=True)


if __name__=='__main__':main()
