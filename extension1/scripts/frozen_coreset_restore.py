"""Restore frozen image bank positions, then recalibrate on the same normal IDs."""
import joblib
import numpy as np
from common import BASE,NormalCalibrator,ScoreNormalizer,digest,save_json
from patch_memory import PatchMemory
from run_crossfit import image_score,describe


def restore_images(destination,plan,locations,base=BASE):
    assert locations['plan_hash']==plan['plan_hash']
    patches=np.load(base/'cache'/'wide_resnet50_2_448_d256'/'patches.npy',mmap_mode='r')
    for domain in ['hazelnut','zipper']:
        part=plan['domains'][domain];target=destination/domain;target.mkdir(parents=True,exist_ok=True)
        dev=part['development_normal'];validation=np.array(dev+part['development_abnormal'])
        y=np.r_[np.zeros(len(dev),dtype=int),np.ones(len(part['development_abnormal']),dtype=int)]
        models=[];calibrators=[];normalizers=[];scores=[]
        for fold,entry in enumerate(locations['domains'][domain]):
            cal=np.array(part['calibration_folds'][fold]);training=set(part['core'])-set(cal)
            assert set(entry['image_indices'])<=training
            model=PatchMemory(memory_size=2048,seed=2026+fold,selection='kcenter')
            model.bank=np.asarray(patches[entry['image_indices'],entry['patch_indices']],dtype=np.float32)
            sc=image_score(model,patches,cal);sv=image_score(model,patches,validation)
            models.append(model);calibrators.append(NormalCalibrator().fit(sc));normalizers.append(ScoreNormalizer().fit(sc));scores.append(sv)
        report,predictions=describe(y,scores,calibrators,normalizers)
        joblib.dump({'models':models,'calibrators':calibrators,'normalizers':normalizers},target/'models.joblib',compress=3)
        np.savez_compressed(target/'development_predictions.npz',**predictions)
        freeze={'domain':domain,'plan_hash':plan['plan_hash'],'development':report,'test_used_for_selection':False,
                'restoration':'frozen training coreset positions; no new greedy selection'}
        freeze['freeze_hash']=digest(freeze);save_json(target/'freeze.json',freeze)
