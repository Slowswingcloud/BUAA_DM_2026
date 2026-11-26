"""Verify raw-input unified inference against the frozen cached-feature pipeline."""
import io
import argparse
import json
import zipfile
import numpy as np
import joblib
from PIL import Image
from common import BASE, ROOT, save_json
from unified_detector import UnifiedAnomalyDetector
from patch_memory import aggregate_patch_scores


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image-size',type=int,choices=[224,448],default=224)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(2)
    experiment=f'images_wide_resnet50_2_{args.image_size}_seed2026'
    detector=UnifiedAnomalyDetector(image_experiment=experiment,image_track='selected_labelled_validation')
    checks=[]
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    cache=BASE/'cache'/f'wide_resnet50_2_{args.image_size}_d256'
    for domain in ['hazelnut','zipper']:
        bundle=joblib.load(BASE/'results'/experiment/domain/'frozen_models.joblib')
        index=bundle['split']['development_normal'][0]
        with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as z:
            image=Image.open(io.BytesIO(z.read(manifest[index]['id']))).convert('RGB')
        actual=detector.predict('image',image,category=domain)
        patches=np.load(cache/'patches.npy',mmap_mode='r')[[index]]
        global_feature=np.load(cache/'global.npy',mmap_mode='r')[[index]]
        def expected(name):
            m=bundle['models'][name]
            if m['type']=='patch':
                return aggregate_patch_scores(m['memory'].patch_distances(patches),m['top_fraction'])
            if m['type']=='global':
                return m['model'].score(m['pca'].transform(global_feature))
            return m['normalizer'].transform(np.stack([expected(n) for n in m['members']],axis=1))@m['weights']
        target=expected(bundle['selected_labelled_validation'])
        # Batch-dependent FP16 encoder rounding is tolerated, decisions must agree.
        close=bool(np.allclose(actual['anomaly_score'],target,rtol=.01,atol=.02))
        p_expected=bundle['calibrators'][bundle['selected_labelled_validation']].p_values(target)
        same_decision=bool(np.array_equal(actual['is_anomaly'],p_expected<=.05))
        checks.append({'domain':domain,'source':'training development normal sample','expected_score':target.tolist(),
                       'raw_input_score':actual['anomaly_score'].tolist(),'close':close,'decision_agrees':same_decision})
        assert close and same_decision,checks[-1]
    with zipfile.ZipFile(ROOT/'thyroid.zip') as z:
        table=np.genfromtxt(io.BytesIO(z.read('thyroid/train-set.csv')),delimiter=',',skip_header=1)
    bundle=joblib.load(BASE/'results'/'tabular_round2_seed2026'/'frozen_model.joblib')
    indices=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())['development'][:3]
    actual=detector.predict('tabular',table[indices])
    expected=bundle['normalizer'].transform(np.stack([m.score(table[indices]) for m in bundle['models'].values()],axis=1)).mean(axis=1)
    close=bool(np.allclose(actual['anomaly_score'],expected,rtol=1e-10,atol=1e-10))
    assert close
    checks.append({'domain':'thyroid','source':'three training development normal samples','close':close})
    filename='unified_inference_verification.json' if args.image_size==224 else f'unified_inference_verification_{args.image_size}.json'
    save_json(BASE/'results'/filename,{'passed':True,'image_size':args.image_size,'checks':checks})
    print(json.dumps({'passed':True,'checks':checks}),flush=True)


if __name__=='__main__':
    main()
