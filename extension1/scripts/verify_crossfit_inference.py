"""Check raw-input cross-fit inference against saved reserved-development scores."""
import io
import json
import zipfile
import numpy as np
from PIL import Image
from common import BASE,ROOT,save_json
from run_tabular import read_train
from unified_crossfit_detector import UnifiedCrossfitDetector


def main():
    import torch
    torch.set_num_threads(2)
    detector=UnifiedCrossfitDetector()
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    checks=[]
    for domain in ['hazelnut','zipper','thyroid_knn']:
        part=detector.plan['domains'][domain]
        expected=np.load(detector.folder/domain/'development_predictions.npz')
        if domain=='thyroid_knn':
            actual=detector.predict('tabular',read_train()[part['development_normal'][:3]])
            n=3
        else:
            with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as archive:
                data=archive.read(manifest[part['development_normal'][0]]['id'])
            actual=detector.predict('image',Image.open(io.BytesIO(data)).convert('RGB'),category=domain)
            n=1
        close=bool(np.allclose(actual['anomaly_score'],expected['score'][:n],rtol=.01,atol=.02))
        decisions=bool(np.array_equal(actual['is_anomaly'],expected['pvalue'][:n]<=.05))
        checks.append({'domain':domain,'close':close,'same_decisions':decisions,
                       'expected_score':expected['score'][:n].tolist(),'raw_input_score':actual['anomaly_score'].tolist(),
                       'expected_pvalue':expected['pvalue'][:n].tolist(),'raw_input_pvalue':actual['normal_tail_pvalue'].tolist()})
        assert close and decisions,checks[-1]
    save_json(BASE/'results'/'crossfit_inference_verification.json',{'passed':True,'checks':checks})
    print(json.dumps({'passed':True,'checks':checks}),flush=True)


if __name__=='__main__':
    main()
