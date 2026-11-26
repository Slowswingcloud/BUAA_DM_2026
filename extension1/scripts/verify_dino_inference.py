"""Raw inputs versus cached development predictions for DINO and fusion."""
import io
import json
import zipfile
import numpy as np
from PIL import Image
from common import BASE,ROOT,save_json
from unified_dino_detector import UnifiedDinoDetector


def main():
    import torch
    torch.set_num_threads(2)
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    checks=[]
    for recipe in ['dino','fusion_wrn0.25']:
        detector=UnifiedDinoDetector(recipe=recipe)
        for domain in ['hazelnut','zipper']:
            part=detector.plan['domains'][domain]
            indices=[part['development_normal'][0],part['development_abnormal'][0]]
            with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as archive:
                images=[Image.open(io.BytesIO(archive.read(manifest[i]['id']))).convert('RGB') for i in indices]
            actual=detector.predict('image',images,category=domain)
            expected=np.load(detector.dino_folder/domain/f'{recipe}_development.npz')
            positions=[0,len(part['development_normal'])]
            close=bool(np.allclose(actual['anomaly_score'],expected['score'][positions],rtol=.01,atol=.02))
            agree=bool(np.array_equal(actual['is_anomaly'],expected['pvalue'][positions]<=.05))
            row={'recipe':recipe,'domain':domain,'normal_and_anomaly_train_development_samples':2,'scores_close':close,'same_decisions':agree,
                 'expected_scores':expected['score'][positions].tolist(),'raw_input_scores':actual['anomaly_score'].tolist()}
            checks.append(row);assert close and agree,row
        del detector
    save_json(BASE/'results'/'dino_inference_verification.json',{'passed':True,'checks':checks})
    print(json.dumps({'passed':True,'checks':checks}),flush=True)


if __name__=='__main__':main()
