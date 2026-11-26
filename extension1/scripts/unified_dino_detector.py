"""Raw-input access to the registered DINO/WRN ablations.

Default uses the development-selected recipe. Explicit recipes are exploratory
alternatives; the best official-test recipe is never chosen automatically.
"""
import io
import json
import re
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from common import BASE,digest
from cache_provenance import assert_cache_compatible
from patch_memory import aggregate_patch_scores
from run_dino_crossfit import CANDIDATES,combine_features
from unified_crossfit_detector import UnifiedCrossfitDetector


class UnifiedDinoDetector(UnifiedCrossfitDetector):
    def __init__(self,recipe='development',experiment='images_dino_crossfit448_seed2026'):
        super().__init__(k=3,table_expert='knn')
        if not re.fullmatch(r'images_dino_crossfit448_seed2026(?:_[A-Za-z0-9_-]+)?',experiment):raise ValueError('Unknown experiment name')
        self.dino_folder=BASE/'results'/experiment
        frozen=json.loads((self.dino_folder/'freeze.json').read_text())
        self.dino_plan=json.loads((self.dino_folder/'plan.json').read_text())
        assert frozen['plan_hash']==self.dino_plan['plan_hash']
        assert self.dino_plan['source_plan_hash']==self.plan['plan_hash']
        self.recipe=frozen['selected'] if recipe=='development' else recipe
        if self.recipe not in CANDIDATES:raise ValueError('Unknown registered image recipe')
        meta=json.loads((BASE/'cache'/'dinov2_small_448_d384'/'metadata.json').read_text())
        assert_cache_compatible(self.dino_plan['dino_metadata_digest'],meta)
        self.dino_bundles={};self.dino_encoder=None

    def _dino_features(self,images):
        import os
        os.environ['USE_TF']='0'
        import torch
        from torchvision import transforms
        from transformers import Dinov2Model
        from extract_dinov2 import encode
        device='cuda' if torch.cuda.is_available() else 'cpu'
        if self.dino_encoder is None:
            self.dino_encoder=Dinov2Model.from_pretrained(str(BASE/'weights'/'dinov2_small'),local_files_only=True,use_safetensors=True).eval().to(device)
        if isinstance(images,(Image.Image,str,Path)):images=[images]
        pil=[Image.open(v).convert('RGB') if isinstance(v,(str,Path)) else v.convert('RGB') for v in images]
        transform=transforms.Compose([transforms.Resize((448,448)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        batch=torch.stack([transform(im) for im in pil]).to(device)
        with torch.inference_mode(),torch.autocast(device_type=device,enabled=device=='cuda'):
            patches,_=encode(self.dino_encoder,batch)
        return patches.float().cpu().numpy().astype(np.float16)

    def _image(self,images,category):
        if self.recipe=='wrn_baseline':return super()._image(images,category)
        if category not in self.dino_bundles:
            b=joblib.load(self.dino_folder/category/'models.joblib')
            assert b['plan_hash']==self.dino_plan['plan_hash'];self.dino_bundles[category]=b
        dino=self._dino_features(images)
        if self.recipe!='dino':
            wrn,_=self._encode_images(images,self.meta)
            original=self._bundle(category)
        folds=self.dino_bundles[category]['folds'];scores=[]
        for i,fold in enumerate(folds):
            ds=aggregate_patch_scores(fold['memory'].patch_distances(dino),.01)
            ws=np.zeros_like(ds) if self.recipe=='dino' else aggregate_patch_scores(original['models'][i].patch_distances(wrn),.01)
            scores.append(combine_features(np.stack([ws,ds],axis=1),self.recipe,fold['feature_normalizer']))
        merger={'calibrators':[f['calibrators'][self.recipe] for f in folds],
                'normalizers':[f['normalizers'][self.recipe] for f in folds]}
        return self._merge(scores,merger)
