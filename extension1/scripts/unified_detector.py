"""One inference entry point for unpaired image and tabular anomaly detection.

Domain-specific encoders/reference parameters are explicit. This is shared method
and decision logic, not a claim of shared encoder weights or cross-modal transfer.
"""
import io
import json
from pathlib import Path
import numpy as np
import joblib
from PIL import Image
from common import BASE
from patch_memory import aggregate_patch_scores


class UnifiedAnomalyDetector:
    def __init__(self, image_experiment='images_wide_resnet50_2_224_seed2026',
                 table_experiment='tabular_round2_seed2026', image_track='normal_only'):
        if image_track not in ['normal_only','selected_labelled_validation']:
            raise ValueError('Unknown image track')
        self.image_experiment, self.table_experiment, self.image_track = image_experiment, table_experiment, image_track
        self.image_bundles = {}
        self.table_bundle = None
        self.encoder = None

    def predict(self, modality, data, category=None, alpha=.05):
        if modality == 'tabular':
            score, pvalue = self._table(np.asarray(data,dtype=float))
        elif modality == 'image':
            if category not in ['hazelnut','zipper']:
                raise ValueError('Image domain must be hazelnut or zipper')
            score, pvalue = self._image(data,category)
        else:
            raise ValueError('modality must be image or tabular')
        return {'anomaly_score':score,'normal_tail_pvalue':pvalue,'is_anomaly':pvalue<=alpha,
                'alpha':alpha,'modality':modality,'category':category}

    def _table(self,x):
        if x.ndim==1:
            x=x[None,:]
        if x.shape[1]!=6 or not np.isfinite(x).all():
            raise ValueError('Expected finite [n,6] table features')
        if self.table_bundle is None:
            self.table_bundle=joblib.load(BASE/'results'/self.table_experiment/'frozen_model.joblib')
        b=self.table_bundle
        raw=np.stack([m.score(x) for m in b['models'].values()],axis=1)
        score=b['normalizer'].transform(raw).mean(axis=1)
        return score,b['calibrator'].p_values(score)

    def _image(self,images,category):
        if category not in self.image_bundles:
            self.image_bundles[category]=joblib.load(BASE/'results'/self.image_experiment/category/'frozen_models.joblib')
        b=self.image_bundles[category]
        patch,global_feature=self._encode_images(images,b['cache_metadata'])
        selected=b[self.image_track]
        scores={}
        def score_name(name):
            if name in scores:
                return scores[name]
            m=b['models'][name]
            if m['type']=='global':
                s=m['model'].score(m['pca'].transform(global_feature))
            elif m['type']=='patch':
                s=aggregate_patch_scores(m['memory'].patch_distances(patch),m['top_fraction'])
            else:
                raw=np.stack([score_name(v) for v in m['members']],axis=1)
                s=m['normalizer'].transform(raw)@m['weights']
            scores[name]=s
            return s
        score=score_name(selected)
        return score,b['calibrators'][selected].p_values(score)

    def _encode_images(self,images,meta):
        import torch
        import torch.nn.functional as F
        import torchvision.models as models
        from torchvision import transforms
        device='cuda' if torch.cuda.is_available() else 'cpu'
        if self.encoder is None:
            backbone=meta['backbone']
            self.encoder=getattr(models,backbone)(weights=None)
            self.encoder.load_state_dict(torch.load(BASE/'weights'/meta['weights']['filename'],map_location='cpu',weights_only=True))
            self.encoder.eval().to(device)
            self.features={}
            self.hooks=[getattr(self.encoder,n).register_forward_hook(lambda m,i,o,name=n:self.features.update({name:o}))
                        for n in ['layer2','layer3','avgpool']]
            self.projection=None
        transform=transforms.Compose([transforms.Resize((meta['image_size'],meta['image_size'])),transforms.ToTensor(),
                    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        if isinstance(images,(Image.Image,str,Path)):
            images=[images]
        pil=[Image.open(v).convert('RGB') if isinstance(v,(str,Path)) else v.convert('RGB') for v in images]
        x=torch.stack([transform(im) for im in pil]).to(device)
        with torch.inference_mode(),torch.autocast(device_type=device,enabled=device=='cuda'):
            self.encoder(x)
            f2=F.avg_pool2d(self.features['layer2'],3,stride=1,padding=1)
            f3=F.interpolate(F.avg_pool2d(self.features['layer3'],3,stride=1,padding=1),size=f2.shape[-2:],mode='bilinear',align_corners=False)
            patch=torch.cat([f2,f3],dim=1).permute(0,2,3,1).reshape(len(pil),-1,f2.shape[1]+f3.shape[1])
            if self.projection is None:
                g=torch.Generator(device=device).manual_seed(2026)
                self.projection=torch.randn(patch.shape[-1],256,generator=g,device=device)/np.sqrt(256)
            patch=(patch@self.projection.to(patch.dtype)).float().cpu().numpy().astype(np.float16)
            global_feature=self.features['avgpool'].flatten(1).float().cpu().numpy()
        return patch,global_feature
