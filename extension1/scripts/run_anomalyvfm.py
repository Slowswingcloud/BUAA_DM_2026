"""Offline official AnomalyVFM-CLIP checkpoint evaluation.

The author's decoder and PEFT layers are preserved verbatim. The CLIP backbone
is instantiated from its standard config instead of downloading redundant base
weights, then every parameter must load strictly from the official checkpoint.
"""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms
os.environ.setdefault('USE_TF','0')
from transformers import CLIPVisionConfig, CLIPVisionModel
from safetensors import safe_open
from common import BASE, ROOT, save_json, digest, record_event, metrics, NormalCalibrator

sys.path.insert(0,str(BASE/'third_party'/'AnomalyVFM'))
from decoder import SimpleDecoder, SimplePredictor
from peft_local.peft_func import add_peft_clip, PeftType


class CLIPBackbone(nn.Module):
    def __init__(self, rank, peft_type):
        super().__init__()
        config=CLIPVisionConfig(hidden_size=1024,intermediate_size=4096,num_hidden_layers=24,
                               num_attention_heads=16,image_size=336,patch_size=14,hidden_act='quick_gelu')
        config._attn_implementation='sdpa'
        self.net=CLIPVisionModel(config).vision_model
        add_peft_clip(self.net,r=rank,peft_type=PeftType(peft_type))

    def forward(self,x):
        f=self.net(x,interpolate_pos_encoding=True).last_hidden_state
        return f[:,0,:],f[:,1:,:]


class OfflineAnomalyVFM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model=CLIPBackbone(config['peft_rank'],config['peft_type'])
        self.decoder=SimpleDecoder(1024,1,1)
        self.predictor=SimplePredictor(1024)
        self.feature_size=config['image_size']//14

    def forward(self,x):
        summary,patch=self.model(x)
        score=self.predictor(summary).sigmoid().float().flatten()
        patch=patch.permute(0,2,1).reshape(len(x),1024,self.feature_size,self.feature_size)
        mask,_=self.decoder(patch)
        return score,mask.sigmoid().float()


def load_model(folder):
    config=json.loads((folder/'config.json').read_text())
    assert config['model_name']=='clip'
    # Meta initialization avoids a >1GB temporary CPU model on a low-memory host.
    with torch.device('meta'):
        model=OfflineAnomalyVFM(config)
    model.to_empty(device='cuda')
    # CPU mmap views are copied one tensor at a time into existing GPU parameters.
    current=model.state_dict()
    with safe_open(folder/'model.safetensors',framework='pt',device='cpu') as f:
        missing=set(current)-set(f.keys())
        unexpected=set(f.keys())-set(current)
        if missing or unexpected:
            raise RuntimeError(f'Checkpoint key mismatch missing={sorted(missing)[:12]} unexpected={sorted(unexpected)[:12]}')
        for key,param in current.items():
            tensor=f.get_tensor(key)
            if tensor.shape!=param.shape:
                raise RuntimeError(f'Shape mismatch {key} {tensor.shape} {param.shape}')
            param.copy_(tensor.to(device='cuda',dtype=param.dtype))
    # Nonpersistent buffers are absent from the checkpoint and need real values.
    embeddings=model.model.net.embeddings
    embeddings.position_ids=torch.arange(embeddings.num_positions,device='cuda').expand((1,-1))
    return model.eval(),config


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['development','holdout'],default='development')
    args=p.parse_args()
    torch.set_num_threads(2)
    folder=BASE/'weights'/'anomalyvfm_clip'
    provenance=json.loads((folder/'source_manifest.json').read_text())
    model,config=load_model(folder)
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    normal_split_root=BASE/'results'/'images_wide_resnet50_2_224_seed2026'
    requested=[]
    splits={}
    for domain in ['hazelnut','zipper']:
        split=json.loads((normal_split_root/domain/'split.json').read_text())
        splits[domain]=split
        if args.stage=='development':
            requested+=split['calibration']+split['development_normal']+split['development_abnormal']
        else:
            requested+=[i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='test']
    transform=transforms.Compose([transforms.Resize((config['image_size'],config['image_size'])),transforms.ToTensor(),
                transforms.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    output=BASE/'results'/'anomalyvfm_clip'
    output.mkdir(parents=True,exist_ok=True)
    if args.stage=='holdout':
        freeze=json.loads((output/'freeze.json').read_text())
        if freeze['provenance_digest']!=digest(provenance):
            raise RuntimeError('Checkpoint provenance differs from frozen development run')
        record_event('frontier_holdout_opened',model='AnomalyVFM-CLIP',freeze_hash=freeze['freeze_hash'])
    scores,maskmax=[],[]
    start=time.perf_counter()
    with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as z,torch.inference_mode():
        for count,idx in enumerate(requested):
            image=Image.open(io.BytesIO(z.read(manifest[idx]['id']))).convert('RGB')
            x=transform(image)[None].to(device='cuda')
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                s,mask=model(x)
            scores.append(float(s.item()))
            maskmax.append(float(mask.max().item()))
            if count%20==0:
                print(f'AnomalyVFM {args.stage}: {count+1}/{len(requested)} {time.perf_counter()-start:.1f}s',flush=True)
    scores,maskmax=np.array(scores),np.array(maskmax)
    requested=np.array(requested)
    np.savez_compressed(output/f'{args.stage}_scores.npz',indices=requested,score=scores,maskmax=maskmax)
    results={}
    for domain in ['hazelnut','zipper']:
        split=splits[domain]
        if args.stage=='development':
            cal=np.isin(requested,split['calibration'])
            dev=np.isin(requested,split['development_normal']+split['development_abnormal'])
            y=np.array([manifest[i]['label'] for i in requested[dev]])
            c=NormalCalibrator().fit(scores[cal])
            # Image-level score from the official model is predeclared primary.
            results[domain]={'official_score_validation':metrics(y,scores[dev],c.p_values(scores[dev])),
                             'maskmax_validation_descriptive':metrics(y,maskmax[dev]),
                             'calibration_scores':scores[cal].tolist()}
        else:
            choose=np.array([manifest[i]['domain']==domain for i in requested])
            y=np.array([manifest[i]['label'] for i in requested[choose]])
            c=NormalCalibrator().fit(freeze['development'][domain]['calibration_scores'])
            results[domain]=metrics(y,scores[choose],c.p_values(scores[choose]))
    result={'model_id':provenance['model_id'],'revision':provenance['revision'],'stage':args.stage,'domains':results,
            'input_size':config['image_size'],'dtype':'FP32 checkpoint weights; bfloat16 autocast','seconds':time.perf_counter()-start,
            'all_checkpoint_keys_loaded':True,'provenance_digest':digest(provenance),
            'score_definition':'official predictor(summary).sigmoid; decoder mask max is descriptive only'}
    save_json(output/f'{args.stage}_results.json',result)
    if args.stage=='development':
        freeze={'model_id':provenance['model_id'],'provenance_digest':digest(provenance),'development':results,
                 'test_data_used':False,'primary_score':'official predictor summary probability',
                 'input_size':config['image_size'],'code_digest':digest(Path(__file__).read_text(encoding='utf-8'))}
        freeze['freeze_hash']=digest(freeze)
        save_json(output/'freeze.json',freeze)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
