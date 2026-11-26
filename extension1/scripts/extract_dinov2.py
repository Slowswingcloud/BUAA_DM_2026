"""Fixed DINOv2-small whole-image features, no fitting or remote source execution."""
import os
os.environ['USE_TF']='0'
import io
import json
import time
import zipfile
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from transformers import Dinov2Model
from common import BASE,ROOT,digest,save_json,record_event


def encode(model,batch):
    hidden=model(pixel_values=batch).last_hidden_state
    patches=torch.nn.functional.normalize(hidden[:,1:],dim=-1)
    global_features=torch.nn.functional.normalize(hidden[:,0],dim=-1)
    return patches,global_features


def main():
    torch.set_num_threads(2)
    folder=BASE/'cache'/'dinov2_small_448_d384'
    if (folder/'metadata.json').exists():print('Complete DINOv2 cache exists',flush=True);return
    folder.mkdir(parents=True,exist_ok=True)
    weights=BASE/'weights'/'dinov2_small'
    source=json.loads((weights/'source_manifest.json').read_text())
    model=Dinov2Model.from_pretrained(str(weights),local_files_only=True,use_safetensors=True).eval()
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device)
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    transform=transforms.Compose([transforms.Resize((448,448)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    patch_map=np.lib.format.open_memmap(folder/'patches.partial.npy',mode='w+',dtype=np.float16,shape=(len(manifest),1024,384))
    global_map=np.lib.format.open_memmap(folder/'global.partial.npy',mode='w+',dtype=np.float32,shape=(len(manifest),384))
    start=time.perf_counter()
    with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as archive,torch.inference_mode():
        for offset in range(0,len(manifest),8):
            rows=manifest[offset:offset+8]
            batch=torch.stack([transform(Image.open(io.BytesIO(archive.read(r['id']))).convert('RGB')) for r in rows]).to(device)
            with torch.autocast(device_type=device,enabled=device=='cuda'):
                patches,global_features=encode(model,batch)
            assert patches.shape[1:]==(1024,384)
            patch_map[offset:offset+len(rows)]=patches.float().cpu().numpy().astype(np.float16)
            global_map[offset:offset+len(rows)]=global_features.float().cpu().numpy()
            if offset%80==0:print(f'DINOv2 {offset+len(rows)}/{len(manifest)} {time.perf_counter()-start:.1f}s',flush=True)
    patch_map.flush();global_map.flush();del patch_map,global_map
    (folder/'patches.partial.npy').replace(folder/'patches.npy')
    (folder/'global.partial.npy').replace(folder/'global.npy')
    metadata={'backbone':'dinov2_small','image_size':448,'patch_shape':[len(manifest),1024,384],
              'ids':[r['id'] for r in manifest],'manifest_digest':digest(manifest),'weights':source,
              'normalization':'ImageNet input normalization; L2-normalized final LayerNorm patch/CLS tokens',
              'resize':'whole image448; no crop','patch_projection':'none','fit_on_course_data':False,
              'seconds':time.perf_counter()-start,'torch_version':torch.__version__}
    save_json(folder/'metadata.json',metadata);record_event('dinov2_features_extracted',manifest_digest=metadata['manifest_digest'])
    print(json.dumps({k:v for k,v in metadata.items() if k not in ['ids','weights']}),flush=True)


if __name__=='__main__':main()
