"""Fixed ImageNet encoder; deterministic whole-image resizing; no test-time fitting."""
import argparse
import io
import json
import time
import zipfile
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from common import BASE, ROOT, save_json, digest, record_event


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backbone', choices=['resnet18', 'wide_resnet50_2'], default='resnet18')
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--patch-dim', type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    folder = BASE / 'cache' / f'{args.backbone}_{args.size}_d{args.patch_dim}'
    if (folder / 'metadata.json').exists():
        print(f'Complete cache already present: {folder}', flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / 'results' / 'image_manifest.json').read_text(encoding='utf-8'))
    filename = {'resnet18': 'resnet18-f37072fd.pth', 'wide_resnet50_2': 'wide_resnet50_2-95faca4d.pth'}[args.backbone]
    weights = BASE / 'weights' / filename
    if not weights.exists():
        raise FileNotFoundError(f'Run download_weights.py first: {weights}')
    model = getattr(models, args.backbone)(weights=None)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval().to(device)
    feats = {}
    hooks = [getattr(model, name).register_forward_hook(lambda m, i, o, n=name: feats.update({n: o}))
             for name in ['layer2', 'layer3', 'avgpool']]
    transform = transforms.Compose([transforms.Resize((args.size, args.size)), transforms.ToTensor(),
                                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    proj = None
    patch_map, global_map = None, None
    started = time.perf_counter()
    with zipfile.ZipFile(ROOT / 'Image_Anomaly_Detection.zip') as archive, torch.inference_mode():
        for offset in range(0, len(manifest), args.batch_size):
            rows = manifest[offset:offset+args.batch_size]
            batch = torch.stack([transform(Image.open(io.BytesIO(archive.read(r['id']))).convert('RGB')) for r in rows]).to(device)
            with torch.autocast(device_type=device, enabled=device == 'cuda'):
                model(batch)
                f2 = F.avg_pool2d(feats['layer2'], 3, stride=1, padding=1)
                f3 = F.avg_pool2d(feats['layer3'], 3, stride=1, padding=1)
                f3 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
                patches = torch.cat([f2, f3], dim=1).permute(0, 2, 3, 1).reshape(len(rows), -1, f2.shape[1]+f3.shape[1])
                if proj is None:
                    g = torch.Generator(device=device).manual_seed(2026)
                    proj = torch.randn(patches.shape[-1], args.patch_dim, generator=g, device=device) / np.sqrt(args.patch_dim)
                    patch_map = np.lib.format.open_memmap(folder / 'patches.partial.npy', mode='w+', dtype=np.float16,
                        shape=(len(manifest), patches.shape[1], args.patch_dim))
                    global_map = np.lib.format.open_memmap(folder / 'global.partial.npy', mode='w+', dtype=np.float32,
                        shape=(len(manifest), feats['avgpool'].shape[1]))
                patches = patches @ proj.to(patches.dtype)
            patch_map[offset:offset+len(rows)] = patches.float().cpu().numpy().astype(np.float16)
            global_map[offset:offset+len(rows)] = feats['avgpool'].flatten(1).float().cpu().numpy()
            if offset % (args.batch_size*5) == 0:
                print(f'{args.backbone}: {offset+len(rows)}/{len(manifest)} images, {time.perf_counter()-started:.1f}s', flush=True)
    patch_shape = list(patch_map.shape)
    patch_map.flush()
    global_map.flush()
    del patch_map, global_map
    (folder / 'patches.partial.npy').replace(folder / 'patches.npy')
    (folder / 'global.partial.npy').replace(folder / 'global.npy')
    for hook in hooks:
        hook.remove()
    metadata = {'backbone': args.backbone, 'image_size': args.size, 'patch_shape': patch_shape,
                'manifest_digest': digest(manifest), 'ids': [r['id'] for r in manifest],
                'patch_projection': 'fixed Gaussian JL projection; seed=2026; no data fitting',
                'normalization': 'ImageNet mean and standard deviation', 'resize': 'whole image; no center crop',
                'weights': json.loads(weights.with_suffix('.source.json').read_text()),
                'seconds': time.perf_counter()-started, 'device': device,
                'torch_version': torch.__version__}
    save_json(folder / 'metadata.json', metadata)
    record_event('image_features_extracted', **{k:v for k,v in metadata.items() if k != 'ids'})
    print(json.dumps({k:v for k,v in metadata.items() if k != 'ids'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
