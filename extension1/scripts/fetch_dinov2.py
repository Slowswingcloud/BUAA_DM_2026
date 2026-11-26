"""Download public Meta DINOv2 assets; freeze revision before fetching weights."""
import json
from common import BASE,save_json
from fetch_frontier_assets import get_json,stream


def main():
    model='facebook/dinov2-small'
    plan_path=BASE/'results'/'dinov2_asset_plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text())
    else:
        meta=get_json(f'https://huggingface.co/api/models/{model}?blobs=true')
        selected=[]
        for name in ['config.json','preprocessor_config.json','model.safetensors']:
            entry=next(x for x in meta['siblings'] if x['rfilename']==name)
            sha=entry.get('lfs',{}).get('sha256')
            if name.endswith('.safetensors') and not sha:raise ValueError('No authoritative LFS SHA256')
            selected.append({'name':name,'expected_sha256':sha})
        plan={'model_id':model,'revision':meta['sha'],'files':selected,'source':'https://github.com/facebookresearch/dinov2'}
        save_json(plan_path,plan)
    folder=BASE/'weights'/'dinov2_small'
    records=[]
    for entry in plan['files']:
        name=entry['name']
        assert name in ['config.json','preprocessor_config.json','model.safetensors']
        url=f'https://huggingface.co/{model}/resolve/{plan["revision"]}/{name}'
        sha=stream(url,folder/name,entry['expected_sha256'])
        records.append({'name':name,'url':url,'sha256':sha})
        print(name,sha,flush=True)
    save_json(folder/'source_manifest.json',{**plan,'downloaded_files':records})


if __name__=='__main__':main()
