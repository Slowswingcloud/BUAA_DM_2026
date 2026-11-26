"""A stronger image VLM comparator using the same 140-normal training gallery."""
import copy
import json
import base64
import io
import zipfile
from functools import lru_cache
from PIL import Image
import numpy as np
from common import BASE,ROOT,digest,save_json


def build_retrieved_plan(encoding='png'):
    source=BASE/'results'/'deepseek_flash'/'frozen_plan.json'
    original=json.loads(source.read_text())
    plan=copy.deepcopy(original)
    plan.pop('plan_hash')
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    cache=BASE/'cache'/'wide_resnet50_2_224_d256'
    metadata=json.loads((cache/'metadata.json').read_text())
    assert metadata['manifest_digest']==digest(manifest)
    features=np.load(cache/'global.npy',mmap_mode='r')
    features=np.asarray(features,dtype=np.float64)
    features/=np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    queries=plan['image_development']+plan['image_calibration']+plan['official_image_test']
    references={}
    galleries={}
    for domain in ['hazelnut','zipper']:
        split=json.loads((BASE/'results'/'images_wide_resnet50_2_224_seed2026'/domain/'split.json').read_text())
        gallery=np.array(split['fit'],dtype=int)
        galleries[domain]=gallery.tolist()
        assert all(manifest[i]['split']=='train' and manifest[i]['label']==0 for i in gallery)
        for index in queries:
            if manifest[index]['domain']!=domain:
                continue
            assert index not in gallery
            similarity=features[gallery]@features[index]
            # Stable reference order, without anomaly scores or query labels.
            ranked=np.lexsort((gallery,-similarity))[:4]
            references[str(index)]=gallery[ranked].tolist()
    plan.update({'variant':'retrieved4','protocol_version':2,'source_plan_hash':original['plan_hash'],
        'image_gallery':galleries,'image_reference_lists':references,'normal_reference_images_per_query':4,
        'retriever':'fixed ImageNet WideResNet50-2 global features; cosine similarity; stable gallery-index ties',
        'retriever_cache_digest':digest(metadata),
        'query_labels_used_by_retrieval':False,
        'table_policy':'reuse unchanged original same-model, same-prompt table responses; no new table requests',
        'research_status':'follow-up after original holdout observed; protocol frozen before this variant outputs'})
    if encoding=='lossless_webp':
        plan.update({'variant':'retrieved4_webp','protocol_version':3,
                     'image_encoding':'lossless_webp; original dimensions; exact decoded RGB pixel equality asserted'})
    elif encoding!='png':
        raise ValueError(encoding)
    plan['plan_hash']=digest(plan)
    return plan


def seed_table_cache(folder,plan):
    marker=folder/'reused_predictions.json'
    if marker.exists():
        assert json.loads(marker.read_text())['plan_hash']==plan['plan_hash']
        return
    source=BASE/'results'/'deepseek_flash'/'responses.jsonl'
    records={}
    for line in source.read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row['modality']=='tabular' and row['status']=='ok':
            assert row['plan_hash']==plan['source_plan_hash']
            records[row['id']]=row
    expected=10+len(plan['table_calibration'])+1933
    if len(records)!=expected:
        raise RuntimeError('The unchanged source table protocol must have full cached coverage')
    output=folder/'responses.jsonl'
    existing={json.loads(s)['id'] for s in output.read_text(encoding='utf-8').splitlines()} if output.exists() else set()
    with output.open('a',encoding='utf-8') as handle:
        for row in records.values():
            if row['id'] in existing:
                continue
            reused={**row,'plan_hash':plan['plan_hash'],'attempt_id':'reused:'+row['id'],
                    'source_attempt_id':row.get('attempt_id'),
                    'reused_from':'deepseek_flash; identical table request protocol',
                    'original_conservative_cost_usd':row['conservative_cost_usd'],'conservative_cost_usd':0.}
            handle.write(json.dumps(reused,ensure_ascii=False)+'\n')
    save_json(marker,{'plan_hash':plan['plan_hash'],'source_plan_hash':plan['source_plan_hash'],
                      'table_predictions_reused':len(records),'new_generation_requests':0,'new_cost_usd':0.})


class RetrievedRequestBuilder:
    def __init__(self,plan):
        from run_deepseek import RequestBuilder
        self.base=RequestBuilder(plan)
        self.plan=plan

    @lru_cache(maxsize=32)
    def image_url(self,index):
        if self.plan.get('variant')!='retrieved4_webp':
            return self.base.image_url(index)
        with zipfile.ZipFile(ROOT/'Image_Anomaly_Detection.zip') as archive:
            original=Image.open(io.BytesIO(archive.read(self.base.manifest[index]['id']))).convert('RGB')
        buffer=io.BytesIO()
        original.save(buffer,format='WEBP',lossless=True,quality=100,method=4)
        encoded=buffer.getvalue()
        decoded=Image.open(io.BytesIO(encoded)).convert('RGB')
        if not np.array_equal(np.asarray(original),np.asarray(decoded)):
            raise RuntimeError('Lossless encoding changed image pixels')
        return 'data:image/webp;base64,'+base64.b64encode(encoded).decode('ascii')

    def build(self,task):
        from run_deepseek import SYSTEM,INPUT_USD_PER_MILLION,OUTPUT_USD_PER_MILLION,MODEL
        if task['modality']!='image':
            return self.base.build(task)
        references=self.plan['image_reference_lists'][str(task['index'])]
        text=(f'The first {len(references)} images are known-normal {task["domain"]} references retrieved '
              'from the same training-normal gallery. The final image is the candidate. '
              'Normal references illustrate acceptable appearance variation. Inspect all visible candidate areas for '
              'structural and surface defects. Judge the candidate, not the references. Return the required JSON.')
        content=[{'type':'text','text':text}]
        for index in references+[task['index']]:
            content.append({'type':'image_url','image_url':{'url':self.image_url(index),'detail':'original'}})
        body={'model':MODEL,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':content}],
              'temperature':0,'max_tokens':192,'thinking':{'type':'disabled'},'response_format':{'type':'json_object'}}
        estimated_input=len((SYSTEM+text).encode('utf-8'))+len(references+[task['index']])*1024+1024
        reserve=(estimated_input*INPUT_USD_PER_MILLION+192*OUTPUT_USD_PER_MILLION)/1e6
        return body,reserve
