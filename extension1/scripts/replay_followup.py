"""Run an existing fixed follow-up protocol in a fresh, explicitly named folder.

No archived freeze/metric is overwritten. Main cross-fit ignored models are
restored separately with rebuild_crossfit_models.py.
"""
import argparse
import importlib
import json
import re
from common import BASE,save_json
from cache_provenance import register_available_caches

STUDIES={'dino':('run_dino_crossfit','images_dino_crossfit448_seed2026','FOLDER'),
         'density':('run_density_crossfit','density_crossfit_multisplit','FOLDER'),
         'classifier':('run_example_classifier','unified_example_classifier','FOLDER'),
         'four_reference':('run_four_reference_local','four_reference_local','FOLDER'),
         'reference_variation':('run_reference_ratio','four_reference_variation','ROOT'),
         'full_conformal':('run_full_conformal','full_conformal_normality','FOLDER')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',choices=list(STUDIES),required=True)
    parser.add_argument('--tag',default='reproduction')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):raise ValueError('Tag must be a simple experiment suffix')
    register_available_caches()
    module_name,base_name,variable=STUDIES[args.study]
    module=importlib.import_module(module_name);folder=BASE/'results'/(base_name+'_'+args.tag)
    setattr(module,variable,folder)
    planned=module.make_plan() if args.study=='density' else module.plan()
    value=planned[0] if isinstance(planned,tuple) else planned
    target=folder/'plan.json'
    if target.exists():
        if json.loads(target.read_text())['plan_hash']!=value['plan_hash']:raise RuntimeError('Tag already belongs to a different frozen protocol')
    else:save_json(target,value)
    if args.study=='dino':module.fit(value,planned[1]);module.evaluate(value)
    elif args.study=='density':module.fit(value);module.evaluate(value)
    elif args.study=='classifier':
        module.develop(value,planned[1]);module.fit(value,planned[1]);module.evaluate(value,planned[1])
    elif args.study=='four_reference':module.score(*planned);module.summarize(*planned)
    elif args.study=='reference_variation':module.score(*planned);module.summarize(*planned)
    elif args.study=='full_conformal':module.run(*planned)
    print(json.dumps({'reproduction_folder':str(folder),'historical_folder_unchanged':base_name}),flush=True)


if __name__=='__main__':main()
