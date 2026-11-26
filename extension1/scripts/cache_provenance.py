"""Compare feature-cache recipe identity while retaining runtime provenance.

Elapsed time and device are recorded, but are not the feature recipe. All
other metadata, including weights, resize, projection and torch version, must
match a published frozen metadata entry when the full digest differs.
"""
import copy
import json
from common import BASE,digest,save_json


def recipe_identity(metadata):
    value=copy.deepcopy(metadata)
    for key in ['seconds','device']:value.pop(key,None)
    return digest(value)


def assert_cache_compatible(expected_digest,metadata):
    if digest(metadata)==expected_digest:return
    registry=json.loads((BASE/'results'/'feature_cache_registry.json').read_text(encoding='utf-8'))
    entry=registry['by_digest'].get(expected_digest)
    if entry is None or recipe_identity(entry['metadata'])!=recipe_identity(metadata):
        raise RuntimeError('Feature cache differs from the frozen recipe, weights, dataset or software version')


def register_available_caches():
    path=BASE/'results'/'feature_cache_registry.json'
    registry=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'by_digest':{}}
    for metadata_path in (BASE/'cache').glob('*/metadata.json'):
        metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
        registry['by_digest'].setdefault(digest(metadata),{'cache_name':metadata_path.parent.name,
            'metadata':metadata,'recipe_identity':recipe_identity(metadata)})
    save_json(path,registry)
