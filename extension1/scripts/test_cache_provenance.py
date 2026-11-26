"""Runtime variation may be ignored; changes in the feature recipe may not."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from common import digest
from cache_provenance import recipe_identity,assert_cache_compatible


class CacheProvenanceTests(unittest.TestCase):
    def test_runtime_change_does_not_disguise_recipe_change(self):
        base={'backbone':'example','resize':'whole448','weights':{'sha256':'abc'},'torch_version':'2.7.1','seconds':12.,'device':'cuda'}
        runtime=copy.deepcopy(base);runtime.update(seconds=30.,device='cpu')
        self.assertEqual(recipe_identity(base),recipe_identity(runtime))
        for key,value in [('resize','crop224'),('weights',{'sha256':'different'}),('torch_version','new')]:
            changed=copy.deepcopy(runtime);changed[key]=value
            self.assertNotEqual(recipe_identity(base),recipe_identity(changed))

    def test_frozen_registry_allows_runtime_variation_but_rejects_weight_change(self):
        base={'backbone':'example','weights':{'sha256':'abc'},'seconds':12.,'device':'cuda'}
        with tempfile.TemporaryDirectory(prefix='cache-recipe-') as folder:
            path=Path(folder);(path/'results').mkdir()
            (path/'results'/'feature_cache_registry.json').write_text(json.dumps({'by_digest':{digest(base):{'metadata':base}}}),encoding='utf-8')
            current=copy.deepcopy(base);current['seconds']=35.
            with patch('cache_provenance.BASE',path):
                assert_cache_compatible(digest(base),current)
                current['weights']['sha256']='wrong'
                with self.assertRaises(RuntimeError):assert_cache_compatible(digest(base),current)


if __name__=='__main__':unittest.main()
