import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from huggingface_hub import ModelCard
from publish_to_hf import release

class TestRelease(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.api=Mock()
        self.info=SimpleNamespace(sha='abc',private=False,gated=False,tags=[],siblings=[])
        self.api.model_info.return_value=self.info
        (self.root/'README.md').write_text('---\ntags: [peft, netconfig-version-v1]\n---\n# Sample\n')
        (self.root/'adapter_model.safetensors').write_bytes(b'fixture')
        (self.root/'adapter_config.json').write_text('{}')

    def upload(self):
        release(self.api,'aag1091/netconfig-fixture',self.root)
        call=self.api.create_commit.call_args.kwargs
        self.assertEqual(call['parent_commit'],'abc')
        ops={op.path_in_repo:op.path_or_fileobj for op in call['operations']}
        tags=ModelCard(ops['README.md'].decode()).data.tags
        self.assertIn('peft',tags)
        self.assertIn('netconfig-stable',tags)
        self.assertNotIn('netconfig-version-v1',tags)
        return ops

    def test_saved(self):
        (self.root/'scores.json').write_text('{"results":{"v1":{"schema":{"correct":2,"total":3}}}}')
        ops=self.upload()
        self.assertNotIn('scores.json',ops)
        path,=[p for p in ops if p.endswith('comparison.csv')]
        self.assertIn(b'v1,schema,2,3,66.67',ops[path])
        manifest=path.replace('comparison.csv','release.json')
        self.info.siblings=[SimpleNamespace(rfilename=manifest)]
        f=self.root/'old.json'
        f.write_text(json.dumps(dict(json.loads(ops[manifest]),date='2026-01-01')))
        self.api.hf_hub_download.return_value=f
        self.assertIn(b'netconfig-release-2026-01-01',self.upload()['README.md'])

    def test_unscored(self):
        self.assertFalse(any(p.endswith('.csv') for p in self.upload()))

    def test_experimental(self):
        self.info.tags=['netconfig-experimental']
        with self.assertRaises(ValueError):
            self.upload()
        self.api.create_commit.assert_not_called()

if __name__=='__main__':
    unittest.main()
