"""Protect sample alignment, padding exclusion and structured score parsing."""
import unittest
from batched_numeric_protocol import pack_stage,parse_scores,unique_stage_scores


class NumericProtocolTests(unittest.TestCase):
    def test_padding_keeps_every_canonical_sample_once(self):
        identifiers=[f'table_test:{i}' for i in range(43)]
        tasks=pack_stage(identifiers,'holdout',2029)
        self.assertTrue(all(len(t['sample_ids'])==20 for t in tasks))
        rows=[{**t,'status':'ok','scores':[i/20 for i in range(20)]} for t in tasks]
        mapping=unique_stage_scores(rows,'holdout')
        self.assertEqual(set(mapping),set(identifiers));self.assertEqual(len(mapping),43)
        self.assertEqual(sum(t['valid_n'] for t in tasks),43)
        # A repeated successful HTTP receipt does not create duplicate samples.
        self.assertEqual(mapping,unique_stage_scores(rows+[rows[0]],'holdout'))

    def test_invalid_scores_and_wrong_cardinality_fail_closed(self):
        self.assertEqual(parse_scores('{"scores":[0,0.25,1]}',3),[0.,.25,1.])
        for content in ['{"scores":[true]}','{"scores":[1.1]}','{"scores":["0.5"]}','{"scores":[0.1],"reason":"x"}','{"scores":[]}']:
            with self.assertRaises(ValueError):parse_scores(content,1)


if __name__=='__main__':unittest.main()
