"""Reject duplicate/gapped time grids rather than silently treating rows as time."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'task3/scripts'))
sys.path.insert(0,str(ROOT/'task3/scripts/optimized'))
from temporal_windows import regular_window_mask,timestamp_audit
from weather_optimize import prepare


class TimeGridTests(unittest.TestCase):
    def test_course_slash_formatted_timestamps(self):
        dates=['2020/1/1 0:10','2020/1/1 0:20','2020/1/1 0:30']
        np.testing.assert_array_equal(regular_window_mask(dates,[2],lookback=2),[True])

    def test_regular_history_covers_exactly_two_hours(self):
        dates=np.datetime64('2020-01-01')+np.arange(80)*np.timedelta64(600,'s')
        idx=np.arange(12,80);valid=regular_window_mask(dates,idx)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(dates[idx]-dates[idx-12],np.full(len(idx),np.timedelta64(7200,'s')))

    def test_duplicate_and_gap_each_exclude_twelve_windows(self):
        dates=np.datetime64('2020-01-01')+np.arange(90)*np.timedelta64(600,'s')
        dates[30:]-=np.timedelta64(600,'s')
        dates[55:]+=np.timedelta64(5400,'s')
        idx=np.arange(12,90);mask=regular_window_mask(dates,idx)
        self.assertEqual(idx[~mask].tolist(),list(range(30,42))+list(range(55,67)))
        self.assertEqual(timestamp_audit(dates,idx)['excluded_window_count'],24)
        for i in idx[mask]:self.assertTrue((np.diff(dates[i-12:i+1])==np.timedelta64(600,'s')).all())

    def test_future_rows_do_not_change_existing_window_eligibility(self):
        dates=np.datetime64('2020-01-01')+np.arange(50)*np.timedelta64(600,'s')
        idx=np.arange(12,30);expected=regular_window_mask(dates[:30],idx)
        dates[40:]+=np.timedelta64(3600,'s')
        np.testing.assert_array_equal(expected,regular_window_mask(dates,idx))

    def test_real_data_masks_exclude_all_irregular_windows(self):
        path=ROOT/'weather.csv'
        if not path.exists():self.skipTest('Course weather.csv not supplied')
        dates,x,y,previous,indices,masks=prepare(path)
        valid=regular_window_mask(dates,indices)
        self.assertEqual(int((~valid).sum()),24)
        self.assertTrue(all(not (mask & ~valid).any() for mask in masks.values()))
        self.assertEqual([int(masks[k].sum()) for k in ['train','val','test']],[18293,3906,3930])


if __name__=='__main__':unittest.main()
