import unittest
import pandas as pd
from modules.saod2_core import saod3_step_review, run_saod2_analysis, SAOD_STATUS_NEEDS_CHECK, SAOD_STATUS_NO_ALERT, saod_status_code

class Steps(unittest.TestCase):
    def test_full_analysis_of_two_adjacent_changes(self):
        frame = pd.DataFrame({
            "record_id": [f"r{i}" for i in range(7)],
            "s": ["C" * n + "N" for n in range(2, 9)],
            "y": [-4.50, -4.39, -4.24, -4.09, -3.95, -3.79, -3.65],
        })
        frame.loc[[2, 3], "y"] += 0.89
        expected = None
        for data in (frame, frame.sample(frac=1, random_state=137)):
            result = run_saod2_analysis(data, "s", "y")
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["errors"], [])
            suspicion = result["suspicion"].set_index("record_id").sort_index()
            self.assertEqual(suspicion.adjacent_broken_steps.sum(), 4)
            self.assertEqual(suspicion.final_status_code.eq("SERIES_STEP_REVIEW").sum(), 4)
            self.assertTrue((suspicion.loc[["r2", "r3"], "final_status_code"] == "SERIES_STEP_REVIEW").all())
            summary = result["own_series_summary"].iloc[0]
            self.assertEqual(summary.broken_step_count, 2)
            self.assertIn("есть нарушенные шаги", summary.internal_status)
            self.assertTrue(summary.internally_consistent)
            self.assertTrue(result["own_series_details"].loo_rank_in_series.notna().all())
            if expected is not None:
                pd.testing.assert_frame_equal(expected, suspicion[["final_status_code", "adjacent_broken_steps"]])
            expected = suspicion[["final_status_code", "adjacent_broken_steps"]]
    def test_endpoint_review_does_not_blame_one_record_or_override_severe_status(self):
        s=pd.DataFrame({'record_id':['a','b','c','d'],'final_status':[SAOD_STATUS_NO_ALERT,SAOD_STATUS_NO_ALERT,SAOD_STATUS_NEEDS_CHECK,SAOD_STATUS_NO_ALERT],'final_status_code':['NO_ALERT','NO_ALERT','REVIEW_REQUIRED','NO_ALERT'],'final_status_source':['fallback']*4,'recommendation':['old']*4})
        points=pd.DataFrame({'series_id':['s','s','s','other'],'series_coordinate':[1,2,3,1], '_record_identity':[('a',),('b',),('c',),('d',)]})
        details=points.copy();details['own_series_status']='согласовано';details['loo_own_series_residual']=[1.,4.,2.,100.]
        edges=pd.DataFrame({'series_id':['s','s'],'coordinate_from':[1,2],'coordinate_to':[2,3],'edge_status':['нарушение шага ряда','согласовано']})
        out,detail=saod3_step_review(s,points,details,edges)
        self.assertEqual(out.final_status_code.tolist(),['SERIES_STEP_REVIEW','SERIES_STEP_REVIEW','REVIEW_REQUIRED','NO_ALERT'])
        self.assertEqual(out.adjacent_broken_steps.tolist(),[1,1,0,0])
        self.assertEqual(detail.loo_rank_in_series.tolist(),[3.,1.,2.,1.])
        self.assertEqual(detail.own_series_status.tolist(),['связано с нарушением шага','связано с нарушением шага','согласовано','согласовано'])
        self.assertEqual(saod_status_code(out.final_status.iloc[0]),'SERIES_STEP_REVIEW')
    def test_no_steps_keeps_existing_status(self):
        s=pd.DataFrame({'record_id':['a'],'final_status':[SAOD_STATUS_NO_ALERT],'final_status_code':['NO_ALERT']})
        out,_=saod3_step_review(s,pd.DataFrame(),pd.DataFrame(),pd.DataFrame())
        self.assertEqual(out.final_status_code.tolist(),['NO_ALERT'])
        self.assertEqual(out.adjacent_broken_steps.tolist(),[0])
