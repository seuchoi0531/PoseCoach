import json
from pathlib import Path
import numpy as np
from mapping_engine.engine import MappingEngine
from mapping_engine.auto_feedback import AutoFeedbackEngine
ROOT=Path(__file__).resolve().parents[1]

def test_calibrated_limits_reproduce_from_disjoint_video_groups():
 report=json.loads((ROOT/'data_reports/training_analysis.json').read_text())
 rows=json.loads((ROOT/'data_reports/video_measurements.json').read_text())
 by_id={r['video_id']:r for r in rows}
 for rule in report['learned_rules']:
  assert set(rule['train_ids']).isdisjoint(rule['validation_ids'])
  values=[by_id[v]['values'][rule['feature']] for v in rule['train_ids']]
  expected=round(max(.05,float(np.percentile(values,95)+(5 if rule['exercise']=='squat' else .05))),3)
  assert rule['value']==expected

def test_rule_evidence_keeps_learned_and_configured_sources_separate():
 e=MappingEngine()
 for rule in e.spec['rules']:
  evidence=e._issue(rule,100,'peak',1,1,'left')['evidence']
  assert evidence['source']==('TRAINING_REFERENCE_ASSUMED_CORRECT' if rule['feature']=='trunk_lean' else 'CONFIGURED_EXPERIMENTAL_RULES_NOT_TRAINING_DATA')
 e=AutoFeedbackEngine();e.exercise='plank';e.phase='hold'
 issue=e._check('PLANK_HIP_SAG','hip_line_offset',1,.1,'max','hip','test',1,'left',dwell=0)
 assert issue['evidence']['source']=='TRAINING_REFERENCE_PROVISIONAL_SMALL_SAMPLE'

def test_uploaded_class_mapping_is_confirmed_and_matches_model_width():
 mapping=json.loads((ROOT/'class_map.json').read_text())
 assert mapping['verified'] and len(mapping['labels'])==6
 assert mapping['labels']==(ROOT/'classes.txt').read_text().splitlines()
