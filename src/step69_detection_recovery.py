from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import time
import json
from step69_utils import apply_condition,detect_objects,compare_detections
from step69_enhancement import enhance
from step69_matching import matched_ids

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/image_02/data"
OUT=ROOT/"outputs/detection_recovery"
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"comparisons").mkdir(exist_ok=True)
conditions=["low_brightness","high_brightness","gaussian_blur","fog","rain","noise"]
files=sorted(p for p in DATA.iterdir() if p.suffix.lower() in [".png",".jpg",".jpeg"])
assert len(files)==154, "Unexpected dataset size"
rows=[]
start=time.perf_counter()
print("STEP 69 EVALUATION STARTED")
for idx,p in enumerate(files):
    img=cv2.imread(str(p))
    assert img is not None, str(p)
    base,base_vis,_=detect_objects(img)
    for c in conditions:
        degraded=apply_condition(img,c)
        before,before_vis,before_ms=detect_objects(degraded)
        t=time.perf_counter()
        improved=enhance(degraded,c)
        enhancement_ms=(time.perf_counter()-t)*1000
        after,after_vis,after_ms=detect_objects(improved)
        b=matched_ids(base,before)
        a=matched_ids(base,after)
        bm=compare_detections(base,before)
        am=compare_detections(base,after)
        rows.append(dict(frame_id=p.stem,condition=c,baseline_count=len(base),before_count=len(before),after_count=len(after),before_matched=len(b),after_matched=len(a),recovered=len(a-b),lost=len(b-a),net_gain=len(a)-len(b),before_iou=bm["mean_matched_iou"],after_iou=am["mean_matched_iou"],before_ms=before_ms,after_ms=after_ms,enhancement_ms=enhancement_ms))
        if idx==0:
            panel=np.vstack([base_vis,before_vis,after_vis])
            cv2.imwrite(str(OUT/"comparisons"/(c+".jpg")),panel)
    print(f"[{idx+1}/{len(files)}] Frame {p.stem} completed",flush=True)
df=pd.DataFrame(rows)
df.to_csv(OUT/"recovery_metrics.csv",index=False)
s=df.groupby("condition",sort=False).agg(frames=("frame_id","count"),baseline=("baseline_count","sum"),before_matched=("before_matched","sum"),after_matched=("after_matched","sum"),recovered=("recovered","sum"),lost=("lost","sum"),net_gain=("net_gain","sum"),mean_enhancement_ms=("enhancement_ms","mean"),mean_before_iou=("before_iou","mean"),mean_after_iou=("after_iou","mean")).reset_index()
s["before_retention_pct"]=100*s.before_matched/s.baseline
s["after_retention_pct"]=100*s.after_matched/s.baseline
s["improvement_pp"]=s.after_retention_pct-s.before_retention_pct
s["recovery_pct"]=100*s.recovered/(s.baseline-s.before_matched).replace(0,np.nan)
s=s.round(4)
s.to_csv(OUT/"recovery_condition_summary.csv",index=False)
report=dict(project="RoadVision AI",step=69,frames=len(files),conditions=len(conditions),paired_evaluations=len(df),inference_runs=len(files)+2*len(df),elapsed_seconds=round(time.perf_counter()-start,2),ground_truth_validation=False,safety_validation=False,results=json.loads(s.to_json(orient="records")))
(OUT/"recovery_summary.json").write_text(json.dumps(report,indent=4),encoding="utf-8")
(OUT/"recovery_report.txt").write_text(s.to_string(index=False)+"\nSynthetic baseline consistency evaluation only. Not ground-truth accuracy.",encoding="utf-8")
print("\n========== STEP 69 RECOVERY SUMMARY ==========")
print(s.to_string(index=False))
print("Inference runs:",report["inference_runs"])
print("Elapsed seconds:",report["elapsed_seconds"])
print("STEP 69 EVALUATION COMPLETED")
