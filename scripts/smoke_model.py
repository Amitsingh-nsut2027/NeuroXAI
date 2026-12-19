"""Run the real checkpoint and all explainers on one local research image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuroxai.core import ROOT, Predictor, CLASSES, decode_upload, resize_rgb
from neuroxai.explain import explain
from neuroxai.report import make_report

p=argparse.ArgumentParser()
p.add_argument('image',type=Path)
p.add_argument('--quick',action='store_true',help='100 LIME samples and 198 SHAP evaluations')
args=p.parse_args()
raw=args.image.read_bytes()
rgb=resize_rgb(decode_upload(raw))
m=Predictor(ROOT/'models/phase2_best.keras')
prob=m.predict(rgb[None])[0]
target=int(prob.argmax())
results=[]
for method in ['Grad-CAM','LIME','SHAP']:
    print(f'Running {method}',flush=True)
    budget=(100 if args.quick else 1000) if method=='LIME' else (198 if args.quick else 990)
    r=explain(m,rgb,target,method,budget)
    results.append(r)
    print(r['details'],flush=True)
html,bundle=make_report(rgb,prob,results,m.digest,hashlib.sha256(raw).hexdigest())
(ROOT/'reports').mkdir(exist_ok=True)
(ROOT/'reports/smoke-report.html').write_bytes(html)
(ROOT/'reports/smoke-report.zip').write_bytes(bundle)
payload={'image_source':str(args.image),'image_sha256':hashlib.sha256(raw).hexdigest(),
 'checkpoint_sha256':m.digest,'class_order':CLASSES,'probabilities':prob.tolist(),
 'predicted_class':CLASSES[target],'quick':args.quick,
 'explanations':[{k:v for k,v in r.items() if k!='values'} for r in results]}
(ROOT/'research/smoke_result.json').write_text(json.dumps(payload,indent=2))
print(json.dumps(payload,indent=2))
