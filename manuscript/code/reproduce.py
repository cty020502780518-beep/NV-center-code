"""Verify frozen inference and the nested calibration comparison, without training.

From the repository root: python manuscript/code/reproduce.py
Writes replay outputs and the paired100 report under manuscript/verification/.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
from pathlib import Path
import csv,json,hashlib,platform
import numpy as np
import scipy,torch
from scipy.optimize import curve_fit
from networks import ResNet1D,DualStreamNet
from reproduce_100 import build_report, write_report
R=Path(__file__).resolve().parents[1];D=R/'data';Q=R/'verification'
AX=np.linspace(2858,2878,400)
AUX=np.array([[l/100,m/5] for l in [20,50,100] for m in [-5,0,5]],np.float32)
def lines(f,c,a,f1,w1,a2,f2,w2):
    return c+a*w1*w1/((f-f1)**2+w1*w1)+a2*w2*w2/((f-f2)**2+w2*w2)
def centre(v):
    f,y=v[:,:2].T;high=float(y.max());depth=float(y.min()-high);fc=float(f[y.argmin()])
    p,_=curve_fit(lines,f,y,p0=[high,depth/2,fc-2,3,depth/2,fc+2,3],
        bounds=([high-.1,-1,2800,.5,-1,2800,.5],[high+.1,0,2950,20,0,2950,20]),maxfev=5000)
    return (p[2]+p[5])/2
def metrics(p,t):
    e=np.abs(p-t)
    return {'MAE':float(e.mean()),'RMSE':float(np.sqrt(np.mean(e**2))),'P95':float(np.percentile(e,95))}
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def calibrate(t,g,d):
    u=t-60;globalcoef=np.linalg.lstsq(np.column_stack([np.ones(len(t)),u]),d,rcond=None)[0]
    offsetcoef=np.linalg.lstsq(np.column_stack([np.eye(9)[g],u]),d,rcond=None)[0]
    state=np.array([np.linalg.lstsq(np.column_stack([np.ones((g==i).sum()),u[g==i]]),d[g==i],rcond=None)[0] for i in range(9)])
    return globalcoef,offsetcoef,state
def main():
    torch.set_num_threads(2)
    z=np.load(D/'original_pool.npz');ev=np.load(D/'archived_evaluation_pool.npz')
    ids=np.array(json.loads((D/'targeted/original_calibration_ids.json').read_text(encoding='utf8'))['ids'])
    original_centres=np.array([centre(v) for v in z['raw']]);dd=np.array([centre(v) for v in ev['raw']])
    ag,ac,ast=calibrate(z['temperature'][ids],z['power_class'][ids],original_centres[ids])
    classifier=ResNet1D();classifier.load_state_dict(torch.load(D/'model_power_classifier_9groups.pth',map_location='cpu',weights_only=True));classifier.eval()
    reg=DualStreamNet(2);reg.load_state_dict(torch.load(D/'model_full.pth',map_location='cpu',weights_only=True));reg.eval()
    blind=DualStreamNet(0);blind.load_state_dict(torch.load(D/'model_blind.pth',map_location='cpu',weights_only=True));blind.eval()
    predictions=[]
    for i,v in enumerate(ev['raw']):
        x=torch.tensor(np.interp(AX,*v[:,:2].T),dtype=torch.float32).reshape(1,1,400)
        with torch.inference_mode():
            state=int(classifier(x).argmax(1));neural=float(reg(x,torch.tensor(AUX[[state]])).item()*60+30)
            bn=float(blind(x,None).item()*60+30)
        predictions.append({'sample_id':i,'truth_C':float(ev['temperature'][i]),'recorded_state':int(ev['power_class'][i]),'predicted_state':state,
          'global':float(60+(dd[i]-ag[0])/ag[1]),'state_offset':float(60+(dd[i]-ac[state])/ac[-1]),
          'state_offset_and_slope':float(60+(dd[i]-ast[state,0])/ast[state,1]),'Cascade':neural,'Blind':bn})
    truth=ev['temperature']; summary=[]
    training_arrays = {spectrum.tobytes() for spectrum in z['raw'][ids]}
    exclude_training = np.array([spectrum.tobytes() not in training_arrays for spectrum in ev['raw']])
    if exclude_training.sum() != 108:
        raise ValueError('Expected exactly two evaluation spectra to match training inputs.')
    for cohort,mask in [('all110',np.ones(len(truth),bool)),('no_exact_training_match108',exclude_training),('screened107',~ev['prior_flagged'])]:
        for method in ['global','state_offset','state_offset_and_slope','Cascade','Blind']:
            p=np.array([r[method] for r in predictions]);summary.append({'cohort':cohort,'method':method,'n':int(mask.sum()),**metrics(p[mask],truth[mask])})
    paired = build_report(D, predictions)
    summary.extend({'cohort': 'paired100', **row} for row in paired['table2'])
    cached=read(D/'archived_replay_predictions.csv')
    class_match=all(r['predicted_state']==int(c['predicted_class']) for r,c in zip(predictions,cached))
    max_neural=max(abs(r['Cascade']-float(c['Cascade'])) for r,c in zip(predictions,cached))
    cache_cal=read(D/'targeted/calibration_predictions.csv');max_cal=0
    for method in ['global','state_offset','state_offset_and_slope']:
        rr=sorted([r for r in cache_cal if r['protocol']=='archived_all110' and r['labels']=='frozen_StageI' and r['method']==method],key=lambda r:int(r['sample_id']))
        max_cal=max(max_cal,max(abs(r[method]-float(c['prediction_C'])) for r,c in zip(predictions,rr)))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    check={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,
      'classifier_parameters':sum(p.numel() for p in classifier.parameters()),'regressor_parameters':sum(p.numel() for p in reg.parameters()),
      'state_predictions_match':class_match,'max_neural_prediction_difference_C':max_neural,'max_calibration_prediction_difference_C':max_cal,
      'archived_state_accuracy':float(np.mean([r['predicted_state']==r['recorded_state'] for r in predictions])),
      'checkpoints_sha256':{p.name:sha(p) for p in D.glob('*.pth')},'passed':bool(class_match and max_neural<1e-4 and max_cal<1e-5)}
    Q.mkdir(exist_ok=True);write(Q/'reproduced_predictions.csv',predictions);write(Q/'reproduced_summary.csv',summary)
    (Q/'numerical_check.json').write_text(json.dumps(check,indent=2),encoding='utf8')
    for r in summary:
        if r['cohort']=='all110':print(r['method'],f"MAE={r['MAE']:.9f}")
    print('PASS' if check['passed'] else 'FAIL',json.dumps(check,ensure_ascii=False))
    if not check['passed']:raise SystemExit(1)
    write_report(paired, Q/'paired100')
if __name__=='__main__':main()
