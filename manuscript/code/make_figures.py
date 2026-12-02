"""Build the quantitative manuscript figures from the released measured spectra and replay.

The original Python plotting sources are the final redraw scripts at repository commit
1c8b1d4be84d972d344666fe8adb2889d57be671 (redraw_figure1_v5.py and redraw_figure4.py,
which also renders the CDF). The panel data and labels here match the new calibration study.
"""
import argparse
import csv
import shutil
from pathlib import Path

import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from preserved_diagram import revise_diagram

ROOT = Path(__file__).resolve().parents[1]
D, F, Q = ROOT / 'data', ROOT / 'figures', ROOT / 'verification'
LASER = [20, 50, 100]
MICROWAVE = [-5, 0, 5]
BLUE, RED, TEAL, GREEN = '#2973b2', '#b6382c', '#218c88', '#258024'
STATE_COLOURS = [BLUE, '#d35831', GREEN]
METHOD_COLOURS = [RED, '#db852b', TEAL, GREEN]
METHODS = ['Global calibration', 'State offsets', 'Offsets and slopes', 'Stage I + II']
DRAW = {'font.family':'serif','font.serif':['DejaVu Serif'], 'mathtext.fontset':'stix',
        'font.size':8.5,'axes.labelsize':8.4,'axes.titlesize':9.2,'axes.titleweight':'bold',
        'xtick.labelsize':7.6,'ytick.labelsize':7.6,'axes.linewidth':0.72,'legend.fontsize':7.1,
        'legend.framealpha':0.98,'legend.edgecolor':'0.78','legend.borderpad':0.35,
        'xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'svg.fonttype':'none'}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save_figure(figure, number):
    for directory, extension in [(F,'pdf'),(Q,'png')]:
        figure.savefig(directory / f'Figure{number}.{extension}', dpi=300, facecolor='white')
    plt.close(figure)

def format_axis(axis, title):
    axis.set_title(title, loc='left', pad=6)
    axis.set_axisbelow(True)
    axis.grid(True, linestyle='--', linewidth=.48, color='0.88')

def excitation_spectra(axis, raw, temperatures, groups, calibration_mask, states, labels):
    for state, label, colour, style in zip(states,labels,STATE_COLOURS,['-','--','-.']):
        selected = raw[(temperatures==60) & (groups==state) & calibration_mask]
        assert len(selected) == 2, 'Two unique measured calibration spectra are required for each curve'
        frequency = selected[0,:,0]
        assert np.allclose(selected[:,:,0], frequency)
        axis.plot(frequency, 100*selected[:,:,1].mean(axis=0), lw=1.28, ls=style, color=colour, label=label)
    axis.set(xlabel='Microwave frequency (MHz)', ylabel='ODMR contrast (%)', xlim=(2858,2878),
             xticks=[2858,2863,2868,2873,2878], ylim=(-6.8,.1), yticks=[-6,-4,-2,0])
    axis.ticklabel_format(axis='x',useOffset=False)
    axis.legend(loc='lower left', handlelength=1.8, labelspacing=.32)

def calibration_figure():
    originals = np.load(D/'original_pool.npz')
    temperatures, groups = originals['temperature'], originals['power_class']
    raw, mask = originals['raw'], originals['actual_training_source']
    centres = np.load(D/'fitted_originals.npz')['D7']
    table = read_csv(D/'published_calibration.csv')
    slopes = np.array([float(row['Slope']) for row in table])
    intercepts = np.array([float(row['Intercept']) for row in table])
    fig, axes = plt.subplots(2,2,figsize=(7.12,4.96))
    fig.subplots_adjust(left=.095,right=.98,bottom=.095,top=.938,wspace=.30,hspace=.50)
    a,b,c,d = axes.ravel()
    excitation_spectra(a,raw,temperatures,groups,mask,[1,4,7],['Laser 20%','Laser 50%','Laser 100%'])
    excitation_spectra(b,raw,temperatures,groups,mask,[3,4,5],['MW −5 dBm','MW 0 dBm','MW +5 dBm'])
    format_axis(a,'(a)  Laser sweep at 0 dBm')
    format_axis(b,'(b)  Microwave sweep at 50% laser')
    selected = mask & (groups==4)
    xx = np.linspace(39,81,120)
    c.plot(xx, slopes[4]*xx+intercepts[4], color=RED, lw=1.5, label='Linear calibration')
    c.scatter(temperatures[selected],centres[selected],s=19,facecolors='white',edgecolors=BLUE,
              lw=.9,zorder=3,label='Measured centres')
    c.set(xlabel='Reference temperature (°C)',ylabel='Doublet centre (MHz)',xlim=(38,82),xticks=[40,50,60,70,80])
    c.ticklabel_format(axis='y',useOffset=False)
    c.legend(loc='upper right',handlelength=1.5)
    c.text(.045,.08,rf'$k_i={1000*slopes[4]:.1f}$ kHz/K'+'\n'+rf'$n={selected.sum()}$ spectra',
           transform=c.transAxes,fontsize=7.6,va='bottom')
    format_axis(c,'(c)  Calibration at 50% and 0 dBm')
    offsets = [-.26,0,.26]
    for j,(label,colour,marker) in enumerate(zip(LASER,STATE_COLOURS,['o','s','^'])):
        d.scatter(np.array(MICROWAVE)+offsets[j], -slopes[j*3:(j+1)*3]*1000,
                  s=31, marker=marker, facecolors='white',edgecolors=colour,lw=1.3,
                  zorder=3,label=f'Laser {label}%')
    d.set(xlabel='Microwave setting (dBm)',ylabel=r'Slope magnitude $|k_i|$ (kHz/K)',
          xlim=(-6.4,6.4),xticks=MICROWAVE,xticklabels=['−5','0','+5'],ylim=(85,98.2),yticks=[86,88,90,92,94,96,98])
    d.legend(loc='upper left',handlelength=1.1)
    format_axis(d,'(d)  State-specific calibration slopes')
    save_figure(fig,1)

def archived_predictions():
    records = sorted(read_csv(D/'archived_replay_predictions.csv'),key=lambda row:int(row['sample_id']))
    truth = np.array([float(row['truth_C']) for row in records])
    state = np.array([int(row['power_class']) for row in records])
    inferred = np.array([int(row['predicted_class']) for row in records])
    assert np.array_equal(state[inferred!=state], [4]) and np.array_equal(inferred[inferred!=state], [7])
    nested = read_csv(D/'targeted/calibration_predictions.csv')
    predictions = []
    for method in ['global','state_offset','state_offset_and_slope']:
        rows = sorted((r for r in nested if r['protocol']=='archived_all110'
                       and r['labels']=='frozen_StageI' and r['method']==method),key=lambda r:int(r['sample_id']))
        assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in records]
        assert np.allclose([float(r['truth_C']) for r in rows],truth)
        predictions.append([float(r['prediction_C']) for r in rows])
    predictions.append([float(r['Cascade']) for r in records])
    return truth,state,np.array(predictions)

def compensation_figure(truth,state,predictions):
    errors = predictions - truth
    mae = np.abs(errors).mean(axis=1)
    assert np.allclose(mae,[.6442938599188,.4057347447501,.3059848431711,.3065763440999],atol=1e-9)
    fig,axes = plt.subplots(2,2,figsize=(7.15,5.30))
    fig.subplots_adjust(left=.092,right=.983,top=.948,bottom=.09,wspace=.32,hspace=.70)
    a,b,c,d = axes.ravel()
    bars = a.bar(range(4),mae,color=METHOD_COLOURS,width=.65,alpha=.94,zorder=3)
    for bar,value in zip(bars,mae):
        a.annotate(f'{value:.3f}',(bar.get_x()+bar.get_width()/2,value),xytext=(0,3),
                   textcoords='offset points',ha='center',fontsize=8)
    a.set(xticks=range(4),xticklabels=['Global','State\noffsets','Offsets\n+ slopes','Stage I\n+ II'],
          ylabel='Temperature MAE (°C)',ylim=(0,.78),yticks=[0,.2,.4,.6])
    format_axis(a,'(a)  Overall compensation effect')
    positions = np.array([0,1,2,3.7,4.7,5.7,7.4,8.4,9.4])
    for ind,colour,marker,label in [(0,RED,'s','Global'),(2,TEAL,'o','Offsets + slopes')]:
        values=[np.mean(abs(errors[ind,state==i])) for i in range(9)]
        b.scatter(positions,values,marker=marker,facecolors=colour if ind==2 else 'white',
                  edgecolors=colour,s=21,linewidth=.95,zorder=4,label=label)
    for j,pos in enumerate(positions):
        b.plot([pos,pos],[abs(errors[0,state==j]).mean(),abs(errors[2,state==j]).mean()],
               color='0.68',lw=1.0,zorder=2)
    b.set(xticks=positions,xticklabels=['−5','0','+5']*3,ylabel='Temperature MAE (°C)',
          xlim=(-.65,10.05),ylim=(0,1.23),yticks=[0,.3,.6,.9,1.2])
    for x,laser in zip([1,4.7,8.4],LASER):
        b.text(x,-.205,f'{laser}% laser',transform=b.get_xaxis_transform(),ha='center',fontsize=7.1)
    b.legend(loc='upper left',fontsize=6.9,ncol=2,columnspacing=.7,handlelength=1.1)
    b.tick_params(axis='x',labelsize=7)
    b.set_xlabel('Microwave setting (dBm)', labelpad=16)
    format_axis(b,'(b)  Compensation by power setting')
    difference=predictions[3]-predictions[2]
    c.axhline(0,color='0.3',ls='--',lw=1.1)
    c.scatter(truth,difference,s=18,edgecolors=TEAL,facecolors='none',lw=.85)
    c.set(xlabel='Reference temperature (°C)',ylabel='Neural − fitted readout (°C)',
          xlim=(38,82),xticks=[40,50,60,70,80],ylim=(-.27,.24))
    c.text(.04,.94,'Mean absolute difference'+f' = {np.abs(difference).mean():.3f} °C',
           fontsize=7.1,transform=c.transAxes,va='top',bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
    format_axis(c,'(c)  Paired readout differences')
    d.plot([38,82],[38,82],color='black',ls='--',lw=1.15,label='1:1 reference')
    d.scatter(truth,predictions[2],s=20,facecolors='none',edgecolors=GREEN,lw=.9,zorder=4)
    d.set(xlabel='Reference temperature (°C)',ylabel='Fitted readout (°C)',xlim=(38,82),ylim=(38,82),
          xticks=[40,50,60,70,80],yticks=[40,50,60,70,80],aspect='equal')
    d.legend(loc='lower right')
    d.text(.05,.94,'MAE = 0.306 °C',transform=d.transAxes,va='top',fontsize=7.4)
    format_axis(d,'(d)  Predicted temperature')
    save_figure(fig,4)

def error_cdf(truth,predictions):
    fig,axis=plt.subplots(figsize=(7.08,2.84))
    fig.subplots_adjust(left=.095,right=.643,bottom=.18,top=.87)
    for prediction,colour,style,label in zip(predictions,METHOD_COLOURS,['-.','--','-',(0,(3.5,1.5))],METHODS):
        sorted_error=np.sort(abs(prediction-truth))
        ecdf=100*np.arange(1,len(truth)+1)/len(truth)
        x=np.r_[0,sorted_error,3.15]
        y=np.r_[0,ecdf,100]
        axis.step(x,y,where='post',color=colour,lw=1.35,ls=style,label=label)
    axis.axvline(.6,color='0.38',ls=':',lw=.95)
    axis.set(xlabel='Absolute temperature error (°C)',ylabel='Cumulative fraction (%)',
             xlim=(0,3.15),ylim=(0,103),xticks=[0,.5,1,1.5,2,2.5,3],yticks=[0,20,40,60,80,100])
    format_axis(axis,'Cumulative temperature error on 110 archived spectra')
    handles,labels=axis.get_legend_handles_labels()
    fractions=(np.abs(predictions-truth)<=.6).mean(axis=1)*100
    legend=axis.legend(handles,[f'{label}  ({frac:.1f}%)' for label,frac in zip(labels,fractions)],
                loc='center left',bbox_to_anchor=(1.03,.50),title='Within 0.6 °C',fontsize=7.7,
                title_fontsize=8.0,handlelength=2.1,labelspacing=.8,borderpad=.65)
    legend._legend_box.align='left'
    save_figure(fig,5)

def ancillary_figures():
    revise_diagram()
    shutil.copy2(F/'source_Figure3.pdf',F/'Figure3.pdf')
    # Preserve supplied noise curves; correct uncertainty/novelty terminology only.
    doc=fitz.open(F/'source_Figure6.pdf');p=doc[0]
    for text,repl in [('Full Model (proposed)','Full-prior regressor'),('zoom: near measured noise floor','zoom: near reference noise'),('Double Lor. (low noise OK, diverges)','Double-L implementation')]:
        for rect in p.search_for(text):
            p.add_redact_annot(rect,fill=(1,1,1));p.apply_redactions(images=0,graphics=0);p.insert_text((rect.x0,rect.y1-2),repl,fontsize=8,fontname='tiro')
    # Vertical ordinate remains vector text after a rotation-aware replacement.
    rects=p.search_for('Mean prediction uncertainty')
    if rects:
        rect=fitz.Rect(0,25,22,260)
        p.add_redact_annot(rect,fill=(1,1,1));p.apply_redactions(images=0,graphics=0)
        p.insert_text((12,246),'Mean prediction SD (degrees C)',fontname='tiro',fontsize=11,rotate=90)
    doc.save(F/'FigureS1.pdf',garbage=4,deflate=True);p.get_pixmap(matrix=fitz.Matrix(1.8,1.8)).save(Q/'FigureS1.png');doc.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quantitative-only',action='store_true',help='Build figures 1, 4 and 5.')
    args=parser.parse_args()
    plt.rcParams.update(DRAW)
    calibration_figure()
    truth,state,predictions=archived_predictions()
    compensation_figure(truth,state,predictions)
    error_cdf(truth,predictions)
    if not args.quantitative_only:
        ancillary_figures()

if __name__=='__main__':
    main()
