"""Preserve the supplied white-background Figure 2 geometry and graphics."""
from pathlib import Path
import fitz
R=Path(__file__).resolve().parents[1];F=R/"figures";Q=R/"verification"
def revise_diagram():
    doc=fitz.open(F/'source_Figure2.pdf');p=doc[0]
    for block in p.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:p.add_redact_annot(fitz.Rect(span['bbox']),fill=False)
    p.apply_redactions(images=0,graphics=0)
    p.insert_font(fontname='MSTr',fontfile='C:/Windows/Fonts/times.ttf')
    p.insert_font(fontname='MSTb',fontfile='C:/Windows/Fonts/timesbd.ttf')
    regular_font=fitz.Font(fontfile='C:/Windows/Fonts/times.ttf')
    bold_font=fitz.Font(fontfile='C:/Windows/Fonts/timesbd.ttf')
    def box(rect,text,size=18,color=(.15,.15,.15),bold=False):
        rect=fitz.Rect(rect);font='MSTb' if bold else 'MSTr'
        if rect.height<24 and '\n' not in text:
            ff=bold_font if bold else regular_font
            size=min(size,rect.width/ff.text_length(text,fontsize=1),rect.height/(ff.ascender-ff.descender))
            x=rect.x0+(rect.width-ff.text_length(text,fontsize=size))/2
            p.insert_text((x,rect.y0+ff.ascender*size),text,fontname=font,fontsize=size,color=color)
            return
        while size>=12:
            shape=p.new_shape();res=shape.insert_textbox(rect,text,fontname=font,fontsize=size,color=color,align=1)
            if res>=0:shape.commit();return
            size-=.5
        raise RuntimeError('Diagram label does not fit: '+text)
    box((22,38,208,65),'Measured source spectra',18,(.6,.32,0),True);box((25,70,206,88),'96 files / 95 unique',17)
    box((22,157,208,185),'Spectral augmentation',18,(.6,.32,0),True);box((25,194,208,232),'Calibrated shifts\nNoise and baseline',16)
    box((22,285,108,334),'Training\n50,000',18,bold=True);box((123,285,208,334),'Selection\n5,000',18,bold=True)
    box((20,349,211,369),'Source ancestry audited',15)
    box((24,384,207,421),'Archived training protocol',17,bold=True)
    box((25,445,207,601),'Stage I: cross entropy\nStage II: temp. MSE\nBatch size 128\n\nFrozen weights\n\n5k checkpoint selection',18)
    box((23,649,208,676),'Archived evaluation',18,(.6,.32,0),True);box((24,682,208,715),'110 evaluation spectra',18)
    box((264,32,1136,59),'Stage I: spectrum-based excitation-state identification',20,(.15,.34,.62),True)
    box((270,151,392,180),'400-point spectrum',17)
    box((410,91,550,142),'Normalized shape\nResNet blocks',19)
    box((577,151,684,179),'Shape features',17)
    box((693,90,784,143),'GAP + FC\n9 states',19)
    box((810,151,938,177),'State mapping',17)
    box((953,80,1122,111),'Predicted excitation state',19,(.8,.15,.1),True);box((956,116,1122,153),'Laser / MW setting\nfrom class argmax',17)
    box((261,219,1139,249),'Excitation information: inferred state for compensation; recorded states for controls',19,(.38,.22,.58),True)
    box((274,274,398,321),'Prior features\n16 dimensions',19,(.8,.15,.1))
    box((537,273,648,319),'Prior embedding\nFC: 2 to 16',17)
    for rect,text,col in [((693,274,789,318),'Full prior\nLaser + MW',(.1,.5,.1)),((807,274,905,318),'Laser prior',(.1,.4,.85)),((923,274,1020,318),'MW prior',(.45,.25,.75)),((1040,274,1137,318),'No prior',(1,.4,0))]:box(rect,text,18,col,True)
    box((261,376,1137,394),'Stage II: alternative dual-stream neural temperature readout',16,(.18,.48,.24),True)
    box((275,444,402,513),'Feature fusion\n64 + 32 + 16',19,bold=True)
    box((568,416,711,469),'Normalized shape\n1D CNN + GAP',18)
    box((568,486,711,536),'Raw-spectrum branch\nDense: 400-128-32',17)
    box((933,519,1130,548),'Raw spectral input',18)
    box((263,572,1138,587),'State-conditioned readout: fitted-centre calibration or neural regression',13,(.18,.48,.24),True)
    box((288,608,478,655),'Temperature regressor\n112-64-32-1',19)
    box((637,613,723,651),'T estimate',19,(.8,.15,.1))
    box((844,601,1122,634),'Two temperature readouts',20,(.18,.48,.24),True)
    box((845,639,1121,687),'Double-L + calibration: 0.306 °C\nStage I + II: 0.307 °C',18)
    box((443,704,1006,722),'Principal gain: automatic state-dependent calibration selection',17)
    p.draw_polyline([(1125,131),(1153,131),(1153,660),(1125,660)],color=(.15,.34,.62),width=1.8,dashes='[6 4] 0')
    p.draw_line((1125,660),(1133,656),color=(.15,.34,.62),width=1.8)
    p.draw_line((1125,660),(1133,664),color=(.15,.34,.62),width=1.8)
    p.insert_text((1163,560),'State -> calibration; fitted D -> T',fontname='MSTr',fontsize=12,rotate=90,color=(.15,.34,.62))
    doc.save(F/'Figure2.pdf',garbage=4,deflate=True)
    p.get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(Q/'Figure2.png');doc.close()
