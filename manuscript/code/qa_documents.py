"""Render every output page and record structural PDF checks."""
from pathlib import Path
import fitz,re,json,hashlib
from PIL import Image,ImageOps,ImageDraw
R=Path(__file__).resolve().parents[1];Q=R/'verification';P=Q/'pages';P.mkdir(exist_ok=True)
def main():
    reports={}
    for name in ['main','supplementary']:
        d=fitz.open(R/f'{name}.pdf');imgs=[];pages=[]
        for i,p in enumerate(d):
            t=p.get_text();pix=p.get_pixmap(matrix=fitz.Matrix(1.4,1.4));path=P/f'{name}_{i+1:02}.png';pix.save(path)
            im=Image.open(path).convert('RGB');im.thumbnail((460,660));thumb=Image.new('RGB',(490,700),'#dddddd');thumb.paste(im,((490-im.width)//2,25));ImageDraw.Draw(thumb).text((15,8),f'{name} page {i+1}',fill='black');imgs.append(thumb)
            outside=[]
            for block in p.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        x0,y0,x1,y1=span['bbox']
                        if x0<-.5 or y0<-.5 or x1>p.rect.width+.5 or y1>p.rect.height+.5:outside.append(span['text'])
            pages.append({'page':i+1,'characters':len(t),'unresolved_marker':'??' in t,'text_outside_page':outside})
        for first in range(0,len(imgs),6):
            subset=imgs[first:first+6];canvas=Image.new('RGB',(980,700*((len(subset)+1)//2)),'#eeeeee')
            for j,im in enumerate(subset):canvas.paste(im,((j%2)*490,(j//2)*700))
            canvas.save(Q/f'{name}_contact_{first+1:02}.png')
        log=(Q/f'build/{name}.log').read_text(encoding='utf8',errors='replace')
        problems=[line for line in log.splitlines() if re.search('Overfull|undefined|Missing character|LaTeX Error',line)]
        reports[name]={'page_count':len(d),'bytes':(R/f'{name}.pdf').stat().st_size,'pages':pages,'log_problems':problems,'sha256':hashlib.sha256((R/f'{name}.pdf').read_bytes()).hexdigest()}
    (Q/'document_check.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
    print({k:{'pages':v['page_count'],'log_problems':v['log_problems'],'unresolved':any(p['unresolved_marker'] for p in v['pages']),'outside':sum(len(p['text_outside_page']) for p in v['pages'])} for k,v in reports.items()})
if __name__=='__main__':main()
