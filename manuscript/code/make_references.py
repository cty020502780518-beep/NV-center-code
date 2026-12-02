"""Generate a numbered reference list in order of first citation from verified metadata."""
import json,re,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def tex(s):
    s=re.sub(r'\s+',' ',html.unescape(re.sub('<[^>]+>','',str(s)))).strip()
    return s.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('–','--').replace('−','-')
def main():
    records=json.loads((ROOT/'data/reference_metadata.json').read_text(encoding='utf8'))
    src=(ROOT/'main.tex').read_text(encoding='utf8'); order=[]
    for group in re.findall(r'\\cite\{([^}]+)\}',src):
        for key in group.split(','):
            key=key.strip()
            if key not in order: order.append(key)
    if set(order)-set(records):raise ValueError(set(order)-set(records))
    out=[r'\begin{thebibliography}{99}',r'\small\setlength{\itemsep}{2pt}']
    for key in order:
        m=records[key]
        if 'manual' in m: entry=m['manual']
        else:
            authors=m.get('author',[])
            names=[]
            for a in authors[:3] if len(authors)>6 else authors:
                initials=' '.join(x[0]+'.' for x in a.get('given','').replace('-',' ').split() if x)
                names.append(tex(initials+' '+a.get('family',a.get('name',''))).strip())
            author=', '.join(names)+(r' \textit{et al.}' if len(authors)>6 else '')
            entry=author+' '+str(m['year'])+' '+tex(m['title'][0])+r' \textit{'+tex(m['container-title'][0])+r'}'
            if m.get('volume'):entry+=r' \textbf{'+tex(m['volume'])+'}'
            pages=m.get('page',m.get('article-number',''))
            if pages:entry+=' '+tex(pages).replace('-','--')
            if m.get('DOI'):entry+=r' (\href{https://doi.org/'+m['DOI']+'}{doi:'+tex(m['DOI'])+'})'
        out.extend([r'\bibitem{'+key+'}',entry+'.'])
    out.append(r'\end{thebibliography}')
    (ROOT/'references.tex').write_text('\n'.join(out)+'\n',encoding='utf8')
    mst=[k for k in order if 'Measurement Science and Technology' in str(records[k].get('container-title',''))]
    (ROOT/'verification/reference_check.json').write_text(json.dumps({'references':len(order),'MST_references':mst,'all_cited':set(order)==set(records)},indent=2),encoding='utf8')
    print('References:',len(order),'MST:',len(mst))
if __name__=='__main__':main()
