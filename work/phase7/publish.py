from pathlib import Path
import csv, json, hashlib, zipfile, shutil, statistics
from html import escape
P=Path(__file__).resolve().parent
O=P.parents[1]/'outputs'
def read(f):return list(csv.DictReader(open(f,encoding='utf8')))
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def fmt(r,k):return f"{float(r[k]):.4f} [{float(r[k+'_lo']):.4f}, {float(r[k+'_hi']):.4f}]"
def main():
    phase6=read(P.parent/'phase6/macro.csv')
    p7=read(P/'macro.csv')
    heading=['Architecture','Method','Overall AUROC [95% CI]','Stable AUROC [95% CI]']
    tab6=table(heading,[[r['arch'],r['method'],fmt(r,'AUROC'),fmt(r,'stable_AUROC')] for r in phase6])
    tab7=table(heading,[[r['arch'],r['method'],fmt(r,'AUROC'),fmt(r,'stable_AUROC')] for r in p7])
    tab7+='\n\n'+table(['Architecture','Comparison','Overall Δ AUROC','Stable Δ AUROC'],[[r['arch'],r['comparison'],fmt(r,'AUROC'),fmt(r,'stable_AUROC')] for r in read(P/'paired.csv')])
    mask=table(['Architecture','View','Excluded high-confidence','Error rate excluded','Error rate included'],[[r['arch'],r['view'],r['excluded'],f"{100*float(r['excluded_rate']):.1f}%",f"{100*float(r['included_rate']):.1f}%"] for r in read(P/'mask_exclusions.csv') if r['band']=='90'])
    data=read(P/'cost.csv');costrows=[]
    for a in 'AB':
        for n in ['1','32']:
            r=[x for x in data if x['arch']==a and x['batch']==n]
            med=lambda k:statistics.median(float(x[k]) for x in r)
            costrows.append([a,n,*[f'{med(k):.2f}' for k in ['ms_original','ms_mask','ms_probes_and_support','ms_all_readouts','ms_total']],f"{med('ms_total')/int(n):.2f}",f"{max(float(x['peak_allocated_MiB']) for x in r):.1f}"])
    cost=table(['Architecture','Batch','Original ms','Mask ms','Probes/support ms','All readouts ms','Total ms','ms/image','Peak allocated MiB'],costrows)
    text=(P/'manuscript_template.md').read_text(encoding='utf8')
    for key,val in [('PHASE6_TABLE',tab6),('PRIOR_TABLE',tab7),('MASK_TABLE',mask),('COST_TABLE',cost)]:text=text.replace('{{'+key+'}}',val)
    assert '{{' not in text
    (O/'Phase7_manuscript.md').write_text(text,encoding='utf8')
    # Offline browser version, using plain Markdown supported by the installed renderer.
    import markdown
    html=markdown.markdown(text,extensions=['tables'])
    (O/'Phase7_manuscript.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase 7 manuscript</title><style>body{background:#f3f4ef;color:#18333d;font:16px/1.55 Segoe UI,sans-serif;margin:0}main{max-width:1050px;margin:auto;padding:48px;background:white}h1{font: bold 44px/1.12 Georgia}h2{border-top:1px solid #bdcfcf;padding-top:20px;margin-top:32px}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow:auto}th,td{padding:6px 8px;border-bottom:1px solid #c8d9dc;text-align:left}th{background:#173d45;color:white}a{color:#065f57}p{max-width:95ch}@media print{main{padding:0}body{font-size:10pt}table{font-size:8pt}h1{font-size:22pt}}</style><main>'+html+'</main></html>',encoding='utf8')
    for f in ['macro.csv','paired.csv','mask_exclusions.csv','cost.csv','scores.csv','asrs_groups.csv']:
        shutil.copyfile(P/f,O/('Phase7_'+f))
    paths=[f for f in P.iterdir() if f.is_file() and f.suffix in ['.py','.md','.csv','.npz','.json']]
    with zipfile.ZipFile(O/'Phase7_supplement.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in paths:z.write(f,'phase7/'+f.name)
        for f in [O/'Phase7_manuscript.md',O/'Phase7_manuscript.html']:z.write(f,f.name)
    with zipfile.ZipFile(O/'Phase7_supplement.zip') as z:assert z.testzip() is None
    print('Packaged manuscript and supplementary results')
if __name__=='__main__':main()
