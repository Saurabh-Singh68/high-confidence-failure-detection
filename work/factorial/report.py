"""Generate the standalone HTML report using only the standard library."""
import json, csv, html
from pathlib import Path
R=Path(__file__).resolve().parent
def read(f):
    with (R/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def load(f):return json.loads((R/f).read_text())
def fmt(x):return f'{float(x):.4f}' if str(x) else '—'
def table(cols,rows):
    def tr(row,t):return '<tr>'+''.join(f'<{t}>{html.escape(str(x))}</{t}>' for x in row)+'</tr>'
    return '<div class="scroll"><table>'+tr(cols,'th')+''.join(tr(r,'td') for r in rows)+'</table></div>'
m={(r['split'],r['subset'],r['method']):r for r in read('metrics.csv')}
d=read('comparisons.csv');counts=load('counts.json');audit=load('audit.json')
best=load('selection.json')['best']
q=next(r for r in d if r['split']=='test_jpeg' and r['A']=='M2' and r['B']=='M1_strength')
decision='The primary test supports a gain.' if float(q['low'])>0 and float(q['p'])<.05 else ('The primary test supports a loss.' if float(q['high'])<0 and float(q['p'])<.05 else 'The primary test does not establish a gain.')
parts={'test':'Clean','test_jpeg':'JPEG quality 25'}
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Confident errors on Oxford-IIIT Pet</title>
<style>body{font:17px/1.55 system-ui;color:#182c41;max-width:1050px;margin:36px auto;padding:0 20px}h1,h2{line-height:1.18;letter-spacing:-.03em}h1{font-size:clamp(30px,5vw,50px)}h2{margin-top:38px}aside{background:#e1f4ee;border-left:5px solid #147567;padding:18px;font-size:1.12em}small,a{color:#12655e}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px}td,th{padding:7px 10px;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#18364a;color:white}tr:nth-child(odd){background:#eff5f6}.scroll{overflow-x:auto}p{max-width:95ch}footer{margin:35px 0;border-top:1px solid #789;padding-top:14px}</style>
<small>OXFORD-IIIT PET &nbsp; / &nbsp; 37 BREEDS &nbsp; / &nbsp; ONE FROZEN BACKBONE</small>
<h1>Do paired transformations reveal confident errors?</h1>''',
f'''<aside><b>{decision}</b> On JPEG images with confidence ≥90%, M2 minus M1-strength gave ΔAUROC {float(q["delta"]):+.4f} with a paired 95% interval [{fmt(q["low"])}, {fmt(q["high"])}] and two-sided DeLong p = {float(q["p"]):.3g}.</aside>
<p>The positive class is an error on the original input in each condition. A high detector score means a photo should be reviewed first. AUROC measures ranking. AP is average precision for errors. The review budget rounds up to 10% of eligible photos.</p>
<h2>Who was evaluated?</h2>
<p>We trained a 37-breed dropout head on frozen ImageNet SqueezeNet 1.1 features at 96 × 96. Clean classifier training, detector training, validation and test used {", ".join(map(str,audit["split_counts"].values()))} distinct photos respectively. A mask coverage filter excluded 18 photos. Only clean data were used for fitting and selection. JPEG compression came after resizing and before the confidence filter. The clean and JPEG cohorts can differ.</p>''']
rows=[]
for part,label in parts.items():
    info=counts[part]
    for sub,title in [('90','≥90%'),('99','≥99%'),('stable','≥90%, no flips')]:
        r=m[part,sub,'M2']
        rows.append([label,title,f"{info['accuracy']:.1%}",r['n'],r['errors'],f"{int(r['errors'])/max(1,int(r['n'])):.1%}",fmt(m[part,sub,'M1_strength']['AUROC']),fmt(r['AUROC']),r['hits']+'/'+r['reviews']])
out.append(table(['Input','Subset','Full accuracy','Eligible','Wrong','Error rate','M1-str AUROC','M2 AUROC','M2 hits / reviews'],rows))
out.append(f'''<p>No flips means the top class stayed unchanged on 30 single and nine combined probes. The confidence and probability vector may still move. The 99% and no-flip subsets overlap and are descriptive. Classifier confidence is uncalibrated.</p>
<h2>Detector scores at ≥90%</h2><p>Of the baseline shortlist, <b>{best}</b> had the highest clean validation AUROC. The table lists the proposed models first. Each row uses the same eligible images within each column.</p>''')
methods=['M0','M1','M1_strength','M1_equal_calls','Raw_joint','Matched_levels','M2','M2_background','M2_PCA_background']
methods+=sorted({k[2] for k in m}-set(methods))
rows=[]
for name in methods:
    row=[name,fmt(m['val','90',name]['AUROC'])]
    for part in parts:
        r=m[part,'90',name];row+=[fmt(r['AUROC']),fmt(r['AP']),r['hits']+'/'+r['reviews']]
    rows.append(row)
out.append(table(['Detector','Val AUROC','Clean AUROC','Clean AP','Hits / reviews','JPEG AUROC','JPEG AP','Hits / reviews'],rows))
out.append('''<p>M0 uses the original output and dropout. M1 pools single-probe responses. M1_strength keeps all three levels separately. M2 adds signed and absolute brightness × background blur contrasts. Matched_levels uses just the three equal-strength pairs. Raw_joint retains direct joint changes. M1_equal_calls spends nine extra calls on single changes with matched pixel RMS. TTA_MSR39 uses the same views as M2 and ranks by one minus the largest mean probability.</p>
<h2>What does each comparison isolate?</h2>
<p>Compare M2 with M1_strength to test the benefit of adding joint probes and contrasts together. Compare with M1_equal_calls to control for the number of queries and RGB displacement. Compare with Raw_joint to test how the same observations are represented. Only M2 versus M1_strength under JPEG at ≥90% is primary.</p>''')
for part,label in parts.items():
    out.append('<h3>'+label+'</h3>')
    out.append(table(['First','Minus','ΔAUROC','95% low','95% high','DeLong p'],[[r['A'],r['B'],f"{float(r['delta']):+.4f}",fmt(r['low']),fmt(r['high']),f"{float(r['p']):.3g}" if r['p'] else '—'] for r in d if r['split']==part]))
out.append('''<p>Intervals use 2,000 paired resamples stratified by original correctness. Other comparisons are exploratory with unadjusted p-values. Sampling uncertainty conditions on one training run. A wide interval spanning zero permits improvement and deterioration.</p>
<h2>How the interaction was measured</h2><p>For each photo, keep the original class and runner-up fixed. Use both original-class probability and the logit margin. The contrast is <b>Y(AB) − Y(A) − Y(B) + Y(original)</b>. A fall from 99% to 95% and 96% separately predicts 92% additively. Observing 70% yields −22 percentage points. This is an example, separate from the data below.</p>
<p>When original and single responses are retained, the signed interaction and raw joint response can be reconstructed from each other. The absolute value, scaling and regularization can affect the fitted model. A difference between these two detectors cannot prove the contrast creates independent information. Even additive logit changes can produce nonzero probability contrasts through softmax.</p>
<h2>Observed sensitivity on the shifted test set</h2>''')
curves=read('responses.csv')
def response(key,err):
    return next(r for r in curves if r['split']=='test_jpeg' and r['probe']==key and r['error']==str(err))
rows=[]
for i,blur in enumerate([1,2.5,5]):
    for j,light in enumerate([10,25,40]):
        row=[blur,str(light)+'%']
        for e in (0,1):
            v=[float(response(k,e)['confidence_drop']) for k in [f'blur{i}',f'light{j}',f'pair{i}{j}']]
            row+=[f'{100*(v[0]+v[1]-v[2]):+.2f}',f'{100*v[2]:.2f}']
        rows.append(row)
out.append(table(['Blur σ (px)','Dimming','Correct I (pp)','Correct drop (pp)','Wrong I (pp)','Wrong drop (pp)'],rows))
out.append(f'''<p>Entries are means within each outcome. A negative I indicates more confidence loss than the additive prediction on the probability scale. Group means cannot establish how accurately individual errors are ranked.</p>
<h2>Audit and boundaries</h2>
<p>The independent rank calculation verified {audit["auc_checks"]} AUROCs from recorded scores. On the two test conditions combined, {sum(counts[k]['rms_unmatched'] for k in parts)} single controls missed their paired RGB RMS target by more than 0.00001. Equal RMS does not guarantee equal perceptual severity. The strongest zoom-in was effectively unchanged on {counts['test']['zero_zoom']} clean and {counts['test_jpeg']['zero_zoom']} shifted eligible photos because the protected area can reach the image edge.</p>
<p>Hand-labeled trimaps protect the subject and uncertain border during background editing. The context donor is a texture, the object removal is an approximate fill, and translation includes shrinkage. No human verified every transformed label. Only one factor pair, one model, one simulated shift and one training seed were tested. A stronger classifier or a natural shift may give different results.</p>
<footer>Related work includes <a href="https://arxiv.org/abs/1902.00236">Bahat et al. (2019)</a>, <a href="https://arxiv.org/abs/2006.16705">Bahat and Shakhnarovich (2020)</a> and the <a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7552640">ShiftProbe preprint (2026)</a>. See README.md for comparison conditions. <a href="https://www.robots.ox.ac.uk/~vgg/data/pets/">Dataset source</a>.</footer></html>''')
extra=['''<h2>Exploratory checks after seeing the scores</h2>
<p>Adding a background-only probe (+BG) gave a small gain over M2 on both inputs. Adding just foreground-only probability (+FG) also helped even though M2 can reconstruct it from its existing features. Reweighting existing evidence under regularization can therefore improve ranking. The gain from the combined diagnostic cannot be attributed solely to shortcut detection. M1 did not clearly beat the simple mean confidence drop on JPEG. These checks reuse the test data and need independent replication.</p>
<p>The adapted MLP hit the training iteration limit during tuning. Its ranking is inconclusive. No single best external method can be inferred from this pilot.</p>''']
extra.append(table(['Input','Minimum','First','Minus','ΔAUROC','95% low','95% high'],[[parts[r['split']],f"{float(r['cutoff']):.0%}",r['A'],r['B'],f"{float(r['delta']):+.4f}",fmt(r['low']),fmt(r['high'])] for r in read('posthoc_tests.csv')]))
page='\n'.join(out).replace('<footer>','\n'.join(extra)+'<footer>')
(R/'pet-factorial-report.html').write_text(page,encoding='utf8')
