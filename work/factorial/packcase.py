from pathlib import Path
import csv,html,base64,shutil,zipfile,hashlib
import numpy as np
R=Path(__file__).resolve().parent
D=R.parents[1]/'outputs'
O=D/'pet_recurrence'
A=O/'Abyssinian_51'
def read(path):
    with (O/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def img(path):
    typ='jpeg' if path.endswith('jpg') else 'png'
    return '<img alt="'+path+'" src="data:image/'+typ+';base64,'+base64.b64encode((O/path).read_bytes()).decode()+'">'
def table(cols,rows):
    def tr(fields,t):return '<tr>'+''.join('<'+t+'>'+str(s)+'</'+t+'>' for s in fields)+'</tr>'
    return '<div class="wrap"><table>'+tr(cols,'th')+''.join(tr(row,'td') for row in rows)+'</table></div>'
def pct(x):return f'{float(x):.4%}'
def name(r):return r['split']+'_'+r['image']+'/'
stable=read('no_flip_errors.csv')
summary=read('counts.csv')
cases=read('Abyssinian_51/distributions.csv')
allerrors=read('all_errors.csv')
assert len(cases)==51 and len(stable)==40 and len(set(r['image'] for r in stable))==35
assert len(read('responses.csv'))==40*40
for k in summary:
    cut=float(k['cutoff'])
    a=[r for r in allerrors if r['split']==k['split'] and float(r['initial'])>=cut]
    assert len(a)==int(k['errors']) and sum(int(r['flips'])==0 for r in a)==int(k['no_flip_errors'])
    assert sum(float(r['min_original_class_p'])>=cut for r in a)==int(k['strict_errors'])
prior=D/'abyssinian51'/'Abyssinian_51_case'
for f in ['Abyssinian_51.jpg','clean.png','jpeg25.jpg','trimap.png','label_records.txt','Abyssinian_51_probabilities.csv','Abyssinian_51.xlsx']:
    shutil.copyfile(prior/f,A/f)
assert (A/'Abyssinian_51.jpg').read_bytes()==(O/'Abyssinian_51.jpg').read_bytes()
old=read('Abyssinian_51/Abyssinian_51_probabilities.csv')
for r in cases:
    orig=next((z for z in old if z['probe']==('jpeg25' if r['probe']=='reference' else r['probe'])),None)
    if orig is None:
        assert r['role']=='auxiliary';continue
    assert all(abs(float(r[k])-float(orig[k]))<1e-12 for k in r if k.startswith('p_'))
    assert r['top1']==orig['top_1'] and r['correct_rank']==orig['abyssinian_rank']
code=O/'replay'
code.mkdir(exist_ok=True)
for file in ['recurrence.py','prepare.py','probes.py','requirements.txt','collect.py']:
    shutil.copyfile(R/file,code/file)
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Persistent prediction errors on Oxford-IIIT Pet</title>
<style>body{max-width:1040px;margin:35px auto;padding:0 16px;color:#152e42;font:17px/1.55 system-ui}h1,h2{line-height:1.15;letter-spacing:-.03em}h2{margin-top:32px}aside{padding:15px;background:#e2f5ee;border-left:4px solid #007554}table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}th{background:#183d50;color:white}td,th{text-align:right;padding:7px 10px}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f1f6f8}.wrap{overflow:auto}img{max-width:150px;max-height:116px;display:block;margin:auto}small{color:#08665e}p{max-width:95ch}summary{cursor:pointer;font-weight:650;padding:12px;background:#e6f1f3}details{margin:12px 0}</style>
<small>OXFORD-IIIT PET / FROZEN SQUEEZENET 1.1 / 37 BREEDS</small>
<h1>When a wrong prediction survives every transformation</h1>
<aside>On clean inputs, three wrong predictions stayed above 90% confidence on all 39 probes. All three predicted Birman. Under JPEG compression, 15 errors kept the same label, but each fell below 90% at least once.</aside>
<p>The denominator is the number of errors above the starting confidence cutoff. The last column requires the same wrong class to retain that cutoff on every probe. The 99% group is a subset of the 90% group.</p>''']
out.append(table(['Input','Cutoff','Eligible','Wrong','No flip','No flip / wrong','Always above cutoff*'],[['Clean' if r['split']=='test' else 'JPEG 25',f"{float(r['cutoff']):.0%}",r['eligible'],r['errors'],r['no_flip_errors'],f"{float(r['no_flip_fraction']):.1%}",r['strict_errors']] for r in summary]))
out.append('''<p>* The cutoff is inclusive. The two conditions share the same test pool. Five photos qualify as label-stable errors under both conditions, giving 35 distinct photo IDs across 40 records at the 90% cutoff. A photo ID does not establish a distinct animal.</p>
<h2>Three errors that stayed above 90%</h2><p>The originals and the lowest-confidence inputs are shown together. These are cat breed confusions. The cat faces are visible, but a photograph alone cannot independently establish a breed. Labels follow the official test annotations.</p>''')
strong=[r for r in stable if float(r['minimum'])>=.9]
out.append(table(['Photo ID','Original','Weakest probe','Prediction','Initial','Minimum','Probes ≥99%'],[[r['image'],img(r['image']+'.jpg'),img(name(r)+r['minimum_probe']+'.png')+r['minimum_probe'],r['prediction'],pct(r['initial']),pct(r['minimum']),r['probes_ge99']] for r in strong]))
out.append('''<p>For Siamese_240, the lowest probability of Birman was 98.6360% after a 45% contrast reduction. On the JPEG version of that same photo, Birman still won all 39 times but its minimum confidence fell to 71.27%.</p>
<h2>Does the gray-background pattern recur?</h2>
<p>We checked whether the annotated breed gained probability at every step from JPEG to one-third, two-thirds and full gray, while the initially incorrect label stayed top-ranked across all 39 probes. Four of the 15 JPEG cases met this exploratory condition. The size of the gain varied greatly.</p>''')
gray=[r for r in stable if r['split']=='test_jpeg' and int(r['true_rises_each_gray_step'])]
out.append(table(['Photo ID','JPEG','Full gray','Wrong top class','True P, JPEG','Mild','Moderate','Full'],[[r['image'],img(name(r)+'reference.png'),img(name(r)+'neutral2.png'),r['prediction']]+[pct(r[k]) for k in ('true_reference','true_grey_mild','true_grey_moderate','true_grey_strong')] for r in gray]))
out.append('''<p>The correct label is used only for this retrospective analysis. Three zoom-in settings produced negligible pixel changes for each photo above. The probes are repeated measurements on one input. Neither these cases nor the shared Birman prediction explain the cause of the errors.</p>
<h2>Abyssinian_51 in detail</h2><p>The 96 × 96 JPEG reference anchors the 30 single and 9 combined probes. The 11 auxiliary views are outside the stability count. Probabilities are model outputs. The object-removal view is diagnostic only.</p>''')
for k,title in [('reference','JPEG reference'),('single','Single transformations'),('joint','Combined transformations'),('auxiliary','Additional controls and diagnostics')]:
    out.append('<details'+(' open' if k=='reference' else '')+'><summary>'+title+'</summary>')
    out.append(table(['Probe','Input','Parameters','Top breed','Confidence','P(Abyssinian)','True rank'],[[r['probe'],img('Abyssinian_51/'+r['probe']+'.png'),r['parameters'],r['top1'],pct(r['confidence']),pct(r['correct_p']),r['correct_rank']] for r in cases if r['role']==k]))
    out.append('</details>')
out.append('''<h2>How the records were checked</h2><p>All high-confidence errors in the two held-out conditions were screened. For each of the 40 no-flip records, the reference and all 50 saved views were replayed with the original model. All top predictions matched, and the maximum probability discrepancy was below 0.000002. Both official annotation files agreed on the photo labels. This is a descriptive reanalysis of one model and one simulated shift.</p></html>''')
(O/'index.html').write_text(''.join(out),encoding='utf8')
shutil.copyfile(O/'index.html',D/'pet_recurrence.html')
(O/'README.md').write_text("""# Oxford-IIIT Pet failure audit
Open index.html locally. All figures are embedded. The clean and JPEG splits share the same test pool and exclude inputs below 90% confidence. No additional classifier or detector was fitted for this analysis.

- counts.csv includes descriptive 95% Wilson intervals for proportions of initially high-confidence errors in each condition, assuming independent photos within a condition. These intervals exclude training variability and possible correlations between photos of the same pet. Do not treat clean and JPEG as independent samples.
- all_errors.csv contains 631 condition-specific error records. no_flip_errors.csv contains the 40 whose original wrong class was retained on all 39 probes. responses.csv gives 40 rows per such record, including the reference. Scores are fractions. The true breed is only available for retrospective analysis.
- Abyssinian_51 contains the original and the clean and JPEG inputs, 39 probe PNGs, 11 auxiliary PNGs, the mask and annotations, the prior workbook and the new distributions.csv with parameters and all 37 probabilities. inputs.npz stores the exact float32 arrays before encoder normalization, the donor texture and the protected mask. PNGs are rounded previews. The projection of a gray background is a linear blend toward RGB 0.5. The donor location is in donor.txt. The code in probes.py defines every operation, including the auxiliary brightness controls and geometric sampling. Probe IDs ending in 0, 1 and 2 indicate increasing strength. For pairij, i is blur strength and j is dimming strength.
- Selected additional photos have folders with the reference and 39 views. All images in these folders come from the existing experiment. Some zoom-in probes are effectively unchanged because the animal reaches the frame edge. The gray-step pattern was specified after seeing Abyssinian_51 and is exploratory.
- The replay folder includes the analysis and original code. To reproduce from the existing project, put recurrence.py beside the original experiment scripts and run it in that environment with pets.npz, head.npz, test.npz, test_jpeg.npz, both Oxford archives and the pretrained weights. The script writes the numeric results and images. The original dataset archives are not included.
""",encoding='utf8')
z=shutil.make_archive(str(D/'pet_recurrence'),'zip',root_dir=O)
with zipfile.ZipFile(z) as bundle:
    assert bundle.testzip() is None
    print('verified',len(bundle.namelist()),Path(z).stat().st_size)

