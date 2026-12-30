from stats import D,views,methods,csv,json,np
from html import escape
def rows(file):
    with (D/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def pick(data,**args):
    r=[q for q in data if all(q[k]==str(v) for k,v in args.items())]
    assert len(r)==1,args
    return r[0]
def table(cols,rows):
    head=''.join('<th>'+escape(x)+'</th>' for x in cols)
    body=''
    for row in rows:
        mark='hi' if row[0]=='F4' or row[0]=='F4 · proportional' else ''
        body+='<tr class="'+mark+'">'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>'
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def f(x,scale=1):
    n=float(x)*scale
    if not np.isfinite(n):return '—'
    return f'{n:.4f}' if scale==1 else f'{n:.2f}'
def interval(r,k,s=1):return f(r[k],s)+' ['+f(r[k+'_lo'],s)+', '+f(r[k+'_hi'],s)+']'
def group(a,h):return [t for t in tests if t['arch']==a and t['H']==str(h)]
def verdict(tt):
    flags={t['result'] for t in tt}
    if 'insufficient' in flags:return 'Inconclusive'
    return 'Confirmed' if flags=={'pass'} else 'Not confirmed'
archs={'A':'SqueezeNet 1.1','B':'ResNet-18'}
labels={'clean':'Clean','blur':'Gaussian blur','noise':'Gaussian noise','motion':'Motion blur'}
names={'MSP':'1 − MSP','Drop':'Mean drop','B1':'M1','B2':'Trust','B3':'CANARY-Pet','B4':'M1 + Trust','F4':'F4'}
macro,tests,coverage,review,rank,trade,paired=[rows(x) for x in ['macro','tests','coverage','review','ranking','tradeoff','paired']]
audit=json.loads((D/'audit.json').read_text())
assert audit['passed']
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 6 · External test of F4</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#ecefe9;color:#142e39;font:16px/1.55 'Segoe UI',sans-serif}main{max-width:1100px;background:white;margin:auto;padding:4% 4.5% 6%}
header{border-top:6px solid #116f65;padding-top:20px}h1{font: bold clamp(33px,4vw,51px)/1.08 Georgia;margin:18px 0 24px;letter-spacing:-1px}
h2{border-top:1px solid #bdcfcf;padding-top:20px;margin-top:34px;line-height:1.22}h3{margin-bottom:10px}a,b,small{color:#066559}
aside{padding:18px;background:#e7f5f1;border-left:4px solid #116f65;font-size:18px}.scroll{overflow:auto;margin:10px 0 14px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{border-bottom:1px solid #d9e2dc;padding:8px 10px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#193846;color:white}
.hi{background:#dff3e9;font-weight:bold}p{max-width:95ch}small{font-weight:700;letter-spacing:1px}nav a{margin-right:18px}summary{cursor:pointer;color:#065b53;font-weight:bold}details{margin:12px 0}footer{color:#46616a;font-size:14px}
@media print{main{padding:0}body{background:white;font-size:10pt}th,td{font-size:8pt;padding:3px}.scroll{overflow:visible}nav{display:none}h2,h3{break-after:avoid}.scroll,tr{break-inside:avoid}*{print-color-adjust:exact}}
</style><main><header><small>PHASE 6 &nbsp; / &nbsp; EXTERNAL EVALUATION &nbsp; / &nbsp; AUTOMATIC MASKS</small>
<h1>High-Confidence Incorrect Prediction Detection Under Distribution Shift</h1></header>
<p>The detector flags an incorrect top breed among predictions with at least 90% confidence. A prediction is stable when the label survives all 39 controlled probes. Its probability can change. Reviewers can inspect 10% of eligible predictions, rounded up.</p>
<nav><a href="#rank">Ranking</a><a href="#policy">Review trade-off</a><a href="#coverage">Cohorts</a><a href="#detail">All seven methods</a><a href="#design">Design and audit</a></nav>
<h2>Did the evidence generalize?</h2>"""
page+=table(['Hypothesis','SqueezeNet 1.1','ResNet-18','Both required'],[[f'H6.{i} · '+label]+[verdict(group(a,i)) for a in 'AB']+[verdict(group('A',i)+group('B',i))] for i,label in enumerate(['Overall ranking','Stable ranking','Review trade-off'],1)])
page+='<aside>Only corrupted photos at ≥90% enter the three decisions. Each shift has equal weight. A failure to clear the prespecified threshold leaves that claim unconfirmed. The analysis does not test equivalence.</aside>'
page+='<p>10,291 Tsinghua Dogs images from 21 breeds passed duplicate screening. Both classifiers retain all 37 Oxford outputs. Each architecture and corruption yields a different high-confidence group. Absolute performance across architectures is therefore descriptive.</p>'
page+='<h2 id="rank">How well did detectors rank the errors?</h2><p>Each value is the mean of three separate scores under Gaussian blur, Gaussian noise and motion blur. Brackets give paired-source 95% bootstrap intervals. AP is average precision with wrong predictions as positives.</p>'
for a,title in archs.items():
    page+='<h3>'+title+'</h3>'
    rr=[]
    for m in methods:
        t=pick(macro,arch=a,method=m)
        rr.append([names[m],interval(t,'AUROC'),f(t['AP']),interval(t,'stable_AUROC'),f(t['stable_AP'])])
    page+=table(['Score','AUROC [95% CI]','AP','Stable AUROC [95% CI]','Stable AP'],rr)
    rr=[]
    for m in methods[:-1]:
        t,u=[pick(tests,arch=a,H=h,comparison='F4-'+m) for h in [1,2]]
        rr.append(['F4 − '+names[m],interval(t,'delta'),f(t['lower_bound']),interval(u,'delta'),f(u['lower_bound'])])
    page+=table(['Paired Δ AUROC','All [95% CI]','Lower bound','Stable [95% CI]','Lower bound'],rr)
    r=group(a,2)[0]
    page+=f"<p>{r['unique_error']} distinct photos had a stable error on at least one shift and {r['unique_correct']} had a stable correct prediction. A photo can belong to both sets under different shifts. H6.1 and H6.2 require all six corresponding lower bounds above zero.</p>"
page+='<h2 id="policy">Who reached a reviewer?</h2><p>Global review takes the highest risk scores. Proportional review reserves slots for stable predictions according to their share of the cohort and ranks within each group. The same F4 score drives both policies. Recall changes below are in percentage points.</p>'
rr=[]
for a,title in archs.items():
    t=pick(macro,arch=a,method='F4')
    for k,u in zip(group(a,3),['stable','recall']):
        rr.append([title+' · '+k['comparison'],f(t['g_'+u],100),f(t['p_'+u],100),interval(k,'delta',100),f(k['lower_bound'],100),f(k['threshold'],100),k['result']])
page+=table(['F4 recall','Global %','Quota %','Δ pp [95% CI]','Lower','Must exceed','Decision'],rr)
page+='<p>The overall loss limit of 2 percentage points was chosen before scoring. The lower bound for stable recall change must also exceed zero. The quota can introduce stable hits while displacing other errors.</p>'
for a,title in archs.items():
    rr=[]
    for v in views:
        kw=dict(arch=a,band=90,view=v)
        p,q=[pick(review,**kw,method='F4',policy=pol) for pol in ['global','proportional']]
        t=pick(trade,**kw)
        rr.append([labels[v],p['budget'],p['stable_errors'],p['stable_hits']+' → '+q['stable_hits'],p['hits']+' → '+q['hits'],t['gained'],t['lost']])
    page+='<h3>'+title+' · ≥90%</h3>'+table(['Shift','Reviews','Stable errors','Stable hits','All hits','Gained','Lost'],rr)
page+='<h2 id="coverage">Which photos were eligible?</h2><p>“High” counts all predictions meeting the confidence cutoff. Eligible predictions also have a valid automatic mask. Excluded errors are high-confidence errors outside the mask area rule. The clean view and ≥99% cohorts are descriptive.</p>'
for a,title in archs.items():
    page+='<h3>'+title+'</h3>'
    page+=table(['Condition','Valid masks','High','Excluded errors','Eligible','Errors','Stable','Stable errors'],[[labels[t['view']]+' ≥'+t['band']+'%']+[t[k] for k in ['mask_pass','above_threshold','excluded_errors','eligible','errors','stable','stable_errors']] for t in coverage if t['arch']==a])
page+='<h2 id="detail">All seven methods by condition</h2><p>Each review column gives total hits followed by stable hits in parentheses. Stable hits are part of the total. Complete intervals and paired differences are included in the archive.</p>'
for a,title in archs.items():
    for band in [90,99]:
        for v in views:
            kw=dict(arch=a,band=band,view=v);rr=[]
            for m in methods:
                t,u=[pick(rank,**kw,method=m,group=g) for g in ['all','stable']]
                p,q=[pick(review,**kw,method=m,policy=k) for k in ['global','proportional']]
                rr.append([names[m],f(t['AUROC']),f(t['AP']),f(u['AUROC']),f(u['AP'])]+[r['hits']+' ('+r['stable_hits']+')' for r in [p,q]])
            page+=f"<details><summary>{title} · {labels[v]} ≥{band}% · {p['budget']} reviews</summary>"+table(['Score','AUROC','AP','Stable AUROC','Stable AP','Global','Proportional'],rr)+'</details>'
page+="""<h2 id="design">What was locked and checked?</h2>
<p><b>Source separation.</b> Both partitions of the <a href="https://huggingface.co/datasets/giacomov/tsinghua_dogs">Tsinghua Dogs mirror</a> were reserved for external testing. We removed 55 Oxford matches and 81 within-source matches from 10,427 candidates using RGB hashes and a perceptual hash screen including reflections. This reduces duplication, but same-animal overlap and pretraining exposure cannot be ruled out. Samoyeds and Pomeranians account for about 40% of retained photos.</p>
<p><b>Shift and masks.</b> Clean 96×96 RGB images were blurred with σ=1.2 px, perturbed with Gaussian noise σ=0.04, or blurred horizontally over 7 px. The three versions start from clean. A fixed <a href="https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.lraspp_mobilenet_v3_large.html">LRASPP segmenter</a> supplied cat-or-dog masks only. The eligible area is strictly between 2% and 98%. Mean automatic-mask IoU was 0.673 on 496 Oxford validation photos. External pixel-level accuracy is unknown. Poor masks may selectively remove hard cases. This is a combined domain, mask and image shift.</p>
<p><b>Method transfer.</b> A keeps the archived SqueezeNet classifier, calibration and detectors. B fits a new ResNet-18 head and detectors using only Oxford development splits. Its detector fit used 610 eligible photos and its tuning used 268. Both models use a 46-feature transformation readout (M1). F4 adds the relative support of the strongest alternative versus the prediction using the best five neighbours per breed in full and foreground views. We made no feature changes.</p>
<p><b>Comparators.</b> We matched photos and review slots, not inference cost. <a href="https://arxiv.org/abs/1805.11783">Trust Score</a> uses filtered raw features. <a href="https://arxiv.org/abs/2610.33063">CANARY-Pet</a> uses 5 neighbours because the published 100 exceed the 50–55 references per breed. This compares an adaptation. No general ranking of published methods follows from these data.</p>
<p><b>Decision rules.</b> We used 2,000 matched source-photo bootstrap resamples, reranking and rebuilding quotas each time. The one-sided lower decision bound uses the 1.667th percentile, with a Bonferroni allocation across three conjunctions. Each component must pass for both architectures. The minimum support criteria require 50 distinct errors and 50 distinct correct cases over shifts plus 10 of each per shift in the relevant population. Intervals condition on the fitted models. The protocol was locked locally, without public preregistration.</p>"""
page+=f"""<footer>Audit complete. {audit['metric_pairs']} AUROC/AP pairs and {audit['review_lists']} lists were independently checked. We compared the GPU implementation with the archived SqueezeNet validation run on 168 eligible photos. No top labels or no-flip flags changed. The archive contains the source ledger, protocol, audit and analysis code. No publication-level novelty claim is made.</footer></main></html>"""
(D/'Phase6.html').write_text(page,encoding='utf8')
