from model import D, read, METHODS
import json
from html import escape
def table(cols, rows):
    head=''.join('<th>'+escape(str(c))+'</th>' for c in cols)
    body=''.join('<tr class="'+('focus' if str(row[0]).startswith('F4') else '')+'">'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def ci(row,k,mult=1,d=4):
    x,l,h=[float(row[k+a])*mult for a in ('','_lo','_hi')]
    return f'{x:+.{d}f} [{l:+.{d}f}, {h:+.{d}f}]'
def pick(rows,**kw):
    a=[r for r in rows if all(r[k]==v for k,v in kw.items())]
    assert len(a)==1
    return a[0]
rank,rev,delta,policy,cases,logs=[read(x+'.csv') for x in ['ranking','review','paired_ranking','paired_review','cases','decisions']]
lock=json.loads((D/'freeze.json').read_text())
assert lock['candidate']=='F4' and json.loads((D/'audit.json').read_text())['passed']
names=dict(B1='M1',B2='Trust Score',B3='CANARY-Pet',B4='M1 + Trust',P1='M1 + full distance',P2='M1 + residual distance',F4='M1 + R-FG',P3='F4 + both distances',Drop='Mean confidence drop',MSP='1 − max probability')
names['B3-HC']='CANARY-Pet · HC'
a="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Phase 5 | Detecting confident errors</title>
<style>
body{background:#f6f5f0;color:#192f3e;margin:0;font:16px/1.55 'Segoe UI',sans-serif}main{max-width:1000px;margin:auto;padding:3% 4% 5%;background:white}h1{font: bold clamp(32px,4.5vw,54px)/1.09 Georgia;letter-spacing:-1px;margin:18px 0 26px}h2{margin:34px 0 10px;border-top:1px solid #c7d6d5;padding-top:17px;line-height:1.22}p{max-width:92ch}aside{border-left:5px solid #06736e;background:#eef8f6;padding:15px 20px;font-size:18px}small,a,b{color:#03665e}small{font-weight:700;letter-spacing:1px}table{border-spacing:0;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:7px 10px;border-bottom:1px solid #d9e3e6;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#1c3746;color:white}.focus{background:#dff3ec;font-weight:600}.scroll{overflow-x:auto;margin:15px 0}.fine{font-size:14px;color:#455f6e}h3{margin:22px 0 0}nav a{margin-right:18px}strong{color:#8d3f20}
@media print{main{padding:0}body{font-size:10pt;background:white}h2,h3{break-after:avoid}.scroll,aside,tr{break-inside:avoid}.scroll{overflow:visible}th,td{font-size:8pt;padding:4px}nav{display:none}*{print-color-adjust:exact}}
</style><main><small>OXFORD-IIIT PET &nbsp; / &nbsp; PHASE 5 &nbsp; / &nbsp; EXPLORATORY STUDY</small>
<h1>High-Confidence Incorrect Prediction Detection Under Distribution Shift</h1>
<aside><b>Freeze F4 for confirmation.</b> Adding two measures of class typicality gave a small, uncertain ranking gain. With 68 reviews, both F4 and P3 caught 61 errors globally. Changing who got reviewed reached five previously missed stable errors at the cost of eight other errors.</aside>
<p>We asked whether a prediction looks unusual for its predicted breed even when that breed has the best relative support. A second question was whether that information changes which errors reach a reviewer.</p>
<nav><a href="#comparison">Paired evidence</a><a href="#cases">Individual cases</a><a href="#results">All four cohorts</a><a href="#methods">Methods and audit</a></nav>
<h2>What changed inside the 68 reviews?</h2>
<p>At JPEG quality 25, 675 predictions reached 90% confidence. Of these, 309 were wrong. A <b>stable</b> prediction kept the same top breed in all 39 probes, regardless of its confidence after each probe. Of 100 stable predictions, 15 were wrong. Stability can be measured before seeing the true label.</p>"""
primary=dict(split='test_jpeg',band='90')
rows=[]
for m in ['B1','F4','P3']:
    for p in ['global','proportional']:
        r=pick(rev,**primary,method=m,policy=p)
        rows.append([m+' · '+p,r['stable_slots'],r['stable_hits'],int(r['hits'])-int(r['stable_hits']),r['hits'],f"{100*float(r['precision']):.1f}%"])
a+=table(['Method · policy','Stable slots','Stable errors','Other errors','All errors','Precision'],rows)
a+='<p>F4 ranked errors better across the cohort than M1, yet M1 caught the most errors in the first 68 global slots among these three methods. F4 ranked stable cases against each other well, but none entered its global list. Reserving ten slots for the stable group moved the review cutoff within that group.</p>'
r=pick(policy,**primary,A='F4_proportional',B='F4_global')
a+=f'<p>For F4, proportional allocation changed stable error recall by <b>{ci(r,"stable_recall",100,2)}</b> percentage points and total error recall by <b>{ci(r,"recall",100,2)}</b> points. Brackets give paired 95% bootstrap intervals.</p>'
a+='<h2 id="comparison">Does typicality add information?</h2><p>Each difference uses the same JPEG ≥90% photos. AP is average precision with errors as positives. The F4 comparison isolates the extra distances in P3.</p>'
rows=[]
for m,b in [('P1','B1'),('P2','B1'),('F4','B1'),('F4','B4'),('P3','B4'),('P3','F4')]:
    for group in ['all','stable']:
        r=pick(delta,**primary,A=m,B=b,group=group)
        rows.append([m+' − '+b,group,ci(r,'AUROC'),ci(r,'AP')])
a+=table(['Difference','Group','Δ AUROC [95% CI]','Δ AP [95% CI]'],rows)
a+='<p>Full-space distance helped the simpler M1 in this cohort. The extra value of adding both distances to F4 remains uncertain. All four overall P3 − F4 AUROC intervals include zero. These comparisons measure predictive performance, without estimating conditional mutual information.</p>'
a+='<h2 id="cases">Which errors reached a reviewer?</h2><p>The five stable errors selected by proportional F4 are shown below. Global ranks start at 1. The global cutoff was 68. Ragdoll_219 was the stable error lost when switching to P3 under the same proportional rule.</p>'
recovered=[r for r in cases if r['split']=='test_jpeg' and r['band']=='90' and r['F4_proportional']=='1']
a+=table(['JPEG photo','Global F4 rank','Global P3 rank','P3 proportional'],[[r['id'],r['rank_F4'],r['rank_P3'],'Caught' if r['P3_proportional']=='1' else 'Missed'] for r in sorted(recovered,key=lambda t:int(t['rank_F4']))])
a+='<h3>Three clean images predicted as Birman</h3><p>Global rank among 1,181 clean predictions at ≥90% confidence. The cutoff was 119. Only Trust Score caught Siamese_240. All eleven methods missed the other two under both policies in this cohort.</p>'
a+=table(['Clean photo','B1','B2','B3','B4','P1','P2','F4','P3'],[[i]+[pick(cases,split='test',band='90',id=i)['rank_'+m] for m in ['B1','B2','B3','B4','P1','P2','F4','P3']] for i in ['Siamese_240','Siamese_228','Ragdoll_228']])
a+='<p>For Siamese_240, the closest remaining Siamese in the density-filtered reference bank was nearer than the closest Birman (197.84 versus 226.11 in raw feature units). Trust Score uses this ratio. F4 compares average cosine support across five neighbours. The full and residual fifth-neighbour distances were at the 46.6th and 74.5th percentiles among correctly classified validation inputs pooled across breeds. Only seven correct Birman validation examples were available. This explains how the scores can disagree. The cause of the classifier’s error remains unknown.</p>'
a+='<h2 id="results">Results by cohort</h2><p>Each review column shows <b>all errors caught / stable errors caught</b>. Stable hits are included in the total. Ranking scores stay the same under either policy. The ≥99% rows are subsets of ≥90%. Clean and JPEG views may share source photos.</p>'
for split,band in [('test_jpeg','90'),('test','90'),('test_jpeg','99'),('test','99')]:
    q=dict(split=split,band=band)
    h=pick(rev,**q,method='F4',policy='proportional')
    a+=f"""<h3>{'JPEG' if split=='test_jpeg' else 'Clean'} ≥{band}%</h3><div class="fine">{h['n']} predictions · {h['errors']} errors · {h['stable_n']} stable predictions including {h['stable_errors']} errors · {h['budget']} reviews · {h['stable_slots']} proportional stable slots</div>"""
    rows=[]
    for m in METHODS:
        row=[m+' · '+names[m]]
        for g in ['all','stable']:
            r=pick(rank,**q,group=g,method=m)
            row.extend([f"{float(r[k]):.4f}" for k in ['AUROC','AP']])
        for p in ['global','proportional']:
            t=pick(rev,**q,method=m,policy=p)
            row.append(t['hits']+' / '+t['stable_hits'])
        rows.append(row)
    a+=table(['Score','AUROC','AP','Stable AUROC','Stable AP','Global','Proportional'],rows)
    a+='<p class="fine">P3 − F4 overall AUROC '+ci(pick(delta,**q,A='P3',B='F4',group='all'),'AUROC')+' · stable AUROC '+ci(pick(delta,**q,A='P3',B='F4',group='stable'),'AUROC')+'</p>'
a+="""
<h2 id="methods">How the study was run</h2>
<p><b>Inputs.</b> We reused the earlier 37-breed classifier with frozen ImageNet SqueezeNet 1.1 features and the fitted head. The reference bank contains 2,019 classifier-training photos. All were classified correctly in sample, so their distribution may be unusually tight. Separate clean detector training and validation sets contributed 380 and 168 eligible photos. The held-out photos have been examined in earlier phases. These results are exploratory.</p>
<p><b>Scores.</b> M1 uses six original and dropout statistics plus flip rate, confidence drop, Jensen–Shannon divergence and logit margin drop for ten transformations averaged over three strengths. Nine joint probes also enter the no-flip flag. F4 adds two support gaps, one per full and foreground view. Each is the strongest alternative breed’s mean top-five cosine similarity minus the predicted breed’s corresponding similarity. P1 and P2 add a fifth-neighbour distance to M1 in the full or residual space. P3 adds both to F4.</p>
<p><b>Selection.</b> Each supervised detector used standardized logistic regression and the same three values of C (0.01, 0.1, 1). At C = 0.1, F4 and P3 tied at 0.87386 clean validation AUROC to numerical precision. The pre-scoring rule chose F4 with 48 features over P3 with 50. Parameters were saved before Phase 5 test scoring. Both review rules remain fixed.</p>
<p><b>Prior methods.</b> <a href="https://arxiv.org/abs/1805.11783">Jiang et al. (2018)</a> motivate B2, negative log Trust Score on raw pooled features after within-class density filtering. B4 adds B2 to M1. We implemented B3 from <a href="https://arxiv.org/pdf/2610.33063#page=8">Shin &amp; Kim (2026), CANARY</a>. Each breed has only 50–55 references. The paper’s 100th neighbour is unavailable, so CANARY-Pet uses the fifth. We removed the first 384 PCA directions from the standardized 512-dimensional head input. The remaining 128 need not be free of class information.</p>
<p>B3 blends validation percentiles of confidence and residual typicality in log space. Five two-way validation splits gave a mean confidence weight of 0.95 using all 496 validation photos (251 correct). B3-HC used 168 eligible photos (125 correct) and weight 0.875. There were 639 and 611 distinct scores among 675 primary photos. Calibration ties follow original row order for review. Full choices are in protocol.md. The comparison concerns these Pet adaptations only.</p>
<p><b>Review and uncertainty.</b> Round 10% of the cohort up. For proportional review, round the stable share of those slots to the nearest integer, half up. Fill each subgroup by risk. The same 39 probes supply the flag even for the simple scores under that policy. Review counts match, while computation and use of annotated masks differ. Intervals are paired percentile estimates from 2,000 photo resamples within each condition, stratified by error for ranking and reranked for review. Fits are fixed. No correction for multiple testing. Sparse stable errors make recall uncertain.</p>
<p><b>Checks.</b> The analysis checked partition IDs, recomputed 1,856 pairs of distances and both CANARY-Pet scores, verified 88 AUROC/AP pairs and matched all 88 review lists by photo ID. These checks start at cached features. They do not establish performance on independent images.</p>
<aside><b>Decision.</b> End feature exploration here. Confirm F4 on untouched photos with an independent architecture and previously unseen corruptions. Evaluate both policies and settle the acceptable trade-off before viewing results. Novelty and operational superiority remain open.</aside>
<p class="fine">The accompanying archive contains the protocol, reference notes, fitted arrays, code, per-photo scores and decisions, complete intervals, and replay checks.</p></main></html>"""
(D/'Phase5.html').write_text(a,encoding='utf8')
