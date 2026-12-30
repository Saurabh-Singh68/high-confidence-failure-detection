from scores import *
import base64
perf=read('ranking.csv');rev=read('review.csv');paired=read('paired.csv')
cases=read('stable_errors.csv');support=read('support_summary.csv');nn=read('neighbors.csv');records=read('predictions.csv')
def number(x):return f'{float(x):.4f}'
def ci(r,k):return f"{number(r[k])} [{number(r[k+'_lo'])}, {number(r[k+'_hi'])}]"
def table(cols,rows):
    def tr(data,tag):return '<tr>'+''.join(f'<{tag}>{i}</{tag}>' for i in data)+'</tr>'
    return '<div class="scroll"><table>'+tr(cols,'th')+''.join(tr(a,'td') for a in rows)+'</table></div>'
def photo(n):
    raw=(D/'photos'/(n+'.jpg')).read_bytes()
    return '<figure><img loading="lazy" alt="'+n+'" src="data:image/jpeg;base64,'+base64.b64encode(raw).decode()+'"><figcaption>'+n.replace('_',' ')+'</figcaption></figure>'
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Object-level evidence for high-confidence errors</title>
<style>body{max-width:1100px;margin:36px auto;padding:0 18px 50px;font:17px/1.55 system-ui;color:#163248}h1,h2,h3{line-height:1.18;letter-spacing:-.025em}h1{font-size:clamp(32px,5vw,48px)}h2{margin-top:38px}small,a{color:#096a5d}p{max-width:94ch}aside{background:#e3f3ed;border-left:5px solid #0b7762;padding:18px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}th,td{white-space:nowrap;padding:7px 11px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#163b51;color:white}tr:nth-child(odd){background:#eef4f7}.scroll{overflow-x:auto}summary{cursor:pointer;padding:12px 14px;background:#e9f2f6;font-weight:650;margin:12px 0}.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(146px,1fr));gap:10px}figure{margin:0}img{width:100%;height:140px;object-fit:contain;background:#f3f6f7}figcaption{font-size:13px;text-align:center}footer{padding-top:16px;margin-top:30px;border-top:1px solid #aec3c8;color:#425364}</style>
<small>PHASE 4 / OXFORD-IIIT PET / EXPLORATORY FOLLOW-UP</small>
<h1>Can image features expose a confident mistake?</h1>
<aside><b>Ranking improved, but the primary review target was missed.</b> At ≥90% confidence on JPEG inputs, the combined detector improved stable-subgroup AUROC from 0.6282 to 0.8047. All 68 review slots still went to predictions whose labels changed. The highest-ranked stable error was 194th. The review list found 61 of 309 errors versus 64 for M1.</aside>
<p>The research question remains high-confidence incorrect prediction detection under distribution shift. No new neural network was trained. A single frozen SqueezeNet 1.1 classifier supplied 512-dimensional representations. We tested a full-image disagreement score (R) and a separate foreground score (FG). M1+R-FG includes both. Each review list has the same size in its cohort.</p>
<h2>What the representation says about the three persistent errors</h2>
<p>For each breed, average the cosine similarities of its five nearest training photos. Subtract the predicted breed’s support from the best alternative. Positive R signals disagreement. Across all three clean cases, <b>Birman had the highest mean support in both views</b>. The global five-neighbor vote uses a different set of photos. A breed can lead the class-wise average with fewer than three global votes.</p>''']
targets=['Siamese_240','Siamese_228','Ragdoll_228']
sample=[next(r for r in records if r['id']==key and r['split']=='test') for key in targets]
out.append(table(['Image','View','Birman support','Best alternative','Alt. support','R','Birman votes','True rank'],[[r['id'],'Full' if v=='full' else 'Foreground',number(r[v+'_own']),r[v+'_alt'],number(r[v+'_alt_sim']),number(r[v+'_gap']),str(round(5*float(r[v+'_agree'])))+'/5',r[v+'_true_rank']] for r in sample for v in ['full','fg']]))
out.append('<h3>Global risk ranks, highest risk first</h3><p>The clean ≥90% review list ends at rank 119 of 1,181. Trust alone among these score columns caught Siamese_240 at rank 54. No Phase 4 fusion caught any of the three. This corrects any impression that every baseline missed them all.</p>')
out.append(table(['Photo','M1','Trust','Mean drop','R','M1+R','M1+R-FG'],[[r['id']]+[r['rank_'+m] for m in ['M1','Trust','TTA_drop','R','M1+R','M1+R-FG']] for r in cases if r['split']=='test' and r['cutoff']=='90' and r['id'] in targets]))
out.append('<h3>Inspect the actual neighbors</h3><p>The first photograph in each row is the query. The following five are the nearest training references, in order. Both rows show the original files for identification. Foreground retrieval uses gray-masked embeddings. Breed labels follow the dataset annotations.</p>')
for n in targets:
    out.append('<details'+(' open' if n==targets[0] else '')+'><summary>'+n+'</summary>')
    for v in ['full','fg']:
        r=next(r for r in nn if r['id']==n and r['view']==v and r['split']=='test')
        out.append('<b>'+('Full-image' if v=='full' else 'Foreground')+' neighbors</b><div class="photos">'+photo(n)+''.join(photo(r[f'neighbor_{i}']) for i in range(1,6))+'</div>')
    out.append('</details>')
out.append('''<h2>All stable correct and incorrect predictions</h2>
<p>Each photo has one reference prediction. Stability requires no change of top breed on any of the 39 existing probes. At ≥90%, the clean subgroup contains 261 correct and 25 incorrect predictions. JPEG contains 85 correct and 15 incorrect. A disagreement can point to any competing breed, including an incorrect one.</p>''')
out.append(table(['Input','Outcome','View','R > 0','Share','Median R','Mean vote agreement'],[['Clean' if r['split']=='test' else 'JPEG','Wrong' if r['error']=='1' else 'Correct',r['view'],r['positive']+' / '+r['n'],f"{float(r['rate']):.1%}",number(r['median_R']),f"{float(r['mean_agreement']):.1%}"] for r in support if r['cutoff']=='90']))
out.append('''<h2>Performance under the same 10% review budget</h2><p>AP is average precision for errors. Stable metrics use only the no-flip subgroup. Stable hits count errors on the global list. Quota policies allocate slots within groups and have no separate scalar risk score. B reserves 4/17 of the budget from Phase 3. Proportional allocation matches the stable share of the cohort.</p>''')
for part,t in [('test_jpeg','90'),('test','90'),('test_jpeg','99'),('test','99')]:
    def keep(x):return x['split']==part and x['cutoff']==t
    m={(r['method'],r['group']):r for r in perf if keep(r)}
    a=[r for r in rev if keep(r)]
    title=('Clean' if part=='test' else 'JPEG')+' ≥'+t+'% confidence'
    out.append('<details'+(' open' if t=='90' else '')+'><summary>'+title+' • '+a[0]['budget']+' reviews out of '+a[0]['n']+'</summary>')
    def fmt(key,g,k):return number(m[key,g][k]) if (key,g) in m else '—'
    out.append(table(['Method','AUROC','AP','Stable AUROC','Stable AP','Hits / errors','Stable hits','Recall','Stable recall'],[[r['method']]+[fmt(r['method'],g,k) for g in ['all','stable'] for k in ['AUROC','AP']]+[r['hits']+'/'+r['errors'],r['stable_hits']+'/'+r['stable_errors'],f"{float(r['recall']):.1%}",f"{float(r['stable_recall']):.1%}"] for r in a]))
    out.append('<h3>Paired differences for M1+R-FG</h3>')
    out.append(table(['Versus','Population','Measure','Difference','95% low','95% high'],[[r['B'],r['group'],r['metric'],number(r['delta']),number(r['lo']),number(r['hi'])] for r in paired if keep(r) and r['A']=='M1+R-FG' and (r['metric']=='AUROC' or r['B']=='M1')]))
    out.append('</details>')
out.append('''<h2>Interpretation</h2>
<p><b>H4.1.</b> R alone differentiated stable errors on JPEG ≥90% with AUROC 0.7851 and a 95% bootstrap interval of 0.6596 to 0.8973. Foreground disagreement was less frequent than full-image disagreement among JPEG stable errors. The two views supplied different evidence.</p>
<p><b>H4.2.</b> For the primary cohort, adding full and foreground R to M1 improved the overall ranking over M1, Trust and mean drop. Within the stable subgroup, the gain over mean drop was uncertain. The foreground increment over M1+R was +0.0315 overall and +0.0322 among stable predictions. The latter interval includes zero. Outperforming standalone Trust does not establish conditional value beyond a joint M1 plus Trust model. That additional model was outside the requested configurations.</p>
<p><b>H4.3.</b> On the primary JPEG cohort the combined detector exchanged 29 previously caught errors for 26 others, leaving three fewer hits. The paired recall interval includes zero. On clean ≥90%, it found 96 errors including one stable error versus 80 and zero for M1. At JPEG ≥99%, it found 13 including one stable error. Proportional allocation found 13 including five. Abyssinian_51 ranked 17th with only 16 slots. The stricter band overlaps the main cohort.</p>
<h2>Reproducibility and limits</h2>
<p>Only 2,019 training images entered each bank. Matching used the stored classifier scaler and L2 normalization. Head and encoder hashes remained unchanged. The logistic error readouts used 380 eligible detector-training inputs and 168 clean validation inputs. All selected C = 0.1. The two fusion models append only R, or full and foreground R, to the same M1 features. Ground truth is used for training, evaluation and retrospective interpretation only.</p>
<p>Uncertainty comes from 2,000 paired photo resamples per cohort. Rank metrics preserve the error count. Review intervals rebuild the lists, holding the fitted model fixed. A zero-width interval for a zero hit count is a limitation of empirical resampling. These intervals omit training variability, repeated animal identity and multiple-comparison adjustments.</p>
<p>The foreground uses privileged manual masks. JPEG quality 25 is one simulated shift. Both conditions share photos and earlier phases examined this test set. All findings are exploratory. Agreement with the wrong breed describes this similarity rule and does not establish a failure mechanism.</p>
<footer>Background reading includes <a href="https://arxiv.org/abs/1805.11783">Trust Score</a>, <a href="https://arxiv.org/abs/1803.04765">Deep k-Nearest Neighbors</a> and <a href="https://arxiv.org/abs/2610.33063">CANARY</a>. Source images come from <a href="https://www.robots.ox.ac.uk/~vgg/data/pets/">Oxford-IIIT Pet</a>. The project README details task differences.</footer></html>''')
(D/'phase4.html').write_text(''.join(out),encoding='utf8')
