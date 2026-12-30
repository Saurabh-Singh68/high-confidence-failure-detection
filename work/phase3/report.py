from common import *
t=read('policies.csv');u=read('bootstrap.csv');s=read('rank_metrics.csv');d=read('test_scores.csv')
def pct(v):return f'{float(v):.1%}'
def num(v):return f'{float(v):.4f}'
def pp(v):return f'{float(v)*100:+.2f}'
def title(r):return ('Clean' if r['split']=='test' else 'JPEG')+' ≥'+r['cutoff']+'%'
def table(cols,rows):
    def row(items,tag):return '<tr>'+''.join('<'+tag+'>'+str(i)+'</'+tag+'>' for i in items)+'</tr>'
    return '<div><table>'+row(cols,'th')+''.join(row(r,'td') for r in rows)+'</table></div>'
main=['A','B','C','proportional']
labels={'A':'A. Global M1','B':'B. Reserved slots','C':'C. Group calibration','proportional':'Proportional allocation','B_balanced':'Balanced recall','global_cal':'Global calibration','MSP':'Confidence only','TTA_drop':'Mean confidence drop','TTA_MSR39':'TTA-MSR39','Trust':'Trust Score','M0':'Original features'}
diagnostics=[]
for r in t:
    if r['policy']!='B':continue
    pool=[x for x in d if x['split']==r['split'] and x['no_flip']=='1' and float(x['confidence'])>=int(r['cutoff'])/100]
    n=int(r['stable_slots'])
    results={key:sum(int(x['error']) for x in sorted(pool,key=lambda y:-float(y[key]))[:n]) for key in ['M1','MSP','TTA_drop','TTA_MSR39','Trust']}
    assert results['M1']==int(r['stable_hits'])
    diagnostics.append(dict(condition=title(r),slots=n,**results))
save('same_slots_exploratory.csv',diagnostics)
parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>High-confidence error detection under distribution shift</title>
<style>body{max-width:1050px;margin:34px auto;padding:0 18px 44px;color:#173146;font:17px/1.55 system-ui}h1,h2{letter-spacing:-.03em;line-height:1.16}h1{font-size:clamp(32px,5vw,48px)}h2{margin-top:34px}small,a{color:#166861}p{max-width:92ch}aside{background:#e3f4ef;border-left:4px solid #186b63;padding:18px}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:7px 10px;white-space:nowrap}tr:nth-child(odd){background:#eef4f6}th{background:#19394e;color:white}td:first-child,th:first-child{text-align:left}div{overflow:auto}details{margin-top:18px}summary{cursor:pointer;background:#eff5f6;padding:12px;font-weight:650}footer{border-top:1px solid #9fbbc7;margin-top:30px;padding-top:12px;font-size:15px}</style>
<small>PHASE 3 / OXFORD-IIIT PET / EXPLORATORY FOLLOW-UP</small>
<h1>Can M1 find more errors without extra reviews?</h1>
<aside><b>The primary comparison did not meet both goals.</b> On JPEG inputs at ≥90% confidence, reserving 16 of 68 reviews for stable labels found two additional stable errors but displaced 15 other errors. Overall hits fell from 64 to 51. Calibration selected exactly the same photos as global M1.</aside>
<p>The target is an incorrect high-confidence breed prediction. A stable label is one that stayed first through 30 single and nine joint transformations. The classifier, M1 detector and transformations stayed fixed. Each policy reviews the same 10% of eligible inputs rounded up. A hit means a wrong prediction sent to review.</p>
<h2>What was fixed using validation?</h2>
<p>Clean validation contained 168 eligible predictions and 43 errors. Only three of the 38 stable predictions were wrong. Global M1 found 12 errors in 17 reviews, all in the flip group. Policy B reserved four slots for stable predictions, finding two there and ten in the flip group. This maximized stable hits without reducing total validation hits. We carried 4/17 of the review budget into every test condition.</p>
<p>C fitted a common positive logistic slope and one stable-group offset on validation only. The fitted log odds were 0.00645 + 0.97766 × logit(M1) − 0.08985 × stable. The negative offset slightly lowered the relative priority of stable predictions. The proportional control assigns slots according to the stable share of eligible photos. Neither policy uses true labels at scoring time.</p>
<h2>Primary confidence band</h2>''']
def policies(rows):
    return table(['Input','Policy','Stable slots / budget','Stable hits','Flip hits','All hits','Recall','Precision'],[[title(r),labels[r['policy']],r['stable_slots']+' / '+r['budget'],r['stable_hits']+' / '+r['stable_errors'],r['flip_hits']+' / '+r['flip_errors'],r['hits']+' / '+r['errors'],pct(r['recall']),pct(r['precision'])] for r in rows])
parts.append(policies([r for r in t if r['cutoff']=='90' and r['policy'] in main]))
parts.append('''<p>Clean B displaced 20 errors and added seven. On JPEG, the 16 removed reviews contained 15 errors. Matching the old total with that split would have required finding all 15 stable errors in 16 slots. Random selection of 16 out of 100 stable predictions would find 2.4 errors on average. M1 found two. In clean data, random selection of 28 from 286 would find 2.45 on average. M1 found seven.</p>
<h2>Secondary band at 99% confidence</h2>''')
parts.append(policies([r for r in t if r['cutoff']=='99' and r['policy'] in main]))
parts.append('''<p>At ≥99% on JPEG, the four stable slots picked Abyssinian_51, pug_26, Siamese_37 and wheaten_terrier_78. All four were errors. A proportional allocation found five stable errors and tied B on total hits. Each confidence band is ranked separately. The ≥99% inputs also occur in the ≥90% pool. These are overlapping analyses.</p>
<h2>Uncertainty in the trade-off</h2>
<p>Change in recall for B minus A in percentage points. Each interval comes from 2,000 paired photo resamples with review lists rebuilt in each draw. Allocation and calibration were held fixed. C and A had identical review lists on all four observed cohorts.</p>''')
parts.append(table(['Input','Recall group','Observed change','95% low','95% high'],[[title(r),r['recall'],pp(r['delta_vs_A']),pp(r['low']),pp(r['high'])] for r in u if r['policy']=='B']))
parts.append('''<h2>How informative is M1 within the stable group?</h2>
<p>Changing who gets a review slot can change access to review. It cannot improve the M1 ordering within a group. These intervals use separate resampling of errors and correct predictions within each stable subgroup. A score of 0.5 corresponds to chance AUROC.</p>''')
parts.append(table(['Input','Errors / stable','AUROC','95% interval','Average precision','Error prevalence'],[[title(r),r['errors']+' / '+r['n'],num(r['auroc']),num(r['auc_low'])+' to '+num(r['auc_high']),num(r['ap']),pct(r['prevalence'])] for r in s if r['score']=='A' and r['group']=='No flip']))
parts.append('''<p>Clean data show useful within-group ordering. For JPEG ≥90%, the interval includes chance. For JPEG ≥99%, the point estimate is higher, but it rests on ten stable errors. This cannot establish that all existing features lack information. Compression into one score may also lose useful distinctions.</p>
<h2>Same slots, different existing scores</h2>
<p>In this additional post hoc diagnostic, each score ranks the same stable pool for B’s reserved slots. Cells count stable errors found. The flip list is unchanged. No score was selected for deployment based on this comparison.</p>''')
parts.append(table(['Input','Slots','M1','Confidence only','Mean drop','TTA-MSR39','Trust'],[list(r.values()) for r in diagnostics]))
parts.append('''<p>On JPEG ≥90%, mean drop found five errors in 16 slots. Even this stronger observed yield would recover only five of the 15 displaced errors. A blanket quota would still reduce total hits.</p>
<details><summary>All budget controls</summary>''')
parts.append(policies(t))
parts.append('''<p>The secondary balanced-recall allocation maximized the mean of validation recalls in the two groups. It reserved 15 of 17 slots and sacrificed many total hits. Confidence only uses one minus the maximum original probability. TTA-MSR39 uses one minus the largest probability averaged over the reference and 39 probes.</p></details>
<details><summary>Calibration and threshold checks</summary><p>Lower Brier score and log loss are better. Reporting the average probability alongside the error rate reveals underestimation of JPEG risk.</p>''')
parts.append(table(['Input','Method','Mean risk','Error rate','Brier','Log loss'],[[title(r),labels[r['method']],pct(r['mean_score']),pct(r['error_fraction']),num(r['brier']),num(r['log_loss'])] for r in read('calibration.csv') if r['group']=='All']))
parts.append('''<p>The validation threshold was chosen to capture at least 95% of validation errors. This separate check has no 10% review limit. The final column describes the test ROC curve and is not a deployment threshold.</p>''')
parts.append(table(['Input','Method','Val. cutoff','Reviews','Test TPR','Test FPR','ROC FPR at 95% TPR'],[[title(r),labels[r['method']],num(r['validation_cutoff']),r['reviewed'],pct(r['tpr']),pct(r['fpr']),pct(r['descriptive_test_ROC_fpr95'])] for r in read('thresholds.csv') if r['method']!='global_cal']))
parts.append('''</details>
<h2>How far the result carries</h2>
<p>Existing M1 test scores matched the replay exactly. An independent sort reproduced all 44 policy lists by photo ID. Omitting one validation photo at a time retained four slots in 162 of 168 fits. This sensitivity check cannot substitute for new data. The original validation set also selected M1 regularization, and the test set inspired this follow-up. Test outcomes are exploratory. Confidence intervals omit validation selection and training variability.</p>
<p>Both conditions use the same underlying test pool and one lightweight frozen model. The group flag requires nine additional probes beyond M1’s 30. All are cached here. Manual foreground masks were available, and some zoom-in probes changed almost nothing. Gains in one band cannot establish transfer to another model, a new corruption or a natural shift.</p>
<footer>Prior work on <a href="https://arxiv.org/abs/2010.14134">group disparities under selective classification</a>, <a href="https://arxiv.org/abs/2006.16705">transformed confidence scores</a> and <a href="https://proceedings.mlr.press/v70/guo17a.html">post hoc calibration</a> motivates these controls. This pilot does not establish novelty.</footer></html>''')
(R/'phase3.html').write_text(''.join(parts),encoding='utf8')
