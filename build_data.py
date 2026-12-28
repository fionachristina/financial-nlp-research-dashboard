"""Generate aggregate-only dashboard inputs from the archived Kaggle results.
Usage: python build_data.py /path/to/financial_nlp_archive.zip
"""
import csv, io, json, zipfile, pathlib, sys, collections, hashlib
root=pathlib.Path(__file__).parent
archive=pathlib.Path(sys.argv[1])
z=zipfile.ZipFile(archive)
assert not z.testzip()
def csvfile(prefix,suffix):
    paths=[n for n in z.namelist() if n.startswith(prefix) and n.endswith(suffix)]
    assert len(paths)==1,paths
    return list(csv.DictReader(io.StringIO(z.read(paths[0]).decode('utf-8-sig'))))
def jfile(prefix,suffix):
    paths=[n for n in z.namelist() if n.startswith(prefix) and n.endswith(suffix)]
    assert len(paths)==1,paths
    return json.loads(z.read(paths[0]))
def writecsv(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
f='02_FinQA_final/official_outputs/finqa_fine_tuning_final/'
s='03_PhraseBank_sentiment/official_outputs/phrasebank_sentiment_final/'
h='05_FinQA_sensitivity/official_outputs/finqa_hyperparameter_sensitivity/'
fp=csvfile(f,'/paired_predictions.csv');sp=csvfile(s,'/paired_predictions.csv')
assert len(fp)==len({r['id'] for r in fp})==1147
assert len(sp)==len({r['id'] for r in sp})==339
def yes(v): return v=='True'
def transitions(rows,k):
    c=collections.Counter((yes(r[k+'_base']),yes(r[k+'_tuned'])) for r in rows)
    return dict(corrected=c[False,True],regressed=c[True,False],both_correct=c[True,True],both_wrong=c[False,False])
ft=transitions(fp,'execution_correct');st=transitions(sp,'correct')
assert ft==dict(corrected=754,regressed=2,both_correct=13,both_wrong=378)
assert st==dict(corrected=123,regressed=4,both_correct=210,both_wrong=2)
fm=csvfile(f,'/metrics.csv');sm=csvfile(s,'/metrics.csv');sc=csvfile(s,'/per_class_metrics.csv');hs=csvfile(h,'/sensitivity_metrics.csv')
for r in fm:
    for label,cond in [('baseline','base'),('fine_tuned','tuned')]:
        assert abs(float(r[label])-sum(yes(x[r['metric']+'_'+cond]) for x in fp)/len(fp))<1e-12
labels=['negative','neutral','positive']
matrices={}
for cond,suffix in [('baseline','base'),('fine_tuned','tuned')]:
    matrix=[[sum(r['gold_base']==g and r['predicted_'+suffix]==p for r in sp) for p in labels] for g in labels]
    assert sum(map(sum,matrix))==339
    matrices[cond]=matrix
    assert sum(matrix[i][i] for i in range(3))==int(next(r['correct'] for r in sm if r['condition']==cond))
complexity=[]
for group in ['one-step','multi-step']:
    rows=[r for r in fp if r['complexity']==group]
    complexity.append(dict(group=group,n=len(rows),baseline_correct=sum(yes(r['execution_correct_base']) for r in rows),fine_tuned_correct=sum(yes(r['execution_correct_tuned']) for r in rows)))
compute=[]
for name,pre in [('FinQA',f),('PhraseBank',s)]:
    t=jfile(pre,'/training_metrics.json')
    b=jfile(pre,'/baseline_compute.json');a=jfile(pre,'/fine_tuned_compute.json')
    unit='question' if name=='FinQA' else 'sentence'
    compute.append(dict(task=name,training_seconds=t['elapsed_seconds'],peak_allocated_gib=t['peak_cuda_gib'],peak_reserved_gib=t['peak_reserved_gib'],optimizer_steps=t['optimizer_steps'],train_examples=t['train_examples'],gpu=t['gpus'][0],baseline_seconds_per_item=b['seconds_per_'+unit],fine_tuned_seconds_per_item=a['seconds_per_'+unit],unit=unit))
new_correct_invalid=sum(not yes(r['execution_correct_base']) and yes(r['execution_correct_tuned']) and not yes(r['valid_base']) for r in fp)
assert new_correct_invalid==693
audit=jfile('02_FinQA_final/posthoc_analysis/','category_counts.json')
ops=csvfile('02_FinQA_final/posthoc_analysis/','FinQA_Operation_Type_Descriptive.csv')
boot=jfile('03_PhraseBank_sentiment/bootstrap_and_independent_split/','PhraseBank_Kaggle_V2_Macro_F1_Bootstrap.json')
assert len(hs)==9 and all(int(r['n'])==100 for r in hs)
conf=[dict(condition=c,actual=g,predicted=p,count=m[i][j]) for c,m in matrices.items() for i,g in enumerate(labels) for j,p in enumerate(labels)]
for name,rows in [('finqa_metrics.csv',fm),('finqa_complexity.csv',complexity),('finqa_operations.csv',ops),('sentiment_metrics.csv',sm),('sentiment_per_class.csv',sc),('sentiment_confusion.csv',conf),('sensitivity_metrics.csv',hs),('compute.csv',compute),('paired_transitions.csv',[{'task':'FinQA',**ft},{'task':'PhraseBank',**st}])]: writecsv(name,rows)
data=dict(finqa=fm,sentiment=sm,per_class=sc,matrices=matrices,complexity=complexity,transitions={'FinQA':ft,'PhraseBank':st},compute=compute,sensitivity=hs,audit=audit,operations=ops,bootstrap=boot,new_correct_invalid=new_correct_invalid,source_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
(root/'data.js').write_text('const DATA='+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n')
print('Verified',len(fp),'FinQA pairs,',len(sp),'sentiment pairs,',len(hs),'sensitivity configurations; aggregate dashboard built.')
