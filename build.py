"""Builds site/data.json from Semantic Scholar rosters (s2.json) and Epoch AI ECI scores."""
import json,csv,math,datetime as dt,bisect,sys,re
csv.field_size_limit(10**9)
D=dt.date.fromisoformat
import os
OUT='site' if os.path.isdir('site') else '.'
ECI=sys.argv[1] if len(sys.argv)>1 else 'epoch/epoch_capabilities_index/eci_scores.csv'
s=json.load(open(OUT+'/rosters.json'))
LABS={'OpenAI':('2303.08774:GPT-4 2410.21276:GPT-4o 2412.16720:o1 2601.03267:GPT-5 2508.10925:gpt-oss',''),
'Anthropic':('','2112.00861 2204.05862 2209.07858 2212.08073 2401.05566 2412.14093 2501.18837 2503.10965 2505.05410 2507.21509 2511.18397 2601.04603'),
'Google DeepMind':('2403.05530:Gemini 1.5 2507.06261:Gemini 2.5 2607.02770:Gemma 4',''),
'Meta':('2302.13971:LLaMA 2307.09288:Llama 2 2407.21783:Llama 3',''),
'DeepSeek':('2401.02954:DeepSeek LLM 2405.04434:DeepSeek-V2 2412.19437:DeepSeek-V3 2501.12948:DeepSeek-R1 2512.02556:DeepSeek-V3.2',''),
'Alibaba Qwen':('2309.16609:Qwen 2407.10671:Qwen2 2412.15115:Qwen2.5 2505.09388:Qwen3','')}
EPOCH={'OpenAI':'OpenAI','Anthropic':'Anthropic','Google DeepMind':'Google DeepMind','Meta AI':'Meta','DeepSeek':'DeepSeek','Alibaba':'Alibaba Qwen'}
def tags(t):
    ms=list(re.finditer(r'(\d{4}\.\d{5})(?::)?',t)); return [(m.group(1),t[m.end():(ms[i+1].start() if i+1<len(ms) else len(t))].strip()) for i,m in enumerate(ms)]
papers={}
for lab,(rep,res) in LABS.items():
    for i,n in tags(rep)+[(x,'') for x in res.split()]:
        if i not in s: continue
        p=s[i]; papers[i]={'id':i,'lab':lab,'model':n,'title':p['title'],'date':p['publicationDate'],'cites':p['citationCount'] or 0,'n':len(p['authors'])}
people={}
for i,p in papers.items():
    for a in s[i]['authors']:
        k=a['authorId']
        if not k or a['name'] in ('DeepSeek-AI','A. Mistral','Qwen Team','OpenAI') or re.search(r'\b(Team|DeepSeek-AI)\b',a['name']): continue
        x=people.setdefault(k,{'name':a['name'],'raw':a['citationCount'] or 0,'h':a['hIndex'] or 0,'url':f'https://www.semanticscholar.org/author/{k}','on':[]})
        if i not in x['on']: x['on'].append(i)
# one profile on both a China-based and a US lab's papers is almost always two people with the same name: leave it out
CN={'DeepSeek','Alibaba Qwen'}
mixed=[k for k,x in people.items() if (lambda l:l&CN and l-CN)({papers[i]['lab'] for i in x['on']})]
for k in mixed: del people[k]
for x in people.values():
    # remove the citations of the model reports themselves so shipping a famous model is not counted twice
    x['c']=max(0,x['raw']-sum(papers[i]['cites'] for i in x['on']))
    x['on'].sort(key=lambda i:papers[i]['date'])
def pct(vals):
    v=sorted(vals); return lambda q:(bisect.bisect_left(v,q)+bisect.bisect_right(v,q))/2/len(v)
pc=pct([x['c'] for x in people.values()]); ph=pct([x['h'] for x in people.values()])
def ships(x,before=None): return sum(1 for i in x['on'] if papers[i]['model'] and (before is None or papers[i]['date']<before))
def aura(x,before=None): return 100*(.45*pc(x['c'])+.35*ph(x['h'])+.20*min(sum(1 for i in x['on'] if before is None or papers[i]['date']<before),4)/4)
def team(lab,date,n=30):
    lo=(D(date)-dt.timedelta(days=730)).isoformat(); hi=(D(date)-dt.timedelta(days=14)).isoformat()
    ids={i for i,p in papers.items() if p['lab']==lab and lo<=p['date']<=hi}
    a=sorted((aura(x,hi) for x in people.values() if ids&set(x['on'])),reverse=True)
    if len(a)<10: return None
    top=a[:n]; return sum(top)/len(top)
rows=list(csv.DictReader(open(ECI)))
rel=[{'model':r['Display name'],'lab':EPOCH[r['Organization']],'date':r['date'],'eci':float(r['eci']),'lo':float(r['eci_ci_low'] or r['eci']),'hi':float(r['eci_ci_high'] or r['eci'])} for r in rows if r['Organization'] in EPOCH and r['date']>='2023-01-01']
rel.sort(key=lambda r:(r['date'],-r['eci']))
rows_all=list(rel)
flag=[];best={};seen=set()
for r in rel:
    k=(r['lab'],r['date'])
    if k in seen: continue
    seen.add(k)
    if r['eci']>=best.get(r['lab'],0)-5:
        flag.append(r); best[r['lab']]=max(best.get(r['lab'],0),r['eci'])
def feats(lab,date,hist):
    past=[h for h in hist if h['date']<date]
    mine=[h for h in past if h['lab']==lab]
    if not mine or not past: return None
    prev=max(h['eci'] for h in mine); front=max(h['eci'] for h in past)
    gap=(D(date)-D(max(h['date'] for h in mine))).days/30.4
    # expected gain over the lab's best so far: catch-up to the frontier and months elapsed
    return {'prev':prev,'x':[1,front-prev,min(gap,12)],'aura':team(lab,date)}
def solve(X,y,ridge=1.0):
    n=len(X[0]);A=[[sum(r[i]*r[j] for r in X)+(ridge if i==j and i>0 else 0) for j in range(n)] for i in range(n)];b=[sum(r[i]*t for r,t in zip(X,y)) for i in range(n)]
    for i in range(n):
        for j in range(i+1,n):
            f=A[j][i]/A[i][i];A[j]=[a-f*c for a,c in zip(A[j],A[i])];b[j]-=f*b[i]
    w=[0]*n
    for i in range(n-1,-1,-1): w[i]=(b[i]-sum(A[i][j]*w[j] for j in range(i+1,n)))/A[i][i]
    return w
def row(f,use): return f['x']+([(f['aura']-60)/10] if use else [])
def fit(train,use): return solve([row(f,use) for f,_ in train],[t for _,t in train])
def pred(w,f,use): return f['prev']+sum(a*b for a,b in zip(w,row(f,use)))
done=[]
for r in flag:
    f=feats(r['lab'],r['date'],flag)
    if not f or f['aura'] is None: continue
    done.append((r,f))
tests=[]
for r,f in done:
    tr=[(g,q['eci']-g['prev']) for q,g in done if q['date']<r['date']]
    if len(tr)<15: continue
    wa=fit(tr,True); wb=fit(tr,False)
    tests.append(dict(r,pred=round(pred(wa,f,True),1),base=round(pred(wb,f,False),1),aura=round(f['aura'],1),n=len(tr)))
def stats(key):
    e=[t[key]-t['eci'] for t in tests]; return {'n':len(e),'mae':round(sum(map(abs,e))/len(e),2),'hit3':round(100*sum(abs(x)<=3 for x in e)/len(e),1),'bias':round(sum(e)/len(e),2)}
train=[(g,q['eci']-g['prev']) for q,g in done]
w=fit(train,True); wb=fit(train,False)
# ---- people-only signal: individual X stats ----
import urllib.request,time
TODAY=dt.date.today().isoformat()
S=json.load(open(OUT+'/social.json'))
def profile(h):
    for url in ('https://api.fxtwitter.com/2/profile/','https://api.fxtwitter.com/','https://api.fxtwitter.com/2/profile/'):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url+h,headers={'User-Agent':'Mozilla/5.0 (compatible; aurabench/1.0)'}),timeout=10))['user']
        except Exception as e: err=e; time.sleep(1.5)
    raise err
if os.environ.get('REFRESH'):
    got=failed=0
    for k,v in S.items():
        try:
            u=profile(v['handle'])
            v.update(followers=u['followers'],posts=u.get('statuses',u.get('tweets',v['posts'])),likes=u.get('likes',v['likes']),asof=TODAY); got+=1
        except Exception as e:
            failed+=1; print('kept old',v['handle'],e)
            if failed>=6 and not got: print('::warning::follower source is refusing this runner; kept the last counts'); break
    print('refreshed',got,'failed',failed)
    if got: json.dump(S,open(OUT+'/social.json','w'),indent=0,ensure_ascii=False)
uniq={}
for k,v in sorted(S.items()):
    if k not in people: continue
    h=v['handle'].lower()
    if h not in uniq: uniq[h]=dict(v,keys=[k])
    else: uniq[h]['keys'].append(k)
pf=pct([u['followers'] for u in uniq.values()]); pp=pct([u['posts'] for u in uniq.values()])
for u in uniq.values():
    u['aura']=100*(.8*pf(u['followers'])+.2*pp(u['posts']))
    u['on']=sorted({i for k in u['keys'] for i in people[k]['on']},key=lambda i:papers[i]['date'])
def steam(lab,date):
    lo=(D(date)-dt.timedelta(days=730)).isoformat(); hi=(D(date)-dt.timedelta(days=14)).isoformat()
    ids={i for i,p in papers.items() if p['lab']==lab and lo<=p['date']<=hi}
    a=sorted((u['aura'] for u in uniq.values() if ids&set(u['on'])),reverse=True)
    return sum(a[:10])/len(a[:10]) if len(a)>=3 else None
def front_at(date): return max([h['eci'] for h in flag if h['date']<date],default=None)
data=[]
for r in flag:
    s_=steam(r['lab'],r['date']); fr=front_at(r['date']); m=feats(r['lab'],r['date'],flag)
    if s_ is not None and fr is not None and m: data.append((r,s_,fr,m))
def sfit(tr): return solve([[1,(s-60)/10] for _,s,_,_ in tr],[r['eci']-f for r,_,f,_ in tr])
tests=[]
for r,s_,fr,m in data:
    tr=[d for d in data if d[0]['date']<r['date']]
    if len(tr)<15: continue
    w=sfit(tr); plain=sum(x[0]['eci']-x[2] for x in tr)/len(tr)
    mom=fit([(x[3],x[0]['eci']-x[3]['prev']) for x in tr],False)
    tests.append(dict(r,pred=round(fr+w[0]+w[1]*(s_-60)/10,1),nopeople=round(fr+plain,1),mom=round(pred(mom,m,False),1),aura=round(s_,1),n=len(tr)))
def stats(key):
    e=[t[key]-t['eci'] for t in tests]; return {'n':len(e),'mae':round(sum(map(abs,e))/len(e),2),'hit3':round(100*sum(abs(x)<=3 for x in e)/len(e),1)}
W=sfit(data)
LOCK=OUT+'/locked.json'
if __name__=='__main__':
    front=max(r['eci'] for r in flag)
    locked=json.load(open(LOCK)) if os.path.exists(LOCK) else {}
    if locked.get('method')!='social':
        locked={'locked_on':TODAY,'method':'social','rows':[]}
        for lab in LABS:
            t=steam(lab,TODAY); prev=max(r['eci'] for r in flag if r['lab']==lab)
            locked['rows'].append({'lab':lab,'prev':round(prev,1),'aura':t and round(t,1),'pred':None if t is None else round(front+W[0]+W[1]*(t-60)/10,1),'seen':sorted(r['model'] for r in rows_all if r['lab']==lab)})
        json.dump(locked,open(LOCK,'w'),indent=1)
    for p in locked['rows']:
        new=[r for r in rel if r['lab']==p['lab'] and r['model'] not in p['seen'] and r['date']>locked['locked_on'] and r['eci']>=p['prev']-5]
        if new:
            f0=min(new,key=lambda r:(r['date'],-r['eci'])); p['actual']={'model':f0['model'],'eci':round(f0['eci'],1),'date':f0['date']}
    def person(u,rank):
        path=[]
        for i in u['on']:
            l=papers[i]['lab']
            if not path or path[-1]!=l: path.append(l)
        best=max((people[k] for k in u['keys']),key=lambda x:x['h'])
        return {'r':rank,'n':u['full'],'lab':path[-1],'path':path,'aura':round(u['aura'],1),'handle':u['handle'],'followers':u['followers'],'posts':u['posts'],'likes':u['likes'],'bio':u['bio'],'h':best['h'],'c':best['raw'],'ships':[papers[i]['model'] for i in u['on'] if papers[i]['model']]}
    ranked=[person(u,i+1) for i,u in enumerate(sorted(uniq.values(),key=lambda u:(-u['aura'],-u['followers'])))]
    labs=[]
    for lab in LABS:
        ps=[p for p in papers.values() if p['lab']==lab]
        mine=[p for p in ranked if p['lab']==lab]; t=steam(lab,TODAY)
        labs.append({'lab':lab,'aura':t and round(t,1),'people':len(mine),'followers':sum(p['followers'] for p in mine),'sources':len(ps),'latest':max(p['date'] for p in ps),'top':[[p['n'],p['followers']] for p in sorted(mine,key=lambda p:-p['followers'])[:6]]})
    out={'built':TODAY,'social_asof':min(v.get('asof','2026-12-31') for v in S.values()),'eci_latest':max(r['date'] for r in rel),'people_total':len(ranked),'locked':locked,'labs':labs,
      'models':[{k:t[k] for k in ('model','lab','date','pred','nopeople','mom','aura','n')}|{'eci':round(t['eci'],1),'lo':round(t['lo'],1),'hi':round(t['hi'],1)} for t in tests],
      'stats':{'aura':stats('pred'),'nopeople':stats('nopeople'),'mom':stats('mom')},'aura_weight':round(W[1],3),'people':ranked,
      'papers':sorted(papers.values(),key=lambda p:(p['lab'],p['date']))}
    json.dump(out,open(OUT+'/data.json','w'),separators=(',',':'),ensure_ascii=False)
    print(out['stats'],W,len(ranked)); print([(r['lab'],r['pred'],r['aura']) for r in locked['rows']])
