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
    got=failed=0; start=time.time()
    # oldest first, on a time budget: the source is slow or refuses at times, and whatever is missed goes first next run
    for k,v in sorted(S.items(),key=lambda kv:kv[1].get('asof','')):
        if time.time()-start>240: print('time budget reached'); break
        try:
            u=profile(v['handle'])
            if v.get('img') and u.get('avatar_url'): v['img']=u['avatar_url'].replace('_normal.','_400x400.')
            v.update(bio=u.get('description',v.get('bio','')),followers=u['followers'],posts=u.get('statuses',u.get('tweets',v['posts'])),likes=u.get('likes',v['likes']),asof=TODAY); got+=1
        except Exception as e:
            failed+=1; print('kept old',v['handle'],e)
            if failed>=6 and not got: print('::warning::follower source is refusing this runner; kept the last counts'); break
    print('refreshed',got,'failed',failed)
    if got: json.dump(S,open(OUT+'/social.json','w'),indent=0,ensure_ascii=False)
# ---- current job, by fixed rules on the person's own X bio (no model, no hand labelling) ----
ORGS=[('OpenAI',r'open ?ai|oai'),('Anthropic',r'anthropic(?:ai)?'),('Google DeepMind',r'(?:google ?)?deepmind'),('Meta',r'meta(?: ?ai| superintelligence)?|aiatmeta'),('DeepSeek',r'deepseek(?:_ai)?'),('Alibaba Qwen',r'(?:alibaba_)?qwen|alibaba'),
 ('Thinking Machines',r'thinking ?machines|thinkymachines'),('Mistral AI',r'mistral(?: ?ai)?'),('Google',r'google(?:aistudio| ai studio| brain| research)?(?! ?(?:deepmind|scholar))'),('xAI',r'xai'),('Microsoft',r'microsoft(?: ai)?'),('Nvidia',r'nvidia'),('Apple',r'apple'),('Cohere',r'cohere'),('Safe Superintelligence',r'ssi|safe superintelligence')]
PAST=re.compile(r"\b(?:prev(?:ious(?:ly)?)?|past|formerly|former|fmr|ex|before|alum(?:ni|na|nus)?|was|left)\b",re.I)
ALIAS={"periodiclabs":"Periodic Labs","coreauto":"Core Automation","humansand":"Humans&","amilabs":"AMI Labs","mirendil":"Mirendil","uoft":"University of Toronto","carnegiemellon":"Carnegie Mellon","fair":"Meta"}
GENERIC=re.compile(r"(?:\bat | ?@ |(?:CEO|CTO|[Ff]ounder) of |(?:Researcher|researcher|CTO|CEO|[Ff]ounder|Scientist|Engineer|Professor|learning|research)[^@.]{0,25}?(?=@))(@?[A-Z0-9a-z_]*[A-Z0-9_][\w&+-]*(?: [A-Z][\w&+-]*){0,2}|@\w+)")
def job(bio):
    now=[];left=[];other=None;sticky=False
    for line in (bio or '').split('\n'):
        # "Past:" on its own line covers the bulleted lines under it
        if sticky and re.match(r'\s*(-|•|$)',line): past=line; line=''
        else: sticky=False; past=''
        if re.search(r'\b(?:past|previously|prev|formerly|ex)\b\s*:?\s*$',line,re.I): sticky=True
        m=PAST.search(line)
        if m: line,past=line[:m.start()],past+line[m.start():]
        for name,pat in ORGS:
            if re.search(r'(?<![A-Za-z])@?(?:%s)(?![A-Za-z])'%pat,past,re.I): left.append(name)
        for seg in re.split(r'[|;•·/]+|(?<=[a-z\)])\.\s+|⬅️',line):
            found=[]
            for name,pat in ORGS:
                # a company counts as current only when written as a job: @handle, "at X", or leading a phrase
                x=re.search(r'(?:@ ?|\bat |^\s*|, ?|\bco-?founder (?:of )?|\bCEO (?:of )?)(?:%s)(?![A-Za-z])'%pat,seg,re.I)
                if x: found.append((x.start(),name))
            now+=[n for _,n in sorted(found)]
            g=GENERIC.search(seg)
            if g and not other: other=g.group(1).lstrip('@')
    left=[l for l in dict.fromkeys(left) if l not in now]
    if now: return {'now':now[0],'left':left}
    if other: return {'now':ALIAS.get(other.lower(),other),'left':left}
    return {'now':None,'left':left} if left else None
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
def front_at(date): return max([h['eci'] for h in rel if h['date']<date],default=None)
# ---- employee benchmarks: what each person's own credited models scored ----
CREDIT={'2303.08774':'GPT-4 (Mar 2023)','2410.21276':'GPT-4o (May 2024)','2412.16720':'o1','2601.03267':'GPT-5','2508.10925':'gpt-oss-120b',
 '2403.05530':'Gemini 1.5 Pro (May 2024)','2507.06261':'Gemini 2.5 Pro (Jun 2025)','2607.02770':'Gemma 4 31B IT',
 '2302.13971':'LLaMA-65B','2307.09288':'Llama 2-70B','2407.21783':'Llama 3.1-405B',
 '2405.04434':'DeepSeek-V2 (MoE-236B, May 2024)','2412.19437':'DeepSeek-V3','2501.12948':'DeepSeek-R1','2512.02556':'DeepSeek-V3.2',
 '2309.16609':'Qwen-14B','2407.10671':'Qwen2-72B','2412.15115':'Qwen2.5-72B','2505.09388':'Qwen3-235B-A22B'}
BENCH={'GPQA diamond':'GPQA Diamond (science)','MATH level 5':'MATH level 5','OTIS Mock AIME 2024-2025':'AIME math','SimpleBench':'SimpleBench (reasoning)','ARC-AGI-2':'ARC-AGI-2','Aider polyglot':'Aider (coding)','FrontierMath-Tiers-1-3-v2-Private':'FrontierMath','SimpleQA Verified':'SimpleQA (facts)'}
byname={r['Display name']:r for r in rows}
pb=os.path.join(os.path.dirname(ECI),'processed_data_for_eci.csv')
# Scores shown on the page are Epoch's published per-benchmark numbers. The ECI input file rescales some (e.g. guessing-corrects GPQA), so it is only used to find which model versions belong to a name.
FILES={'GPQA diamond':'gpqa_diamond','MATH level 5':'math_level_5','OTIS Mock AIME 2024-2025':'otis_mock_aime_2024_2025','SimpleBench':'simplebench_external','ARC-AGI-2':'arc_agi_2_external','Aider polyglot':'aider_polyglot_external','FrontierMath-Tiers-1-3-v2-Private':'frontiermath_tiers_1_3_v2','SimpleQA Verified':'simpleqa_verified'}
vers={}
for r in csv.DictReader(open(pb)): vers.setdefault(r['Model'],set()).add(r['model_version'])
raw={}
for bkey,fn in FILES.items():
    fp=os.path.join(os.path.dirname(ECI) or '.','..',fn+'.csv')
    if not os.path.exists(fp): continue
    t=list(csv.reader(open(fp)))[1:]
    vals={}
    for r in t:
        try: vals[r[0]]=max(vals.get(r[0],0),float(r[1]))
        except ValueError: pass
    scale=100 if max(vals.values(),default=0)<=1 else 1
    for m,vs in vers.items():
        got=[vals[v]*scale for v in vs if v in vals]
        if got: raw[(m,BENCH[bkey])]=max(got)
M={}
for pid,name in CREDIT.items():
    r=byname.get(name)
    if pid not in papers or not r: continue
    fr=front_at(r['date'])
    M[pid]={'id':pid,'model':name,'lab':papers[pid]['lab'],'date':r['date'],'eci':round(float(r['eci']),1),'edge':None if fr is None else round(float(r['eci'])-fr,1),
            'bench':{b_:round(v,1) for (m,b_),v in raw.items() if m==name}}
ukey={k:u for u in uniq.values() for k in u['keys']}
roster={}
for k,x in people.items():
    u=ukey.get(k)
    key='x:'+u['handle'].lower() if u else k
    p=roster.setdefault(key,{'keys':[],'on':set(),'u':u,'c':0,'h':0,'name':u['full'] if u else x['name']})
    p['keys'].append(k); p['on']|=set(x['on']); p['c']=max(p['c'],x['raw']); p['h']=max(p['h'],x['h'])
cred={k:p for k,p in roster.items() if p['on']&set(M)}
EDGES=sorted(m['edge'] for m in M.values() if m['edge'] is not None); PRIOR=EDGES[len(EDGES)//2]
def track(p,before=None):
    e=[M[i]['edge'] for i in sorted(p['on']) if i in M and M[i]['edge'] is not None and (before is None or M[i]['date']<before)]
    return round((sum(e)+2*PRIOR)/(len(e)+2),9) if e else None
pt=pct([track(p) for p in cred.values() if track(p) is not None]); pn=pct([min(len(p['on']&set(M)),4) for p in cred.values()])
pc2=pct([p['c'] for p in cred.values()]); pf2=pct([u['followers'] for u in uniq.values()])
def rating(p):
    parts=[(.5,pt(track(p)) if track(p) is not None else .5),(.2,pn(min(len(p['on']&set(M)),4))),(.15,pc2(p['c']))]
    if p['u']: parts.append((.15,pf2(p['u']['followers'])))
    return 100*sum(w*v for w,v in parts)/sum(w for w,_ in parts)
def ptrack(lab,date):
    lo=(D(date)-dt.timedelta(days=730)).isoformat(); hi=(D(date)-dt.timedelta(days=14)).isoformat()
    ids={i for i,p in papers.items() if p['lab']==lab and lo<=p['date']<=hi}
    v=sorted((t for p in cred.values() if ids&p['on'] for t in [track(p,hi)] if t is not None),reverse=True)[:30]
    return sum(v)/len(v) if v else None
data=[]
for r in flag:
    t_=ptrack(r['lab'],r['date']); fr=front_at(r['date']); m=feats(r['lab'],r['date'],flag)
    if t_ is not None and fr is not None and m: data.append((r,t_,fr,m))
def sfit(tr): return solve([[1,t/5] for _,t,_,_ in tr],[r['eci']-f for r,_,f,_ in tr],ridge=.1)
tests=[]
for r,t_,fr,m in data:
    tr=[d for d in data if d[0]['date']<r['date']]
    if len(tr)<15: continue
    w=sfit(tr); plain=sum(x[0]['eci']-x[2] for x in tr)/len(tr)
    mom=fit([(x[3],x[0]['eci']-x[3]['prev']) for x in tr],False)
    s_=steam(r['lab'],r['date'])
    tests.append(dict(r,pred=round(fr+w[0]+w[1]*t_/5,1),nopeople=round(fr+plain,1),mom=round(pred(mom,m,False),1),aura=round(t_,1),n=len(tr)))
def stats(key):
    e=[t[key]-t['eci'] for t in tests]; return {'n':len(e),'mae':round(sum(map(abs,e))/len(e),2),'hit3':round(100*sum(abs(x)<=3 for x in e)/len(e),1)}
W=sfit(data)
LOCK=OUT+'/locked.json'
if __name__=='__main__':
    front=max(r['eci'] for r in rel)
    locked=json.load(open(LOCK)) if os.path.exists(LOCK) else {}
    if locked.get('method')!='employee':
        old=[{k:v for k,v in locked.items() if k!='history'}] if locked else []
        locked={'locked_on':TODAY,'method':'employee','history':locked.get('history',[])+old,'rows':[]}
        for lab in LABS:
            t=ptrack(lab,TODAY); prev=max(r['eci'] for r in flag if r['lab']==lab)
            locked['rows'].append({'lab':lab,'prev':round(prev,1),'aura':None if t is None else round(t,1),'pred':None if t is None else round(front+W[0]+W[1]*t/5,1),'seen':sorted(r['model'] for r in rows_all if r['lab']==lab)})
        json.dump(locked,open(LOCK,'w'),indent=1)
    for p in locked['rows']:
        new=[r for r in rel if r['lab']==p['lab'] and r['model'] not in p['seen'] and r['date']>locked['locked_on'] and r['eci']>=p['prev']-5]
        if new:
            f0=min(new,key=lambda r:(r['date'],-r['eci'])); p['actual']={'model':f0['model'],'eci':round(f0['eci'],1),'date':f0['date']}
    mids=sorted(M,key=lambda i:M[i]['date'])
    links=json.load(open(OUT+'/links.json'))
    def person(p):
        path=[]
        for i in sorted(p['on'],key=lambda i:papers[i]['date']):
            l=papers[i]['lab']
            if not path or path[-1]!=l: path.append(l)
        t=track(p); got=[i for i in mids if i in p['on']]
        order_=[q['id'] for q in sorted(papers.values(),key=lambda q:(q['lab'],q['date']))]
        o={'n':p['name'],'path':path,'s':round(rating(p),1) if got else None,'t':None if t is None else round(t,1),'m':[mids.index(i) for i in got],'c':p['c'],'h':p['h'],'k':p['keys'][0]}
        u=p['u']
        last=max((papers[i] for i in p['on']),key=lambda q:q['date'])
        o['lp']=[last['lab'],last['date']]
        o['pp']=sorted((order_.index(i) for i in p['on']),key=lambda j:papers[order_[j]]['date'],reverse=True)
        if u:
            h=u['handle']; L=links.get(h) or {}
            o['x']={'at':h,'f':u['followers'],'p':u['posts'],'l':u['likes'],'bio':u.get('bio') or L.get('bio')}
            if L.get('links'): o['links']=L['links']
            if u.get('img'): o['img']=u['img']
            c=job(u.get('bio') or L.get('bio'))
            if c: o['now']=c['now']; o['left']=c['left']
        return o
    ranked=sorted((person(p) for p in cred.values()),key=lambda o:(-o['s'],-o['c']))
    for i,o in enumerate(ranked): o['r']=i+1
    # rank one year ago: same formula, using only models scored by then (citations and followers have no history, so today's are used)
    cut=(D(TODAY)-dt.timedelta(days=365)).isoformat()
    old={k:p for k,p in cred.items() if any(i in M and M[i]['date']<cut for i in p['on'])}
    ot=pct([track(p,cut) for p in old.values() if track(p,cut) is not None])
    def rating_at(p):
        t=track(p,cut)
        parts=[(.5,ot(t) if t is not None else .5),(.2,pn(min(sum(i in M and M[i]['date']<cut for i in p['on']),4))),(.15,pc2(p['c']))]
        if p['u']: parts.append((.15,pf2(p['u']['followers'])))
        return 100*sum(w*v for w,v in parts)/sum(w for w,_ in parts)
    was={p['keys'][0]:i+1 for i,p in enumerate(sorted(old.values(),key=lambda p:(-round(rating_at(p),1),-p['c'])))}
    for o in ranked: o['d']=was[o['k']]-o['r'] if o['k'] in was else None
    def steps(rs):
        out_=[];best=0
        for q in sorted(rs,key=lambda q:(q['date'],q['eci'])):
            if q['eci']>best:
                best=q['eci']
                if out_ and out_[-1][0]==q['date']: out_.pop()
                out_.append([q['date'],round(best,1),q['model']])
        return out_
    frontier=steps(rel); labseries={lab:steps([q for q in rel if q['lab']==lab]) for lab in LABS}
    others=sorted((person(p) for k,p in roster.items() if k not in cred and p['u']),key=lambda o:-o['x']['f'])
    labs=[]
    for lab in LABS:
        ps=[p for p in papers.values() if p['lab']==lab]; t=ptrack(lab,TODAY)
        labs.append({'lab':lab,'aura':None if t is None else round(t,1),'credited':sum(o['path'][-1]==lab for o in ranked),'sources':len(ps),'latest':max(p['date'] for p in ps),'top':[o['n'] for o in ranked if o['path'][-1]==lab][:6]})
    out={'v':7,'frontier':frontier,'labseries':labseries,'checked':min(v.get('asof','2026-12-31') for v in S.values()),'all':[{'model':r['model'],'lab':r['lab'],'date':r['date'],'eci':round(r['eci'],1),'lo':round(r['lo'],1),'hi':round(r['hi'],1),'bench':{b_:round(v,1) for (m,b_),v in raw.items() if m==r['model']}} for r in sorted(rel,key=lambda r:(r['date'],r['model']))],'built':TODAY,'social_asof':min(v.get('asof','2026-12-31') for v in S.values()),'eci_latest':max(r['date'] for r in rel),'locked':{k:v for k,v in locked.items() if k!='history'},'labs':labs,
      'credits':[M[i] for i in mids],'ranked':ranked,'others':others,
      'models':[{k:t[k] for k in ('model','lab','date','pred','nopeople','mom','aura','n')}|{'eci':round(t['eci'],1),'lo':round(t['lo'],1),'hi':round(t['hi'],1)} for t in tests],
      'stats':{'aura':stats('pred'),'nopeople':stats('nopeople'),'mom':stats('mom')},
      'papers':sorted(papers.values(),key=lambda p:(p['lab'],p['date']))}
    json.dump(out,open(OUT+'/data.json','w'),separators=(',',':'),ensure_ascii=False)
    print(out['stats'],W,len(ranked),len(others),len(M)); print([(r['lab'],r['pred'],r['aura']) for r in locked['rows']]); print([(m['model'],m['eci'],m['edge'],len(m['bench'])) for m in out['credits']])
    print([(o['n'],o['s'],o['t'],o['path'][-1]) for o in ranked[:12]])
