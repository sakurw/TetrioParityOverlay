"""Trust classes and 90% ranges of the shown values (ContinuationReliability) against exactly solved positions.
    reliability_truth.py pool        every solved tall state (exact-labels/labels-audit.npz, w-labels-audit.npz) -> results/m2/reliability-truth/pool.npz, pool49.bin
    then, per model (D = app-model-D, W = app-model), with ContinuationRuntime.Bench:
      reliability-check <model> results/m2/truth-audit/states49.bin results/m2/reliability-truth/check-<M>.tsv     the 444 states of the truth audit, 80 ms as shown
      reliability-dump  <model> results/m2/reliability-truth/pool49.bin results/m2/reliability-truth/dump-<M>.tsv   the pool, full search
    reliability_truth.py report      -> results/reliability-truth-20261223.json
All states are old training-split positions; replays from 2026-12-15 on are not used. No game of the pool was used to fit the classes. Errors: shares of values, standard
error over whole games. The 444 states were chosen because some exact P_n lies in .02 - .98, so their shares are higher than for tall positions in general; the pool
was not chosen by the answer, but only solved values (P_1 - P_3) count."""
import json
import os
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import reliability_fit as Q      # noqa: E402


def pool():
    M='results/m2/'; L=M+'exact-labels/'; O=M+'reliability-truth/'
    after=lambda g,p:(g&~(1<<p)) or 127
    before=lambda g,p:(1<<p) if g==127 else g|(1<<p)
    R=dict(np.load(L+'labels-audit.npz')); W=dict(np.load(L+'w-labels-audit.npz')); v10=set(np.load(L+'labels-v10.npz')['row'].tolist())
    S=[]
    for i in range(len(R['rows'])): S.append((R['rows'][i],int(R['hold'][i]),R['win'][i].astype(int),int(R['bag'][i]),0,int(R['row'][i]),int(R['row'][i]) in v10,R['lo'][i],R['hi'][i],bool(R['undecided'][i])))
    rng=np.random.default_rng(20261223)
    for i in range(len(W['rows'])):
        if W['hold'][i]>=8: continue
        ok=[r for r in range(7) if int(W['bag'][i])>>r&1 and np.isfinite(W['plo'][i,:,r]).all()]
        r=int(rng.choice(ok)); S.append((W['rows'][i],int(W['hold'][i]),np.array(list(W['q'][i])+[r]).astype(int),after(int(W['bag'][i]),r),1,int(W['row'][i]),False,W['plo'][i,:,r],W['phi'][i,:,r],True))
    P={c:k for k,c in enumerate('ijlostz')}; ids={}; game=[]
    for line in open(M+'boards_full.jsonl',encoding='utf-8'):
        e=json.loads(line); g=ids.setdefault(e['id'],len(ids)); r=list(e['rows'])
        while r and r[-1]==0: r.pop()
        if len(r)>20 or any(v<0 or v>=1023 for v in r) or len(e['next'])<5: continue
        game.append((g,P[e['cur']],sum(1<<P[c] for c in e['bag_rem']),[P[c] for c in e['next'][:5]]))
    n=len(ids); del ids
    test=set(np.random.default_rng(1).permutation(n)[:max(n//8,1)].tolist()); tr=[]
    for g,cur,rem,nx in game:
        b,ok=rem|(1<<cur),True
        for p in [cur]+nx: ok&=bool(b>>p&1); b=after(b,p)
        if ok and g not in test: tr.append(g)
    tr=np.array(tr); assert len(tr)==len(np.load(M+'m6-netstudy/real.npz')['train_rows'])
    gg=tr[[s[5] for s in S]]; ren={g:k for k,g in enumerate(rng.permutation(np.unique(gg)))}; N=len(S); b=np.zeros((N,49),np.uint8); bf=[]
    for s in S:
        g=s[3]
        for p in s[2][:0:-1]: g=before(g,int(p))
        bf.append(g)
    b[:,:40]=np.ascontiguousarray(np.array([s[0] for s in S],np.uint16)).view(np.uint8).reshape(N,40); b[:,40]=[s[1] for s in S]; b[:,41:47]=[s[2] for s in S]; b[:,47]=[s[3] for s in S]; b[:,48]=bf
    a=dict(np.load(M+'truth-audit/audit.npz')); key={x.tobytes() for x in np.fromfile(M+'truth-audit/states49.bin',np.uint8).reshape(-1,49)}; tg=set(); 
    arow=tr[a['row']]; tg={ren[g] for g in np.unique(arow) if g in ren}
    o=rng.permutation(N); b.astype(np.uint8)[o].tofile(O+'pool49.bin'); A=lambda k:np.array([s[k] for s in S])[o]
    c=np.array([ren[g] for g in gg])[o]; np.savez(O+'pool.npz',rows=A(0),src=A(4),in_v10=A(6),lo=A(7),hi=A(8),und=A(9),game=c,audit_game=np.isin(c,list(tg)),audit_state=np.array([x.tobytes() in key for x in b[o]]))
    z=np.load(O+'pool.npz'); print(N,'games',len(ren),'in audit games',z['audit_game'].sum(),'audit states',z['audit_state'].sum(),'unseen',(~z['in_v10']).sum(),'exact',(z['hi']-z['lo']<=1e-5).sum(0))


def load(f):
    t=np.loadtxt(f); t=t[np.argsort(t[:,0])]; return t[:,1:21:4],t[:,2:21:4].astype(int),t[:,3:21:4],t[:,4:21:4],t[:,21]
def se(x,g):  # share and clustered SE
    x=np.asarray(x,float); m=x.mean(); r=np.bincount(g,x-m,minlength=g.max()+1); k=len(np.unique(g)); return m,float(np.sqrt((r**2).sum()*k/max(k-1,1))/len(x))
def report(V,K,lo,hi,truth,use,g,name,verbose=False):
    out={}
    for cn,ks in (('A proven',(0,)),('A unproven 1.00',(1,)),('B',(2,)),('C',(3,)),('A or B',(0,1,2))):
        for n in ('all',0,1,2):
            c=[j for j in range(3) if n=='all' or j==n]; e=np.concatenate([(V[:,j]-truth[:,j])[use[:,j]&np.isin(K[:,j],ks)] for j in c]); gg=np.concatenate([g[use[:,j]&np.isin(K[:,j],ks)] for j in c])
            L=np.concatenate([(truth[:,j]<lo[:,j]-1e-4)[use[:,j]&np.isin(K[:,j],ks)] for j in c]); H=np.concatenate([(truth[:,j]>hi[:,j]+1e-4)[use[:,j]&np.isin(K[:,j],ks)] for j in c])
            if not len(e): continue
            r={'values':len(e),'games':len(np.unique(gg))}
            for x in (.005,.02,.05): r[f'off>{x}']=[*se(np.abs(e)>x+1e-4,gg),int((e>x+1e-4).sum()),int((e<-x-1e-4).sum())]
            r['outside 90% range']=[*se(L|H,gg),int(L.sum()),int(H.sum())]; r['mean error']=[*se(e,gg)]
            out[f'{cn} | P{n+1 if n!="all" else " all"}']=r
            if verbose: print(f'{name:22s} {cn:16s} P{n+1 if n!="all" else "*"} n {len(e):4d} '+' '.join(f'>{x}: {100*r[f"off>{x}"][0]:5.1f}ﾂｱ{100*r[f"off>{x}"][1]:.1f}% ({r[f"off>{x}"][2]}h/{r[f"off>{x}"][3]}l)' for x in (.005,.02,.05))+f' | outside range {100*r["outside 90% range"][0]:.1f}ﾂｱ{100*r["outside 90% range"][1]:.1f}% (truth below {r["outside 90% range"][2]}, above {r["outside 90% range"][3]}) | mean {r["mean error"][0]:+.3f}')
    return out


def rule(J,V,lo,hi,rows):   # what the runtime does with a full search (python twin, reliability_fit.fixture)
    mh,free=Q.shapes(rows.astype(int)); out=[np.zeros((len(rows),5)) for _ in range(4)]; st=J['steps'][2]
    for n in range(5):
        raw=V[2][:,n]; l,h=lo[:,n],np.maximum(hi[:,n],lo[:,n]); v=np.clip(raw,l,h); a,b=Q.ranges(v,Q.scale(Q.features(2,V,n,free),np.array(st['weights'])),(st['q05'][n>=2],st['q95'][n>=2]),l,h)
        k,top=Q.classes(2,raw,v,n,a,b,l,h); pr=(v-l<=.005+1e-9)&(h-v<=.005+1e-9); B=np.maximum(v-a,b-v)<=J['half_b']
        al=np.array(J['top_allowed'][n])[np.digitize(mh,[6,10])]&(raw>=1-J['top'])&(h>=1-1e-9)&(n>0)
        K=np.where(pr,0,np.where(al,1,np.where(B,2,3)))
        for o,x in zip(out,(v,K,a,b)): o[:,n]=x
    return out[0],out[1].astype(int),out[2],out[3]


def extra(m,f):
    V,lo,hi=Q.read(f'results/m2/reliability-truth/dump-{m}.tsv'); J=json.load(open(f)); v,K,a,b=rule(J,V,lo,hi,z['rows']); R={}
    seen=z['in_v10']; rep=z['src']==0; aud=z['audit_game']
    for nm,s in (('replay, label not seen',rep&~seen),('replay, label seen',rep&seen),('after-move / leaf',~rep),('games outside the 444',~aud),('undecided by the trainer list',z['und']&rep),('other tall replay positions',~z['und']&rep)):
        for cn,ks in (('B',[2]),('C',[3])):
            u=ex&s[:,None]&np.isin(K[:,:3],ks); d=np.maximum(a[:,:3]-T,T-b[:,:3])[u]; e=(v[:,:3]-T)[u]; g=np.repeat(z['game'][:,None],3,1)[u]
            if len(e)==0: continue
            r=R[nm+' | '+cn]={'values':len(e),'off>.05':se(np.abs(e)>.0501,g),'off>.02':se(np.abs(e)>.0201,g),'outside':se(d>1e-4,g),'outside by > .005':se(d>.005,g),'outside by > .02':se(d>.02,g),'truth above range':int(((T-b[:,:3])[u]>1e-4).sum())}
            print(m,f'{nm:30s}',cn,len(e),{k:f'{100*x[0]:.1f}ﾂｱ{100*x[1]:.1f}%' for k,x in r.items() if isinstance(x,tuple)},'above',r['truth above range'])
    allu=ex&(K[:,:3]!=0); print(m,'every value without a proof: outside',[round(100*x,1) for x in se((((T<a[:,:3]-1e-4)|(T>b[:,:3]+1e-4))[allu]),np.repeat(z['game'][:,None],3,1)[allu])],'n',int(allu.sum()))
    J2=dict(J,top_allowed=[[False]*3]+[[True]*3]*4); K2=rule(J2,V,lo,hi,z['rows'])[1]; t=ex&(K2[:,:3]==1); e=(v[:,:3]-T)[t]; print(m,'if an unproven 1.00 were trusted: exact ones',len(e),'by P',t.sum(0).tolist(),'off > .005:',int((np.abs(e)>.0051).sum()),'largest',float(np.abs(e).max()) if len(e) else None)
    # P_4, P_5 where P_3 is exactly 0
    zz=ex[:,2]&(T[:,2]<=0); 
    for n in (3,4):
        for k in range(4):
            q=zz&(K[:,n]==k)
            if q.sum(): print(m,f'P{n+1} with P_3 = 0: class',k,'n',int(q.sum()),'shown > .005',int((v[q,n]>.0051).sum()),'> .05',int((v[q,n]>.0501).sum()))
    return R


def top(m,f):
    V,lo,hi=Q.read(f'results/m2/reliability-truth/dump-{m}.tsv'); J=json.load(open(f)); J=dict(J,top_allowed=[[False]*3]+[[True]*3]*4); v,K,a,b=rule(J,V,lo,hi,z['rows']); mh=Q.shapes(z['rows'].astype(int))[0]; O={}
    for n in (1,2):
        for nm,s in (('6-9',(mh>=6)&(mh<10)),('10+',mh>=10),('10+ label not seen',(mh>=10)&~z['in_v10']),('6-9 label not seen',(mh<10)&(mh>=6)&~z['in_v10'])):
            q=s&(K[:,n]==1); e=ex[:,n]&q; low=(~ex[:,n])&q
            O[f'P{n+1} {nm}']=r={'values':int(q.sum()),'solved':int(e.sum()),'games':len(np.unique(z['game'][e])),'solved and off > .005':int((T[e,n]<.99499).sum()),'not solved':int(low.sum()),'not solved, proven above .995':int((z['lo'][low,n]>=.995).sum()),'not solved, upper bound below .995':int((z['hi'][low,n]<.995).sum())}; print(m,f'P{n+1} {nm}',r)
    return O

FILES = {"W": "results/m2/app-model", "D": "results/m2/app-model-D"}


def main():
    global z, T, ex, mid
    O = {"what": __doc__.split("\n")[0], "fields": "off>x: [share, standard error, shown too high, shown too low]; outside 90% range: [share, standard error, truth below, truth above]; mean error: shown - truth"}
    a = np.load("results/m2/truth-audit/audit.npz")
    t, e = (a["lo"] + a["hi"]) / 2, a["hi"] - a["lo"] <= 1e-5
    z = np.load("results/m2/reliability-truth/pool.npz")
    T, ex = (z["lo"] + z["hi"]) / 2, z["hi"] - z["lo"] <= 1e-5
    mid = ex & (T >= .02) & (T <= .98)
    O["states"] = {"truth audit": len(t), "truth audit games": int(len(np.unique(a["cluster"]))), "pool": len(T), "pool games": int(len(np.unique(z["game"]))), "pool values solved": ex.sum(0).tolist(), "label never seen by run15": int((~z["in_v10"]).sum())}
    for m, f in FILES.items():
        J = json.load(open(f + "/reliability.json"))
        V, K, lo, hi, cut = load(f"results/m2/reliability-truth/check-{m}.tsv")
        q = O[m] = {"model": J["weights"], "top_allowed": J["top_allowed"], "truth audit 444, exact .02-.98": report(V, K, lo, hi, t, a["mid"], a["cluster"], m), "truth audit 444, every solved value": report(V, K, lo, hi, t, e, a["cluster"], m)}
        V, lo, hi = Q.read(f"results/m2/reliability-truth/dump-{m}.tsv")
        v, k, x, y = rule(J, V, lo, hi, z["rows"])
        assert not ((T < lo[:, :3] - 1e-4) | (T > hi[:, :3] + 1e-4))[ex].any()
        for nm, s in (("pool, every solved value", ex), ("pool, label not seen by run15", ex & ~z["in_v10"][:, None]), ("pool, exact .02-.98", mid)):
            q[nm] = report(v, k, x, y, T, s, z["game"], m + " " + nm, nm.startswith("pool, every"))
        q["pool by kind of state"] = extra(m, f + "/reliability.json")
        q["unproven 1.00 if it were trusted everywhere"] = top(m, f + "/reliability.json")
    json.dump(O, open("results/reliability-truth-20261223.json", "w", newline="\n"), indent=1, default=float)


if __name__ == "__main__":
    {"pool": pool, "report": main}[sys.argv[1]]()
