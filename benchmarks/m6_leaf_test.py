"""Where the shown value (maximum of the 24:5 search) reads high: it equals the net value of the leaf the search picks, so
shown - truth = (leaf value - true leaf value) + (true leaf value - truth at the root). Control: a random other leaf of the same search.
Truth = games of the vote player (m6_team.py) from the root (fit-val-vote.pt) and from the leaf (8 games, new pieces).
Usage: <venv python> m6_leaf_test.py <net.pt relative to results/m2/m6> ..."""
import sys,torch,time
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import m6_common as C,m6_evals as M,m6_fast,m6_fit as F_,m6_team as TT
torch.cuda.set_per_process_memory_fraction(1.5/16);dev=C.dev;torch.manual_seed(5)
X=C.M6+"/"
team=TT.Team([X+"run9/final.pt",X+"run10/final.pt"],"vote",64);pl=team.pl
V=torch.load(X+"exact/fit-val-vote.pt",map_location=dev);R,H,G,W=(V[k] for k in ("rows","hold","g0","win"));S=len(R);af=F_.bags(G,W);K=8
def stat(nm,e,nz=None):
    print(f"      {nm:44s} {e.mean().item():+.4f} ± {(e.std()/len(e)**.5).item():.4f}   n {len(e)}",flush=True)
def play_from(r,h,g,need,seed):
    ep=torch.arange(len(r),device=dev).repeat_interleave(K);q=C.draw_queue(g[ep]) if 0 else None
    sq,at=C.make_sequences(g[ep],torch.zeros(len(ep),0,dtype=torch.long,device=dev),308,seed)
    return C.play(team.pick,r[ep],h[ep],need[ep],sq,at,300,1024)[0].float().view(-1,K).mean(1)
for nm in sys.argv[1:]:
    ck=torch.load(X+nm,map_location=dev);net=C.load_net(X+nm);px=C.Net(**ck["pcfg"]).to(dev).eval();px.load_state_dict(ck["proxy"]);pl.fast[id(net)],pl.fast[id(px)]=m6_fast.Frozen(C,net),m6_fast.Frozen(C,px)
    for n in (5,4):
        t=time.time();T=V["wins"][n].to(dev).mean(1);v=torch.zeros(S,device=dev);cv=torch.zeros(S,device=dev);L=[]
        for i in torch.arange(S,device=dev).split(250):
            lv={};nd=torch.full((len(i),),n,device=dev);b,(cr,ch,kd),x=C.pick_beam(net,R[i],H[i],nd,W[i],af[i],5,24,inner=px,leaves=lv);j=b.clamp(min=0)
            v[i]=x;q=C.child_values(net,torch.arange(len(i),device=dev),cr[j],ch[j],af[i][:,0],W[i][:,1:6]);cv[i]=torch.where(kd[j]!=0,q[:,n-2],q[:,n-1])*(b>=0)
            L.append({**lv,"root":i[lv["root"]]})
        L={k:torch.cat([x[k] for x in L]) for k in L[0]}
        cnt=torch.bincount(L["root"],minlength=S);first=torch.cumsum(cnt,0)-cnt;have=torch.nonzero(cnt>1).squeeze(1)
        best=first[have];rnd=best+1+(torch.rand(len(have),device=dev)*(cnt[have]-1)).long()
        g=af[have,5];ok=L["need"][best]>0;ok2=L["need"][rnd]>0;tr={}
        for tag,ix,o in (("best",best,ok),("random",rnd,ok2)):
            y=torch.ones(len(have),device=dev);k=torch.nonzero(o).squeeze(1);y[k]=play_from(L["rows"][ix[k]],L["hold"][ix[k]],g[k],L["need"][ix[k]],777+n);tr[tag]=y
        print(f"{nm} P{n}: {len(have)} of {S} states have a full search; {time.time()-t:.0f} s")
        stat("(c) shown search maximum - truth",(v-T)[have]);stat("(a) net at the chosen child - truth",(cv-T)[have])
        stat("(b) best leaf: net value - true leaf value",L["value"][best]-tr["best"]);stat("    random other leaf: net - true leaf value",L["value"][rnd]-tr["random"])
        stat("    true value of the best leaf - truth",tr["best"]-T[have])
        for lo,hi in ((.05,.35),(.35,.65),(.65,.95)):
            q=(L["value"][best]>lo)&(L["value"][best]<=hi);q2=(L["value"][rnd]>lo)&(L["value"][rnd]<=hi)
            if q.sum()>20: stat(f"    best leaf valued {lo}-{hi}",(L["value"][best]-tr["best"])[q])
            if q2.sum()>20: stat(f"    random leaf valued {lo}-{hi}",(L["value"][rnd]-tr["random"])[q2])
