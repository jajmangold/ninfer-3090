import numpy as np, json, struct, sys, heapq, re
f=open('/srv/nvme-data/ninfer-src/models/nanbeige-dflash2/model.safetensors','rb'); n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); base=8+n
def load(name):
    o=hdr[name]['data_offsets']; f.seek(base+o[0]); raw=np.frombuffer(f.read(o[1]-o[0]),dtype=np.uint16)
    return (raw.astype(np.uint32)<<16).view(np.float32).reshape(hdr[name]['shape'])
pred=load('candidate_selector.predecessor_codebook'); succ=load('candidate_selector.successor_codebook')
def read_dump(path):
    recs=[]; b=open(path,'rb').read(); o=0
    while o+12<=len(b):
        pos,nd,anc=struct.unpack_from('<3i',b,o); o+=12
        ids=np.frombuffer(b,'<i4',16*nd,o).reshape(nd,16); o+=64*nd
        sc=np.frombuffer(b,'<f4',16*nd,o).reshape(nd,16); o+=64*nd
        g=np.frombuffer(b,'<f4',256*nd,o).reshape(nd,256); o+=1024*nd
        tk=np.frombuffer(b,'<i4',nd+1,o); o+=4*(nd+1)
        recs.append((pos,nd,anc,ids,sc,g,tk))
    return recs
def e_scores(rec,col,prev):
    pos,nd,anc,ids,sc,g,tk=rec
    return sc[col]+ (succ[ids[col]] @ (pred[prev]*g[col]))   # cap=0 -> no tanh
def gen_stream(out):
    toks={}
    for m in re.finditer(r'REQ0 GEN (\d+) (-?\d+)',open(out).read()): toks[int(m.group(1))]=int(m.group(2))
    return [toks[i] for i in range(len(toks))]
def analyse(name,budgets):
    recs=read_dump(f'/tmp/dumps/{name}.bin'); G=gen_stream(f'/tmp/dumps/{name}.out')
    plen=int(re.search(r'PROMPT_TOKENS (\d+)',open(f'/tmp/dumps/{name}.out').read()).group(1))
    # align: k = pos - c
    best=None
    for c in range(plen-3,plen+4):
        ok=sum(1 for r in recs if 0<=r[0]-c<len(G) and G[r[0]-c]==r[2]); 
        if best is None or ok>best[0]: best=(ok,c)
    c=best[1]; 
    res={b:[] for b in budgets}; chain_check=0; tot=0; oracle=[]; rank_hits={1:0,2:0,4:0,16:0}; first_miss=0
    for r in recs:
        pos,nd,anc,ids,sc,g,tk=r; k=pos-c
        if k<0 or k+nd>=len(G) or G[k]!=anc: continue
        truth=G[k+1:k+1+nd]
        # verify selector reimplementation reproduces the dumped chain
        prev=anc; chain=[]
        for col in range(nd):
            e=e_scores(r,col,prev); t=int(ids[col][np.argmax(e)]); chain.append(t); prev=t
        tot+=1; chain_check+= int(chain==list(tk[1:]))
        # best-first tree under node budget
        for B in budgets:
            # node = (neg logprob, col, prev, depth path match flag); expand children of a node = candidates at col+1 given prev
            def children(col,prev):
                e=e_scores(r,col,prev); p=np.exp(e-e.max()); p/=p.sum(); order=np.argsort(-p)
                return [(int(ids[col][j]),float(p[j])) for j in order]
            heap=[(-0.0,0,anc,True)]  # root
            nodes=0; best_depth=0
            # expand root children lazily: push all children of expanded nodes; select best B nodes by path prob
            frontier=[]; counter=0
            def push_children(col,prev,logp,on_truth):
                nonlocal counter
                if col>=nd: return
                for tok,p in children(col,prev)[:6]:
                    if p<=0: continue
                    heapq.heappush(frontier,(-(logp+np.log(p)),counter,col,tok,on_truth and tok==truth[col])); counter+=1
            push_children(0,anc,0.0,True)
            while frontier and nodes<B:
                nl,_,col,tok,ok=heapq.heappop(frontier); nodes+=1
                if ok: best_depth=max(best_depth,col+1)
                push_children(col+1,tok,-nl,ok)
            res[B].append(best_depth)
    return tot,chain_check,{B:(float(np.mean(v)) if v else 0) for B,v in res.items()}
budgets=[7,12,16,24,32,48,64]
for name in ['chat','code','json','doc']:
    tot,cc,r=analyse(name,budgets)
    print(name,'rounds',tot,'selector reimpl matches',cc,'|', ' '.join(f'B{B}:{v:.2f}' for B,v in r.items()),flush=True)
