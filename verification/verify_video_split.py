"""Formal check that the original Ruiz-Santaquiteria splits are video-disjoint at every stage
(YOLO frames, targeted YOLO dataset, classifier crop pools).
Usage: python verify_video_split.py
"""
import json, re, os, random
from pathlib import Path
from collections import defaultdict, Counter
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config as _cfg
R=_cfg.VIDEO_TEMPORAL_ROOT
D=_cfg.CROSS_DOMAIN_ROOT/"datasets"
vid_re=re.compile(r"^(.*?)_frame\d+")
def vids_in(d):
    d=Path(d)
    if not d.exists(): return None
    return {vid_re.match(f).group(1) for f in os.listdir(d) if vid_re.match(f)}
sp=json.load(open(R/"datasets/processed/splits.json"))
S={k:{e["video_name"] for e in v} for k,v in sp.items()}
print("splits.json videos:",{k:len(v) for k,v in S.items()})
print("splits.json per class:",{k:dict(Counter(e["class"] for e in v)) for k,v in sp.items()})
# duplicate video names across classes?
allnames=[e["video_name"] for v in sp.values() for e in v]
print("dup names:",[n for n,c in Counter(allnames).items() if c>1])
sources={
 "processed(YOLO full)":{s:vids_in(R/f"datasets/processed/{s}/images") for s in ["train","val","test"]},
 "processed_targeted(YOLO used)":{s:vids_in(R/f"datasets/processed_targeted/{s}/images") for s in ["train","val","test"]},
 "rehead (classifier crops, local)":{s:(set.union(*[vids_in(D/f"rehead/{s}/{c}") or set() for c in ["false_positive","true_gun"]])) for s in ["train","val"]},
 "rehead_extended":{s:(set.union(set(),*[vids_in(p) or set() for p in (R/f"datasets/rehead_extended/{s}").glob("*")])) for s in ["train","val"]},
}
for name,m in sources.items():
    print(f"\n== {name} ==")
    for s,v in m.items():
        if v is None: print(s,"missing"); continue
        # map each video to splits.json membership
        mem=Counter(next((k for k in S if x in S[k]),"UNKNOWN") for x in v)
        print(f"  {s}: {len(v)} videos, origin per splits.json: {dict(mem)}")
    ks=[k for k in m if m[k]]
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            print(f"  overlap {ks[i]}∩{ks[j]}: {len(m[ks[i]]&m[ks[j]])}")
# 20-video sample check
random.seed(42)
fr={s:vids_in(R/f"datasets/processed/{s}/images") for s in ["train","val","test"]}
sample=random.sample(sorted(set().union(*fr.values())),20)
print("\n20-video sample (splits it appears in, frame-level folders):")
for v in sample: print("  ",v,[s for s in fr if v in fr[s]])
# scene-level leakage: same recording filmed by other camera C1/C2?
def scene(n): return re.sub(r"_C\d+_","_C*_",n)
sc=defaultdict(set)
for k,v in S.items():
    for n in v: sc[scene(n)].add(k)
multi=[s for s,v in sc.items() if len(v)>1]
print(f"\nScene keys (name with camera wildcarded): {len(sc)}, spanning >1 split: {len(multi)}")
print("examples:",multi[:8])
# person P* overlap
def person(n):
    m=re.search(r"_(P\d+)_",n); return m.group(1) if m else None
print("persons per split:",{k:sorted(Counter(person(n) for n in v)) for k,v in S.items()})

# Formal assertions
for name, m in sources.items():
    ks = [k for k in m if m[k]]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert len(m[ks[i]] & m[ks[j]]) == 0, f"LEAK in {name}: {ks[i]} & {ks[j]}"
assert len(S["train"] & S["test"]) == 0 and len(S["train"] & S["val"]) == 0 and len(S["val"] & S["test"]) == 0
print("\nALL ASSERTIONS PASSED: no video contributes frames/crops to more than one split.")
