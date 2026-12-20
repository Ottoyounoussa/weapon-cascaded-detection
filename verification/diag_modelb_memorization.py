"""Check how strongly the v2 and Model B classifiers fit their training crops vs. held-out crops."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config as _cfg
import torch, torch.nn as nn, os, random, numpy as np
from torchvision import models, transforms
from PIL import Image
random.seed(42); np.random.seed(42); torch.manual_seed(42)
D=str(_cfg.CROSS_DOMAIN_ROOT/"datasets")
W={"v2":str(_cfg.CLASSIFIER_V2_WEIGHTS),
   "model_b":str(_cfg.CLASSIFIER_MODEL_B_WEIGHTS)}
dev="cuda" if torch.cuda.is_available() else "cpu"
tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
sets={"rehead/train/false_positive (Ruiz, TRAIN)":f"{D}/rehead/train/false_positive",
      "rehead/val/false_positive (Ruiz, VAL)":f"{D}/rehead/val/false_positive",
      "rehead/val/true_gun (Ruiz, VAL)":f"{D}/rehead/val/true_gun",
      "rehead_v4 false_positive_ai_weapons (87 crops from AI Weapons TEST imgs)":f"{D}/rehead_v4/train/false_positive_ai_weapons"}
for name,w in W.items():
    m=models.resnet18(weights=None); m.fc=nn.Sequential(nn.Dropout(0.5),nn.Linear(512,2))
    m.load_state_dict(torch.load(w,map_location=dev,weights_only=True)); m.to(dev).eval()
    print(f"== {name} ==")
    for sn,d in sets.items():
        fs=sorted(os.listdir(d)); ps=[]
        for i in range(0,len(fs),64):
            b=torch.stack([tf(Image.open(os.path.join(d,f)).convert("RGB")) for f in fs[i:i+64]]).to(dev)
            with torch.no_grad(): ps+=torch.softmax(m(b),1)[:,0].cpu().tolist()
        ps=np.array(ps)
        print(f"  {sn}: n={len(ps)}  P(FP)>=0.5: {(ps>=0.5).mean()*100:.1f}%  median P(FP)={np.median(ps):.3f}")
