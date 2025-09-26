# -*- coding: utf-8 -*-
import os, sys, yaml, torch, inspect
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent  # .../downstream_examples
assets = here / "assets" / "surya-bench-flare-forecasting"
tiles  = root / "common_data" / "tars" / "validate_tiles"

# Load repo config and override paths for local val-only eval
with open(here/"config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

csv = str(assets/"val.csv")
for split in ("train","val","test"):
    if "data" in cfg and split in cfg["data"]:
        cfg["data"][split]["index_path"] = csv
        cfg["data"][split]["tile_root"] = str(tiles)
        cfg["data"][split]["archive_path"] = str(tiles)
        cfg["data"][split]["root"] = str(tiles)

# Use your fine-tuned checkpoint
ckpt = Path(r"C:\Users\zavis\PycharmProjects\Surya\epoch_19.pth")
cfg.setdefault("model", {})
cfg["model"]["pretrained_path"] = str(ckpt)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, "| CUDA avail:", torch.cuda.is_available())

# Import finetune and replace distributed sampler with a simple one
import finetune as F
import torch.utils.data as tud
import surya.utils.distributed as SUD

class _DummySampler(tud.Sampler):
    def __init__(self, dataset, *a, **k): self.dataset = dataset
    def __iter__(self): return iter(range(len(self.dataset)))
    def __len__(self):  return len(self.dataset)

SUD.StatefulDistributedSampler = _DummySampler

def _pick(mod, names):
    fns = {n:f for n,f in inspect.getmembers(mod, inspect.isfunction)}
    for n in names:
        if n in fns: return fns[n]
    for n,f in fns.items():
        lname = n.lower()
        if any(w in lname for w in names): return f
    return None

build_dl  = _pick(F, ["get_dataloaders","build_dataloaders","create_dataloaders","make_dataloaders"])
build_mod = _pick(F, ["get_model","build_model","create_model","init_model"])
validate  = _pick(F, ["validate","evaluate","validate_epoch","eval_epoch"])
if build_dl is None or build_mod is None:
    print("Required helpers not found in finetune.py"); sys.exit(2)

# Some get_dataloaders need 'scalers'
sig = inspect.signature(build_dl)
dl_kwargs = {}
if "config" in sig.parameters: dl_kwargs["config"] = cfg
if "scalers" in sig.parameters: dl_kwargs["scalers"] = None
dls = build_dl(**dl_kwargs)

if isinstance(dls, dict):
    dl_val = dls.get("val") or dls.get("val_loader") or next(iter(dls.values()))
else:
    dl_val = dls

# Build model
sigm = inspect.signature(build_mod)
mk = {}
if "config" in sigm.parameters: mk["config"] = cfg
if "wandb_logger" in sigm.parameters: mk["wandb_logger"] = None
print("Instantiating model...")
model = build_mod(**mk)

print("Loading fine-tuned weights:", ckpt)
st = torch.load(ckpt, map_location=device)
if isinstance(st, dict):
    st = st.get("model", st.get("model_state_dict", st))
missing, unexpected = model.load_state_dict(st, strict=False)
print("Loaded. missing=%d unexpected=%d" % (len(missing), len(unexpected)))
model.to(device).eval()

outdir = here/"runs"/"eval_epoch19"; outdir.mkdir(parents=True, exist_ok=True)

# Prefer repo's validate(); otherwise a simple fallback
if validate:
    with torch.no_grad():
        try:
            res = validate(model=model, dataloader=dl_val, device=device)
        except TypeError:
            res = validate(model, dl_val)
    with open(outdir/"metrics.txt","w") as f:
        if isinstance(res, dict):
            for k,v in res.items(): print(f"{k}: {v}", file=f)
        else:
            print(f"result: {res}", file=f)
    print("Saved metrics to", outdir/"metrics.txt")
else:
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    loss_fn = torch.nn.BCEWithLogitsLoss()
    y_true, y_prob = [], []
    tot_loss = 0.0; n = 0
    with torch.no_grad():
        for batch in dl_val:
            if isinstance(batch, (list,tuple)) and len(batch)>=2:
                x, y = batch[0], batch[1]
            else:
                raise RuntimeError("Dataloader must yield (x,y)")
            x = x.to(device); y = y.float().to(device)
            logits = model(x)
            if isinstance(logits, (list,tuple)): logits = logits[0]
            logits = logits.squeeze(-1)
            loss = loss_fn(logits, y)
            tot_loss += loss.item()*y.numel(); n += y.numel()
            y_true.append(y.detach().cpu().numpy())
            y_prob.append(torch.sigmoid(logits).detach().cpu().numpy())
    if n == 0: raise RuntimeError("No samples in validation loader.")
    y_true = np.concatenate(y_true); y_prob = np.concatenate(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true))>1 else float("nan")
    except Exception:
        auc = float("nan")
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    with open(outdir/"metrics.txt","w") as f:
        print(f"loss: {tot_loss/max(n,1):.6f}", file=f)
        print(f"accuracy: {acc:.6f}", file=f)
        print(f"precision: {prec:.6f}", file=f)
        print(f"recall: {rec:.6f}", file=f)
        print(f"f1: {f1:.6f}", file=f)
        print(f"auc: {auc}", file=f)
    print("Saved metrics to", outdir/"metrics.txt")
