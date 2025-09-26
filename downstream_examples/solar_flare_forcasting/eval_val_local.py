import os, sys, yaml, torch, inspect, numpy as np
from pathlib import Path

# --- edit these to your absolute paths ---
VAL_CSV = r"C:\Users\zavis\PycharmProjects\Surya\Surya\downstream_examples\solar_flare_forcasting\assets\surya-bench-flare-forecasting\val.csv"
VAL_TAR = r"C:\Users\zavis\PycharmProjects\Surya\Surya\downstream_examples\common_data\tars\validate_splitted_tars\validate.tar"
CKPT    = r"C:\Users\zavis\PycharmProjects\Surya\epoch_19.pth"
OUTDIR  = Path("runs/eval_epoch19"); OUTDIR.mkdir(parents=True, exist_ok=True)

import finetune as F

def _fix_dataset_paths(cfg):
    # Try to overwrite any reasonable keys that look like index/csv or tar paths
    ds = cfg.get("dataset", {})
    for k in list(ds.keys()):
        v = ds[k]
        if isinstance(v, str):
            low = k.lower() + " " + v.lower()
            if ("val" in low and ".csv" in low) or ("index" in low and "val" in low):
                ds[k] = VAL_CSV
            if (".tar" in low and ("val" in low or "validate" in low)) or (("tar" in low) and v.endswith(".tar")):
                ds[k] = VAL_TAR
    # If there are nested dicts (e.g., ds["val"] = {"index": ..., "tar": ...})
    for k, v in list(ds.items()):
        if isinstance(v, dict):
            for kk in list(v.keys()):
                vv = v[kk]
                if isinstance(vv, str):
                    low = kk.lower() + " " + vv.lower()
                    if ("csv" in low or "index" in low) and ("val" in low or "validate" in low):
                        v[kk] = VAL_CSV
                    if (".tar" in low) and ("val" in low or "validate" in low or kk.lower().find("tar")>=0):
                        v[kk] = VAL_TAR
    cfg["dataset"] = ds
    return cfg

def _call(fn, **kwargs):
    # call with only the params the function actually accepts
    sig = inspect.signature(fn)
    args = {k:v for k,v in kwargs.items() if k in sig.parameters}
    return fn(**args)

def main():
    # Load config.yaml next to this script
    cfg_path = Path(__file__).with_name("config.yaml")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg = _fix_dataset_paths(cfg)

    # Build dataloaders (many variants: get_dataloaders(config, scalers), etc.)
    build_dl = getattr(F, "get_dataloaders", None)
    if build_dl is None:
        print("ERROR: finetune.get_dataloaders not found", file=sys.stderr); sys.exit(2)

    try:
        dls = _call(build_dl, config=cfg, scalers=None)
    except TypeError:
        dls = _call(build_dl, config=cfg)

    # pick val loader from dict or assume single
    if isinstance(dls, dict):
        dl = dls.get("val") or dls.get("val_loader") or next(iter(dls.values()))
    else:
        dl = dls

    # Build model
    get_model = getattr(F, "get_model", None)
    if get_model is None:
        print("ERROR: finetune.get_model not found", file=sys.stderr); sys.exit(2)

    # Avoid requiring remote wandb
    try:
        model = _call(get_model, config=cfg, wandb_logger=None)
    except TypeError:
        model = _call(get_model, config=cfg)

    # Load your trained checkpoint (map to GPU if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ckpt = torch.load(CKPT, map_location=device)
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"Loaded with missing={len(missing)} unexpected={len(unexpected)} keys")

    # Prefer project validate() if present
    validate = None
    for name in ["validate","evaluate","validate_epoch","eval_epoch"]:
        if hasattr(F, name):
            validate = getattr(F, name); break

    OUTDIR.mkdir(parents=True, exist_ok=True)
    if validate is not None:
        with torch.no_grad():
            try:
                metrics = _call(validate, model=model, dataloader=dl, loader=dl, device=device)
            except TypeError:
                metrics = validate(model, dl)
        with open(OUTDIR/"metrics.txt","w") as f:
            if isinstance(metrics, dict):
                for k,v in metrics.items(): print(f"{k}: {v}", file=f)
            else:
                print(f"result: {metrics}", file=f)
        print("Saved metrics to", OUTDIR/"metrics.txt")
        return

    # Fallback manual loop (binary)
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.eval()
    y_true, y_prob, tot_loss, n = [], [], 0.0, 0
    with torch.no_grad():
        for batch in dl:
            if not isinstance(batch, (list, tuple)) or len(batch)<2:
                raise RuntimeError("Dataloader must yield (x, y)")
            x, y = batch[0].to(device), batch[1].float().to(device)
            logits = model(x)
            if isinstance(logits, (list, tuple)): logits = logits[0]
            logits = logits.squeeze(-1)
            loss = loss_fn(logits, y)
            tot_loss += loss.item() * y.numel(); n += y.numel()
            y_true.append(y.detach().cpu().numpy())
            y_prob.append(torch.sigmoid(logits).detach().cpu().numpy())
    y_true = np.concatenate(y_true); y_prob = np.concatenate(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    try:
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true))>1 else float("nan")
    except Exception:
        auc = float("nan")
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)

    with open(OUTDIR/"metrics.txt","w") as f:
        print(f"loss: {tot_loss/max(n,1):.6f}", file=f)
        print(f"accuracy: {acc:.6f}", file=f)
        print(f"precision: {prec:.6f}", file=f)
        print(f"recall: {rec:.6f}", file=f)
        print(f"f1: {f1:.6f}", file=f)
        print(f"auc: {auc}", file=f)
    print("Saved metrics to", OUTDIR/"metrics.txt")

if __name__ == "__main__":
    main()
