import argparse, sys, inspect, os, traceback, torch, numpy as np
from pathlib import Path

def _fns(mod): return {n:f for n,f in inspect.getmembers(mod, inspect.isfunction)}

def _first_attr(mod, names):
    for n in names:
        if hasattr(mod, n): return getattr(mod, n)
    for n,v in vars(mod).items():
        for want in names:
            if n.lower()==want.lower(): return v
    return None

def _pick_fn(mod, parts):
    cand=None
    for n,f in _fns(mod).items():
        ln=n.lower()
        if all(p in ln for p in parts): cand = f; break
    return cand

def _try_call_logging(fn, logf, **kw):
    if fn is None: return None
    sig = inspect.signature(fn)
    args = {k:v for k,v in kw.items() if k in sig.parameters}
    try:
        logf.write(f"CALL {fn.__name__}({', '.join(f'{k}={type(v).__name__}' for k,v in args.items())})\n")
        out = fn(**args)
        logf.write(" -> OK\n")
        logf.flush()
        return out
    except Exception as e:
        logf.write(" -> ERROR: " + repr(e) + "\n")
        tb = traceback.format_exc()
        logf.write(tb + "\n")
        logf.flush()
        return None

def _maybe_load_yaml_config(here):
    try:
        import yaml
    except Exception:
        return None
    cands = ["config.yaml","config.yml","configs.yaml","configs.yml","flare_config.yaml","flare.yml","solar_flare_config.yaml"]
    for c in cands:
        p = here / c
        if p.exists():
            with open(p,"r") as f: return yaml.safe_load(f)
    cfgdir = here / "config"
    if cfgdir.exists():
        for p in sorted(cfgdir.glob("*.y*ml")):
            try:
                with open(p,"r") as f: return yaml.safe_load(f)
            except Exception:
                pass
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val","test","train"])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default="runs/eval_from_ckpt")
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out/"call_attempts.txt","w", encoding="utf-8")

    import finetune as F
    here = Path(__file__).parent

    # 1) config
    config = None
    config = config or _first_attr(F, ["config","CONFIG","default_config","cfg","CFG"])
    for parts in (["get","config"],["build","config"],["make","config"],["create","config"],["load","config"],["parse","config"]):
        if config is not None: break
        config = _try_call_logging(_pick_fn(F, parts), log)
    if config is None:
        config = _maybe_load_yaml_config(here) or {}
    if hasattr(config, "to_dict"): config = config.to_dict()
    if not isinstance(config, dict):
        try: config = dict(config)
        except Exception: config = {}

    # 2) scalers (optional)
    scalers = None
    for parts in (["get","scaler"],["get","scalers"],["build","scaler"],["build","scalers"],["create","scalers"]):
        if scalers is not None: break
        scalers = _try_call_logging(_pick_fn(F, parts), log, config=config)
    if isinstance(scalers, (list, tuple)) and len(scalers)>0: scalers = scalers[0]

    # 3) dataloaders
    dl_fn = (_pick_fn(F, ["get","dataloader"]) or
             _pick_fn(F, ["build","dataloader"]) or
             _pick_fn(F, ["create","dataloader"]) or
             _pick_fn(F, ["make","dataloader"]) or
             _pick_fn(F, ["data","loader"]))
    if dl_fn is None:
        log.write("ERROR: no dataloader function found\n"); log.close()
        print("ERROR: could not find a dataloader builder in finetune.py", file=sys.stderr); sys.exit(2)

    combos = [
        dict(config=config, scalers=scalers, batch_size=args.batch, num_workers=0, distributed=False, rank=0, world_size=1, local_rank=0),
        dict(config=config, scalers=scalers, batch_size=args.batch, num_workers=0, distributed=False),
        dict(config=config, scalers=scalers, batch_size=args.batch, num_workers=0),
        dict(config=config, scalers=scalers, batch_size=args.batch),
        dict(config=config, scalers=scalers),
        dict(config=config, batch_size=args.batch, num_workers=0),
        dict(config=config, batch_size=args.batch),
        dict(batch_size=args.batch, num_workers=0),
        dict(batch_size=args.batch),
        {}
    ]
    dls=None
    for kw in combos:
        dls = _try_call_logging(dl_fn, log, **kw)
        if dls is not None: break
    if dls is None:
        log.write("FINAL: dataloaders still None\n"); log.close()
        print("ERROR: dataloader builder exists but could not be called", file=sys.stderr); sys.exit(2)

    if isinstance(dls, dict):
        dl = dls.get(args.split) or dls.get(f"{args.split}_loader") or next(iter(dls.values()))
    else:
        dl = dls

    # 4) model
    model_fn = (_pick_fn(F, ["get","model"]) or
                _pick_fn(F, ["build","model"]) or
                _pick_fn(F, ["create","model"]) or
                _pick_fn(F, ["init","model"]))
    if model_fn is None:
        log.write("ERROR: no model builder\n"); log.close()
        print("ERROR: no model builder in finetune.py", file=sys.stderr); sys.exit(2)
    model = _try_call_logging(model_fn, log, config=config) or _try_call_logging(model_fn, log)
    if model is None:
        log.write("ERROR: model builder returned None\n"); log.close()
        print("ERROR: model builder returned None", file=sys.stderr); sys.exit(2)

    # 5) load checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log.write(f"load_state_dict: missing={len(missing)} unexpected={len(unexpected)}\n"); log.flush()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    model.to(device); model.eval()

    # 6) prefer project validate/evaluate
    val_fn = (_pick_fn(F, ["validate","epoch"]) or
              _pick_fn(F, ["validate"]) or
              _pick_fn(F, ["evaluate"]) or
              _pick_fn(F, ["eval","epoch"]))
    if val_fn is not None:
        with torch.no_grad():
            metrics = _try_call_logging(val_fn, log, model=model, dataloader=dl, loader=dl, device=device, config=config)
            if metrics is None:
                metrics = _try_call_logging(val_fn, log, **{"model":model, "loader":dl})
            if metrics is None:
                metrics = _try_call_logging(val_fn, log, model, dl)
        with open(out/"metrics.txt","w") as f:
            if isinstance(metrics, dict):
                for k,v in metrics.items(): print(f"{k}: {v}", file=f)
            else:
                print(f"result: {metrics}", file=f)
        log.write("WROTE metrics.txt via project validate\n"); log.close()
        print("Saved metrics to", out/"metrics.txt"); return

    # 7) generic fallback
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    loss_fn = torch.nn.BCEWithLogitsLoss()
    y_true, y_prob, tot_loss, n = [], [], 0.0, 0
    with torch.no_grad():
        for batch in dl:
            if isinstance(batch, (list, tuple)) and len(batch)>=2:
                x, y = batch[0], batch[1]
            else:
                raise RuntimeError("Dataloader must yield (x, y).")
            x = x.to(device); y = y.float().to(device)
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
    with open(out/"metrics.txt","w") as f:
        print(f"loss: {tot_loss/max(n,1):.6f}", file=f)
        print(f"accuracy: {acc:.6f}", file=f)
        print(f"precision: {prec:.6f}", file=f)
        print(f"recall: {rec:.6f}", file=f)
        print(f"f1: {f1:.6f}", file=f)
        print(f"auc: {auc}", file=f)
    log.write("WROTE metrics.txt via fallback classifier\n"); log.close()
    print("Saved metrics to", out/"metrics.txt")

if __name__ == "__main__":
    main()
