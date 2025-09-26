import inspect, torch, os
from pathlib import Path

try:
    import yaml
except Exception:
    yaml = None

class DummyWandbLogger:
    def __init__(self):
        self.config = {}
        self.run = type("Run", (), {"name":"offline","id":"offline"})()
        self.summary = {}
    def log(self,*a,**k): pass
    def watch(self,*a,**k): pass
    def unwatch(self,*a,**k): pass
    def define_metric(self,*a,**k): pass
    def __repr__(self): return "<DummyWandbLogger>"

def find_yaml_config(base: Path):
    cands = list(base.glob("*.y*ml")) + list((base/"config").glob("*.y*ml"))
    return cands[0] if cands else None

def load_yaml(p: Path):
    if yaml is None: return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return None

def ensure_minimal(cfg):
    if not isinstance(cfg, dict): cfg = {}
    cfg.setdefault("model", {})
    cfg["model"].setdefault("model_type", "surya_fm")
    return cfg

def main():
    here = Path(__file__).parent
    ckpt_path = r"C:\Users\zavis\PycharmProjects\Surya\epoch_19.pth"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(ckpt_path)

    print("Loading checkpoint keys...")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print("Checkpoint keys:", list(ckpt.keys())[:10])

    cfg = None
    for k in ("config","cfg","hparams"):
        if isinstance(ckpt.get(k), dict):
            cfg = ckpt[k]
            print(f"Using config from checkpoint key: {k}")
            break

    if cfg is None:
        yml = find_yaml_config(here)
        if yml:
            print("Found YAML config:", yml)
            cfg = load_yaml(yml)
            if isinstance(cfg, dict):
                print("Loaded YAML config.")
            else:
                print("YAML load failed or not dict; will fallback.")

    cfg = ensure_minimal(cfg)

    import finetune as F
    fn = None
    for name in ("get_model","build_model","create_model","init_model"):
        if hasattr(F, name):
            fn = getattr(F, name); break
    if fn is None:
        raise RuntimeError("No model builder found in finetune.py")

    params = inspect.signature(fn).parameters
    print("get_model signature:", params)

    kwargs = {}
    if "config" in params: kwargs["config"] = cfg
    if "wandb_logger" in params: kwargs["wandb_logger"] = DummyWandbLogger()
    if "device" in params: kwargs["device"] = "cpu"
    if "use_wandb" in params: kwargs["use_wandb"] = False

    print("Instantiating model...")
    model = fn(**kwargs)

    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    missing, unexpected = model.load_state_dict(sd, strict=False)

    print("Loaded OK.")
    print("  missing keys:", len(missing), ("(first 10: "+str(missing[:10])+")" if missing else ""))
    print("  unexpected keys:", len(unexpected), ("(first 10: "+str(unexpected[:10])+")" if unexpected else ""))

if __name__ == "__main__":
    main()
