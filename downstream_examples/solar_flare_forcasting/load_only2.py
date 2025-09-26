import inspect, torch
from pathlib import Path

# no-op W&B logger
class DummyWandbLogger:
    def __init__(self):
        self.config = {}
        self.run = type("Run", (), {"name":"offline","id":"offline"})()
        self.summary = {}
    def log(self,*a,**k): pass
    def watch(self,*a,**k): pass
    def unwatch(self,*a,**k): pass
    def define_metric(self,*a,**k): pass

def ensure_minimal(cfg):
    if not isinstance(cfg, dict): cfg = {}
    m = cfg.setdefault("model", {})
    m.setdefault("model_type", "surya_fm")
    return cfg

def main():
    ckpt_path = r"C:\Users\zavis\PycharmProjects\Surya\epoch_19.pth"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(ckpt_path)

    # Try to get a config from YAML or the module, else minimal
    import finetune as F
    cfg = None
    # look for a config object/dict exported by finetune
    for name in ("config", "CONFIG"):
        if hasattr(F, name):
            val = getattr(F, name)
            try:
                cfg = val.to_dict() if hasattr(val, "to_dict") else dict(val)
            except Exception:
                cfg = val if isinstance(val, dict) else None
            if isinstance(cfg, dict):
                break

    # fall back to local YAML if present
    if cfg is None:
        import yaml, os
        here = Path(__file__).parent
        yml = next((p for p in list(here.glob("*.y*ml")) + list((here/"config").glob("*.y*ml"))), None)
        if yml:
            with open(yml, "r", encoding="utf-8") as f:
                try: cfg = yaml.safe_load(f)
                except Exception: cfg = None

    cfg = ensure_minimal(cfg)

    # >>> KEY BIT: force any "pretrained/resume" paths to our checkpoint <<<
    m = cfg.setdefault("model", {})
    for k in ("pretrained_path","resume_ckpt_path","init_ckpt_path","weights_path"):
        m[k] = ckpt_path
    for k in ("pretrained","use_pretrained","load_pretrained","resume_from_ckpt"):
        m[k] = True

    # build model
    fn = None
    for name in ("get_model","build_model","create_model","init_model"):
        if hasattr(F, name): fn = getattr(F, name); break
    if fn is None:
        raise RuntimeError("No model builder found in finetune.py")

    params = inspect.signature(fn).parameters
    kwargs = {}
    if "config" in params: kwargs["config"] = cfg
    if "wandb_logger" in params: kwargs["wandb_logger"] = DummyWandbLogger()
    if "device" in params: kwargs["device"] = "cpu"
    if "use_wandb" in params: kwargs["use_wandb"] = False

    print("get_model signature:", params)
    print("Instantiating model (forcing pretrained path to your checkpoint)…")
    model = fn(**kwargs)

    # Load state dict again (harmless even if get_model already loaded)
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and any(k.startswith("base_model") for k in sd.keys()):
        state = sd  # raw state_dict
    else:
        state = sd.get("model", sd.get("model_state_dict", sd))
    missing, unexpected = model.load_state_dict(state, strict=False)

    print("Loaded OK.")
    print("  missing keys:", len(missing), ("(first 10: "+str(missing[:10])+")" if missing else ""))
    print("  unexpected keys:", len(unexpected), ("(first 10: "+str(unexpected[:10])+")" if unexpected else ""))

if __name__ == "__main__":
    main()
