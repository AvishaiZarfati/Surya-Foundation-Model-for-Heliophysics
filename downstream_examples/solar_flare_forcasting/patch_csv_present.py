import pandas as pd
from pathlib import Path
assets = Path("assets")
for name in ["sdo_train.csv","sdo_val.csv","sdo_test.csv"]:
    p = assets / name
    df = pd.read_csv(p)
    if "present" not in df.columns:
        df["present"] = 1
    df.to_csv(p, index=False)
    print("patched", p, "-> columns:", list(df.columns))
