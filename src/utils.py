import os
import pandas as pd
import numpy as np

def load_or_make_dataset(csv_path="data/creditcard.csv", random_state=42, n_synth=20000):
    """
    Carga creditcard.csv o crea un dataset sintético si no existe.
    Sintético: 0.5% de fraudes, columnas V1..V28, Amount, Time, Class.
    """
    rng = np.random.default_rng(random_state)

    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    n = n_synth
    p = 0.005  # 0.5% fraude
    y = (rng.random(n) < p).astype(int)
    X_v = rng.normal(0, 1, size=(n, 28))
    amount = np.abs(rng.normal(50, 30, size=n))
    time = rng.integers(0, 172800, size=n)

    df = pd.DataFrame(X_v, columns=[f"V{i}" for i in range(1, 29)])
    df["Amount"] = amount
    df["Time"] = time
    df["Class"] = y

    # introducir nulos de forma plausible
    for col in ["V3", "V7", "Amount"]:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan
    return df

def print_class_balance(y):
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    total = len(y)
    print(f"Balance de clases -> 0: {neg} ({neg/total:.3%}) | 1: {pos} ({pos/total:.3%})")
