import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE = os.environ.get("VOICE_GATE_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "gate"))
OUT_MODEL = os.path.join(BASE, "gate.pt")
OUT_META = os.path.join(BASE, "gate_meta.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(split):
    d = np.load(os.path.join(BASE, f"gate_{split}.npz"))
    X = np.concatenate([
        d["hA"].astype(np.float32),
        d["hB"].astype(np.float32),
        d["entA"][:, None].astype(np.float32),
        d["entB"][:, None].astype(np.float32),
        d["mA"][:, None].astype(np.float32),
        d["mB"][:, None].astype(np.float32),
    ], axis=1)
    y = d["label"].astype(np.float32)
    return X, y, d["domain"]


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    Xtr, ytr, _ = load("train")
    Xva, yva, _ = load("val")
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0) + 1e-6
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    print("train", Xtr.shape, "val", Xva.shape, "pos_rate", ytr.mean(), flush=True)
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    dl = DataLoader(ds, batch_size=4096, shuffle=True, drop_last=True)
    model = Gate(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best = None
    best_state = None
    for epoch in range(30):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(yb)
            n += len(yb)
        model.eval()
        with torch.no_grad():
            out = model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()
        prob = 1 / (1 + np.exp(-out))
        pred = prob > 0.5
        acc = float((pred == (yva > 0.5)).mean())
        bce = float(-(yva * np.log(prob + 1e-9) + (1 - yva) * np.log(1 - prob + 1e-9)).mean())
        print(f"epoch {epoch+1} train_loss={total/max(1,n):.4f} val_acc={acc:.4f} val_bce={bce:.4f}", flush=True)
        score = bce
        if best is None or score < best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = 1 / (1 + np.exp(-model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()))
    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.2, 0.8, 25):
        acc = float(((prob > thr) == (yva > 0.5)).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    pred = prob > best_thr
    tp = int(((pred == 1) & (yva == 1)).sum())
    fp = int(((pred == 1) & (yva == 0)).sum())
    fn = int(((pred == 0) & (yva == 1)).sum())
    meta = {
        "val_acc": best_acc,
        "threshold": best_thr,
        "b_precision": tp / max(1, tp + fp),
        "b_recall": tp / max(1, tp + fn),
        "b_rate_val": float((yva > 0.5).mean()),
        "input_dim": int(Xtr.shape[1]),
        "train_tokens": int(len(ytr)),
        "val_tokens": int(len(yva)),
    }
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "meta": meta}, OUT_MODEL)
    with open(OUT_META, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("wrote", OUT_MODEL)


if __name__ == "__main__":
    main()
