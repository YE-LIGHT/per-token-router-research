import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
REPO = os.environ.get("GPT_SOVITS_ROOT", os.path.join(AI, "GPT-SoVITS"))
GSV = os.path.join(REPO, "GPT_SoVITS")
sys.path.insert(0, GSV)
os.chdir(REPO)
os.environ.setdefault("hz", "25hz")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from AR.data.dataset import Text2SemanticDataset
from AR.models.t2s_lightning_module import Text2SemanticLightningModule

GATE = os.path.join(os.environ.get("VOICE_GATE_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "gate")), "gate.pt")
OUT = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "reports", "gate_test.json")
EXP_DIR = os.path.join(REPO, "logs", os.environ.get("EVAL_EXP", "eval_set"))
CKPTS = {
    "A": os.environ["GROUP_A_CKPT"],
    "B": os.environ["GROUP_B_CKPT"],
}
EOS, TEMP, DEVICE = 1024, 0.70, "cuda"


class Gate(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.GELU(), torch.nn.LayerNorm(256),
            torch.nn.Dropout(0.1), torch.nn.Linear(256, 64), torch.nn.GELU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_model(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = Text2SemanticLightningModule(d["config"], "****", is_train=False)
    m.load_state_dict(d["weight"])
    return m.to(DEVICE).eval()


def run(model, item):
    x = torch.LongTensor([item["phoneme_ids"]]).to(DEVICE)
    xl = torch.LongTensor([item["phoneme_ids_len"]]).to(DEVICE)
    y = torch.LongTensor([item["semantic_ids"]]).to(DEVICE)
    yl = torch.LongTensor([item["semantic_ids_len"]]).to(DEVICE)
    bert = item["bert_feature"].unsqueeze(0).to(DEVICE, dtype=model.model.ar_text_embedding.weight.dtype)
    xy, mask, tgt = model.model.make_input_data(x, xl, y, yl, bert)
    dec, _ = model.model.h((xy, None), mask=mask)
    dec = dec[:, xl.max() - 1:]
    logits = model.model.ar_predict_layer(dec).squeeze(0).float()
    return logits, dec.squeeze(0).float(), tgt.squeeze(0)


def main():
    ds = Text2SemanticDataset(
        phoneme_path=os.path.join(EXP_DIR, "2-name2text-0.txt"),
        semantic_path=os.path.join(EXP_DIR, "6-name2semantic-0.tsv"),
    )
    names = list(dict.fromkeys(ds.item_names))
    g = torch.load(GATE, map_location="cpu", weights_only=False)
    gate = Gate(g["meta"]["input_dim"]).to(DEVICE)
    gate.load_state_dict(g["state_dict"])
    gate.eval()
    mean = torch.tensor(g["mean"], dtype=torch.float32, device=DEVICE)
    std = torch.tensor(g["std"], dtype=torch.float32, device=DEVICE)
    thr = float(g["meta"]["threshold"])
    a = load_model(CKPTS["A"])
    b = load_model(CKPTS["B"])
    total = correct = 0
    ce_a_sum = ce_b_sum = ce_sel_sum = ce_oracle_sum = 0.0
    gate_b = 0
    with torch.no_grad():
        for name in names:
            item = ds[ds.item_names.index(name)]
            la, ha, tgt = run(a, item)
            lb, hb, _ = run(b, item)
            valid = tgt != EOS
            if valid.sum().item() == 0:
                continue
            la, lb, ha, hb, t = la[valid], lb[valid], ha[valid], hb[valid], tgt[valid]
            cea = F.cross_entropy(la, t, reduction="none")
            ceb = F.cross_entropy(lb, t, reduction="none")
            pa = torch.softmax(la / TEMP, -1)
            pb = torch.softmax(lb / TEMP, -1)
            ea = -(pa * torch.log(pa + 1e-9)).sum(-1)
            eb = -(pb * torch.log(pb + 1e-9)).sum(-1)
            ma = pa.topk(2, dim=-1).values
            mb = pb.topk(2, dim=-1).values
            X = torch.cat([
                ha, hb, ea[:, None], eb[:, None],
                (ma[:, 0] - ma[:, 1])[:, None], (mb[:, 0] - mb[:, 1])[:, None],
            ], dim=1)
            X = (X - mean) / std
            prob = torch.sigmoid(gate(X))
            choose_b = prob > thr
            better_b = ceb < cea
            total += len(t)
            correct += int((choose_b == better_b).sum())
            gate_b += int(choose_b.sum())
            ce_a_sum += float(cea.sum())
            ce_b_sum += float(ceb.sum())
            ce_sel_sum += float(torch.where(choose_b, ceb, cea).sum())
            ce_oracle_sum += float(torch.minimum(cea, ceb).sum())
    out = {
        "tokens": total,
        "gate_acc": correct / max(1, total),
        "gate_b_rate": gate_b / max(1, total),
        "threshold": thr,
        "ce_a": ce_a_sum / max(1, total),
        "ce_b": ce_b_sum / max(1, total),
        "ce_selected": ce_sel_sum / max(1, total),
        "ce_oracle": ce_oracle_sum / max(1, total),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
