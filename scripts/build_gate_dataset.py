import json
import os
import random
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

OUT = os.environ.get("VOICE_GATE_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "gate"))
EOS = 1024
TEMP = 0.70
DEVICE = "cuda"
CKPTS = {
    "GROUP_A": os.environ["GROUP_A_CKPT"],
    "GROUP_B": os.environ["GROUP_B_CKPT"],
}
DATASETS = {
    "GROUP_A": os.environ["GROUP_A_LOG"],
    "GROUP_B": os.environ["GROUP_B_LOG"],
}


def load_model(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = Text2SemanticLightningModule(d["config"], "****", is_train=False)
    m.load_state_dict(d["weight"])
    return m.to(DEVICE).eval()


def run_teacher(model, item):
    x = torch.LongTensor([item["phoneme_ids"]]).to(DEVICE)
    xl = torch.LongTensor([item["phoneme_ids_len"]]).to(DEVICE)
    y = torch.LongTensor([item["semantic_ids"]]).to(DEVICE)
    yl = torch.LongTensor([item["semantic_ids_len"]]).to(DEVICE)
    bert = item["bert_feature"].unsqueeze(0).to(
        DEVICE, dtype=model.model.ar_text_embedding.weight.dtype
    )
    xy, mask, tgt = model.model.make_input_data(x, xl, y, yl, bert)
    dec, _ = model.model.h((xy, None), mask=mask)
    dec = dec[:, xl.max() - 1:]
    logits = model.model.ar_predict_layer(dec).squeeze(0).float()
    h = dec.squeeze(0).float()
    return logits, h, tgt.squeeze(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    random.seed(20261129)
    np.random.seed(20261129)
    model_a = load_model(CKPTS["GROUP_A"])
    model_b = load_model(CKPTS["GROUP_B"])
    splits = {"train": {"hA": [], "hB": [], "entA": [], "entB": [], "mA": [], "mB": [], "label": [], "domain": []},
              "val": {"hA": [], "hB": [], "entA": [], "entB": [], "mA": [], "mB": [], "label": [], "domain": []}}
    for domain, data_dir in DATASETS.items():
        ds = Text2SemanticDataset(
            phoneme_path=os.path.join(data_dir, "2-name2text-0.txt"),
            semantic_path=os.path.join(data_dir, "6-name2semantic-0.tsv"),
        )
        names = list(dict.fromkeys(ds.item_names))
        random.shuffle(names)
        take = names[:350]
        for i, name in enumerate(take):
            split = "train" if i < 300 else "val"
            idx = ds.item_names.index(name)
            item = ds[idx]
            with torch.no_grad():
                la, ha, tgt = run_teacher(model_a, item)
                lb, hb, _ = run_teacher(model_b, item)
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
            top_a = pa.topk(2, dim=-1).values
            top_b = pb.topk(2, dim=-1).values
            ma = top_a[:, 0] - top_a[:, 1]
            mb = top_b[:, 0] - top_b[:, 1]
            label = (ceb < cea).long()
            splits[split]["hA"].append(ha.cpu().numpy().astype(np.float16))
            splits[split]["hB"].append(hb.cpu().numpy().astype(np.float16))
            splits[split]["entA"].append(ea.cpu().numpy())
            splits[split]["entB"].append(eb.cpu().numpy())
            splits[split]["mA"].append(ma.cpu().numpy())
            splits[split]["mB"].append(mb.cpu().numpy())
            splits[split]["label"].append(label.cpu().numpy())
            splits[split]["domain"].append(np.full((len(t),), 0 if domain == "GROUP_A" else 1, dtype=np.int8))
            if (i + 1) % 50 == 0:
                print(domain, split, i + 1, flush=True)
    for split, d in splits.items():
        arrays = {k: np.concatenate(v, axis=0) for k, v in d.items()}
        np.savez_compressed(os.path.join(OUT, f"gate_{split}.npz"), **arrays)
        print(split, {k: v.shape for k, v in arrays.items()}, flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
