import argparse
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
os.environ.setdefault("hz", "25hz")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from AR.data.dataset import Text2SemanticDataset
from AR.models.t2s_lightning_module import Text2SemanticLightningModule

EXP = os.environ.get("EVAL_EXP", "eval_set")
EXP_DIR = os.path.join(REPO, "logs", EXP)
PHONEME = os.path.join(EXP_DIR, "2-name2text-0.txt")
SEMANTIC = os.path.join(EXP_DIR, "6-name2semantic-0.tsv")
CKPT_A = os.environ["GROUP_A_CKPT"]
CKPT_B = os.environ["GROUP_B_CKPT"]
OUT_JSON = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "reports", "teacher_forced.json")
OUT_MD = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "reports", "teacher_forced.md")
EOS = 1024


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Text2SemanticLightningModule(ckpt["config"], "****", is_train=False)
    model.load_state_dict(ckpt["weight"])
    model = model.to(device).eval()
    return model


def get_logits(model, item, device):
    x = torch.LongTensor([item["phoneme_ids"]]).to(device)
    x_lens = torch.LongTensor([item["phoneme_ids_len"]]).to(device)
    y = torch.LongTensor([item["semantic_ids"]]).to(device)
    y_lens = torch.LongTensor([item["semantic_ids_len"]]).to(device)
    bert = item["bert_feature"].unsqueeze(0).to(
        device=device, dtype=model.model.ar_text_embedding.weight.dtype
    )
    xy_pos, mask, targets = model.model.make_input_data(x, x_lens, y, y_lens, bert)
    xy_dec, _ = model.model.h((xy_pos, None), mask=mask)
    logits = model.model.ar_predict_layer(xy_dec[:, x_lens.max() - 1:])
    return logits.squeeze(0).float(), targets.squeeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = Text2SemanticDataset(phoneme_path=PHONEME, semantic_path=SEMANTIC)
    unique = []
    seen = set()
    for idx, name in enumerate(ds.item_names):
        if name not in seen:
            seen.add(name)
            unique.append((idx, name))
    n = len(unique) if args.limit <= 0 else min(args.limit, len(unique))
    print(f"samples={len(unique)} using={n} device={device}", flush=True)
    model_a = load_model(CKPT_A, device)
    model_b = load_model(CKPT_B, device)
    rows = []
    total_tokens = 0
    sum_ce_a = sum_ce_b = sum_ce_oracle = 0.0
    sum_agree = 0
    sum_kl = 0.0
    for i in range(n):
        idx, name = unique[i]
        item = ds[idx]
        with torch.no_grad():
            la, tgt = get_logits(model_a, item, device)
            lb, _ = get_logits(model_b, item, device)
        valid = tgt != EOS
        if valid.sum().item() == 0:
            continue
        la = la[valid]
        lb = lb[valid]
        tg = tgt[valid]
        cea = F.cross_entropy(la, tg, reduction="none")
        ceb = F.cross_entropy(lb, tg, reduction="none")
        pa = F.log_softmax(la, dim=-1)
        pb = F.log_softmax(lb, dim=-1)
        kl = (pa.exp() * (pa - pb)).sum(-1)
        agree = (la.argmax(-1) == lb.argmax(-1)).float()
        ceil = torch.minimum(cea, ceb)
        nt = int(valid.sum().item())
        total_tokens += nt
        sum_ce_a += float(cea.sum())
        sum_ce_b += float(ceb.sum())
        sum_ce_oracle += float(ceil.sum())
        sum_agree += int(agree.sum().item())
        sum_kl += float(kl.sum())
        rows.append({
            "name": name,
            "tokens": nt,
            "ce_a": float(cea.mean()),
            "ce_b": float(ceb.mean()),
            "ce_oracle": float(ceil.mean()),
            "agree": float(agree.mean()),
            "kl": float(kl.mean()),
        })
    model_a = model_b = None
    torch.cuda.empty_cache()
    summary = {
        "samples": len(rows),
        "tokens": total_tokens,
        "ce_a": sum_ce_a / max(1, total_tokens),
        "ce_b": sum_ce_b / max(1, total_tokens),
        "ce_oracle": sum_ce_oracle / max(1, total_tokens),
        "top1_agreement": sum_agree / max(1, total_tokens),
        "kl_mean": sum_kl / max(1, total_tokens),
        "best_single_ce": min(sum_ce_a, sum_ce_b) / max(1, total_tokens),
    }
    summary["oracle_gain_vs_best_single"] = (
        1.0 - summary["ce_oracle"] / max(1e-9, summary["best_single_ce"])
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "per_sample": rows}, fh, ensure_ascii=False, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("# Phase -1 teacher-forced（共同录音 held-out）\n\n")
        for key, value in summary.items():
            fh.write(f"- {key}: {value}\n")
        fh.write("\n## per sample\n\n")
        for row in rows:
            fh.write(f"- {row['name']}: tokens={row['tokens']} CE_A={row['ce_a']:.4f} "
                     f"CE_B={row['ce_b']:.4f} oracle={row['ce_oracle']:.4f} "
                     f"agree={row['agree']:.4f} KL={row['kl']:.4f}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT_JSON, OUT_MD, flush=True)


if __name__ == "__main__":
    main()
