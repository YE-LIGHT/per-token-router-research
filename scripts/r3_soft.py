import argparse
from collections import deque
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
REPO = os.environ.get("GPT_SOVITS_ROOT", os.path.join(AI, "GPT-SoVITS"))
GSV = os.path.join(REPO, "GPT_SoVITS")
WS = os.environ.get("VOICE_WORKSPACE", os.getcwd())
sys.path.insert(0, GSV)
os.chdir(REPO)
os.environ.setdefault("hz", "25hz")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from AR.models.utils import sample
from TTS_infer_pack import TTS as TTS_MODULE
from TTS_infer_pack.TTS import TTS, TTS_Config

# TTS's acceleration path bypasses infer_panel monkeypatches; force the plain path.
TTS_MODULE.create_acceleration = lambda *args, **kwargs: None

LIST = os.environ.get("EVAL_LIST", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "eval30.list"))
OUT_DIR = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "r3")
GATE = os.path.join(os.environ.get("VOICE_GATE_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "gate")), "gate.pt")
SMOOTH_WINDOW = 7
REF = os.environ.get("REF_JSON", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "ref.json"))
LORA = os.path.join(GSV, "pretrained_models", "gsv-v4-pretrained", "s2Gv4.pth")
S1V3 = os.environ["GROUP_A_CKPT"]
GPT_B = os.environ["GROUP_B_CKPT"]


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


def load_tts(gpt):
    cfg = TTS_Config(os.path.join(GSV, "configs", "tts_infer.yaml"))
    cfg.device = "cuda"
    cfg.is_half = True
    cfg.t2s_weights_path = gpt
    cfg.vits_weights_path = LORA
    cfg.version = "v4"
    return TTS(cfg)


def load_gpt(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = Text2SemanticLightningModule(ckpt["config"], "****", is_train=False)
    m.load_state_dict(ckpt["weight"])
    m = m.to(device).eval()
    if next(m.parameters()).dtype != torch.float32:
        pass
    return m


def build_mask(x_len, y_len, num_head, device):
    x_attn_mask = torch.zeros((x_len, x_len), dtype=torch.bool, device=device)
    x_attn_mask_pad = F.pad(x_attn_mask, (0, y_len), value=True)
    y_attn_mask = F.pad(
        torch.triu(torch.ones(y_len, y_len, dtype=torch.bool, device=device), diagonal=1),
        (x_len, 0),
        value=False,
    )
    return torch.concat([x_attn_mask_pad, y_attn_mask], dim=0).unsqueeze(0).expand(
        num_head, -1, -1
    ).unsqueeze(0)


def prep(model, x, prompts, bert):
    x = model.ar_text_embedding(x)
    x = x + model.bert_proj(bert.transpose(1, 2))
    x = model.ar_text_position(x)
    y = prompts
    if y is not None:
        y_emb = model.ar_audio_embedding(y)
        y_len = y_emb.shape[1]
        prefix_len = y.shape[1]
        y_pos = model.ar_audio_position(y_emb)
        xy_pos = torch.concat([x, y_pos], dim=1)
        ref_free = False
    else:
        y_len = 0
        prefix_len = 0
        xy_pos = x
        y = torch.zeros(x.shape[0], 0, dtype=torch.int, device=x.device)
        ref_free = True
    src_len = x.shape[1] + y_len
    mask = build_mask(x.shape[1], y_len, model.num_head, x.device)
    return {
        "x": x,
        "y": y,
        "y_len": y_len,
        "prefix_len": prefix_len,
        "xy_pos": xy_pos,
        "mask": mask,
        "ref_free": ref_free,
        "src_len": src_len,
    }


def dual_naive(model_a, model_b, x, prompts, bert, top_k, top_p, early_stop_num,
               temperature, repetition_penalty, gate, gate_mean, gate_std, gate_thr,
               gate_stats, **kwargs):
    a = prep(model_a, x, prompts, bert)
    b = prep(model_b, x, prompts, bert)
    y = a["y"]
    prefix_len = a["prefix_len"]
    y_len = a["y_len"]
    cache_a = cache_b = None
    pbuf = deque(maxlen=SMOOTH_WINDOW)
    stop = False
    idx = 0
    for idx in range(1500):
        if cache_a is None:
            dec_a, cache_a, _ = model_a.t2s_transformer.process_prompt(a["xy_pos"], a["mask"], None)
            dec_b, cache_b, _ = model_b.t2s_transformer.process_prompt(b["xy_pos"], b["mask"], None)
        else:
            dec_a, cache_a, _ = model_a.t2s_transformer.decode_next_token(a["xy_pos"], cache_a, cache_a)
            dec_b, cache_b, _ = model_b.t2s_transformer.decode_next_token(b["xy_pos"], cache_b, cache_b)
        logits_a = model_a.ar_predict_layer(dec_a[:, -1]).float()
        logits_b = model_b.ar_predict_layer(dec_b[:, -1]).float()
        if idx < 11:
            logits_a = logits_a[:, :-1]
            logits_b = logits_b[:, :-1]
        pa = torch.softmax(logits_a / max(temperature, 1e-6), dim=-1)
        pb = torch.softmax(logits_b / max(temperature, 1e-6), dim=-1)
        ea = -(pa * torch.log(pa + 1e-9)).sum(-1)
        eb = -(pb * torch.log(pb + 1e-9)).sum(-1)
        ma = pa.topk(2, dim=-1).values
        mb = pb.topk(2, dim=-1).values
        feats = torch.cat([
            dec_a[:, -1].float(), dec_b[:, -1].float(),
            ea[:, None], eb[:, None],
            (ma[:, 0] - ma[:, 1])[:, None], (mb[:, 0] - mb[:, 1])[:, None],
        ], dim=1)
        feats = (feats - gate_mean) / gate_std
        prob_b = torch.sigmoid(gate(feats)).item()
        pbuf.append(prob_b)
        p_smooth = sum(pbuf) / len(pbuf)
        choose_b = p_smooth > gate_thr
        gate_stats["tokens"] += 1
        gate_stats["b"] += int(choose_b)
        gate_stats["prob_sum"] += p_smooth
        blended = (1.0 - p_smooth) * logits_a + p_smooth * logits_b
        samples = sample(
            blended, y, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, temperature=temperature,
        )[0]
        y = torch.concat([y, samples], dim=1)
        if early_stop_num != -1 and (y.shape[1] - prefix_len) > early_stop_num:
            stop = True
        if torch.argmax(blended, dim=-1)[0] == model_a.EOS or samples[0, 0] == model_a.EOS:
            stop = True
            y = y[:, :-1]
        if idx == 1499:
            stop = True
        if stop:
            if y.shape[1] == 0:
                y = torch.concat([y, torch.zeros_like(samples)], dim=1)
            break
        y_emb_a = model_a.ar_audio_embedding(y[:, -1:])
        a["xy_pos"] = y_emb_a * model_a.ar_audio_position.x_scale + model_a.ar_audio_position.alpha * model_a.ar_audio_position.pe[
            :, y_len + idx
        ].to(dtype=y_emb_a.dtype, device=y_emb_a.device)
        y_emb_b = model_b.ar_audio_embedding(y[:, -1:])
        b["xy_pos"] = y_emb_b * model_b.ar_audio_position.x_scale + model_b.ar_audio_position.alpha * model_b.ar_audio_position.pe[
            :, y_len + idx
        ].to(dtype=y_emb_b.dtype, device=y_emb_b.device)
    return y, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    items = []
    with open(LIST, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) < 4:
                continue
            items.append({"name": os.path.basename(parts[0]), "text": "|".join(parts[3:])})
    if args.limit > 0:
        items = items[: args.limit]
    ref = json.load(open(REF, encoding="utf-8"))
    os.makedirs(OUT_DIR, exist_ok=True)
    print("load", flush=True)
    tts = load_tts(S1V3)
    model_a = tts.t2s_model.model
    device = tts.configs.device
    model_b_lm = load_gpt(GPT_B, device)
    model_b = model_b_lm.model
    if next(model_a.parameters()).dtype != torch.float32:
        model_b = model_b.half()
    g = torch.load(GATE, map_location="cpu", weights_only=False)
    gate = Gate(g["meta"]["input_dim"]).to(device)
    gate.load_state_dict(g["state_dict"])
    gate.eval()
    gate_mean = torch.tensor(g["mean"], dtype=torch.float32, device=device)
    gate_std = torch.tensor(g["std"], dtype=torch.float32, device=device)
    gate_thr = float(g["meta"]["threshold"])
    gate_stats = {"tokens": 0, "b": 0, "prob_sum": 0.0}
    # wrapper for TTS's batched naive path
    def batched(x, x_lens, prompts, bert_feature, top_k=-100, top_p=100,
                early_stop_num=-1, temperature=1.0, repetition_penalty=1.35, **kwargs):
        ys, idxs = [], []
        for i in range(len(x)):
            y, idx = dual_naive(
                model_a, model_b,
                x[i].unsqueeze(0),
                prompts[i].unsqueeze(0) if prompts is not None else None,
                bert_feature[i].unsqueeze(0),
                top_k, top_p, early_stop_num, temperature, repetition_penalty,
                gate, gate_mean, gate_std, gate_thr, gate_stats,
                **kwargs,
            )
            ys.append(y[0])
            idxs.append(idx)
        return ys, idxs
    model_a.infer_panel_naive_batched = batched
    model_a.infer_panel_naive = batched
    model_a.infer_panel_batch_infer = batched
    model_a.infer_panel = batched

    def batched_cls(self, x, x_lens, prompts, bert_feature, top_k=-100, top_p=100,
                    early_stop_num=-1, temperature=1.0, repetition_penalty=1.35, **kwargs):
        return batched(x, x_lens, prompts, bert_feature, top_k, top_p,
                       early_stop_num, temperature, repetition_penalty, **kwargs)

    cls = type(model_a)
    cls.infer_panel_naive_batched = batched_cls
    cls.infer_panel_naive = batched_cls
    cls.infer_panel_batch_infer = batched_cls
    cls.infer_panel = batched_cls
    rows = []
    targets = {}
    for slug in ("group_a", "group_b"):
        manifest = os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), f"{slug}_manifest.json")
        for r in json.load(open(manifest, encoding="utf-8")):
            targets[r["name"]] = float(r["dur"])
    for i, item in enumerate(items, 1):
        out = os.path.join(OUT_DIR, item["name"])
        req = {
            "text": item["text"], "text_lang": "zh",
            "ref_audio_path": ref["wav"], "prompt_text": ref["text"], "prompt_lang": "zh",
            "top_k": 15, "top_p": 1.0, "temperature": 0.70,
            "text_split_method": "cut0", "batch_size": 1, "speed_factor": 0.95,
            "return_fragment": False, "parallel_infer": False, "seed": 20261125,
        }
        t0 = time.time()
        result = None
        for sr, audio in tts.run(req):
            result = (sr, audio)
            break
        if result is None:
            raise RuntimeError("no audio")
        sr, audio = result
        sf.write(out, audio, sr, subtype="PCM_16")
        dur = len(audio) / sr
        target = targets.get(item["name"]) or targets.get(os.path.splitext(item["name"])[0])
        ratio = dur / target if target else None
        rows.append({"name": item["name"], "text": item["text"], "wav": out, "sr": sr,
                     "dur": dur, "target_dur": target, "ratio": ratio,
                     "wall": time.time() - t0, "rtf": (time.time() - t0) / dur})
        print(f"[R3] {i}/{len(items)} {item['name']} dur={dur:.2f}s", flush=True)
    fails = [r for r in rows if r["ratio"] is None or abs(r["ratio"] - 1) > 0.10]
    guard = {"passed": len(fails) == 0, "n": len(rows), "fails": fails}
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"R3": rows}, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "guard.json"), "w", encoding="utf-8") as fh:
        json.dump(guard, fh, ensure_ascii=False, indent=2)
    print(f"duration_guard passed={guard['passed']} fails={len(fails)}/{len(rows)}", flush=True)
    with open(os.path.join(OUT_DIR, "gate_stats.json"), "w", encoding="utf-8") as fh:
        stats = dict(gate_stats)
        stats["b_rate"] = stats["b"] / max(1, stats["tokens"])
        stats["mean_prob"] = stats["prob_sum"] / max(1, stats["tokens"])
        json.dump(stats, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
