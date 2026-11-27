import json
import os
import sys
import time

import soundfile as sf
import torch

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
REPO = os.environ.get("GPT_SOVITS_ROOT", os.path.join(AI, "GPT-SoVITS"))
GSV = os.path.join(REPO, "GPT_SoVITS")
WS = os.environ.get("VOICE_WORKSPACE", os.getcwd())
sys.path.insert(0, GSV)
os.chdir(REPO)
os.environ.setdefault("hz", "25hz")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from TTS_infer_pack import TTS as TTS_MODULE
from TTS_infer_pack.TTS import TTS, TTS_Config

TTS_MODULE.create_acceleration = lambda *args, **kwargs: None

LIST = os.environ.get("EVAL_LIST", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "eval30.list"))
OUT_DIR = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "gt_tokens")
REF = os.environ.get("REF_JSON", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "ref.json"))
BASE_VITS = os.environ.get("BASE_SOVITS", os.path.join(GSV, "pretrained_models", "gsv-v4-pretrained", "s2Gv4.pth"))
GROUP_A_GPT = os.environ["GROUP_A_CKPT"]
SEMANTIC = os.path.join(REPO, "logs", os.environ.get("EVAL_EXP_V4", "eval_set_v4"), "6-name2semantic-0.tsv")


def load_tts():
    cfg = TTS_Config(os.path.join(GSV, "configs", "tts_infer.yaml"))
    cfg.device, cfg.is_half = "cuda", True
    cfg.t2s_weights_path = GROUP_A_GPT
    cfg.vits_weights_path = BASE_VITS
    cfg.version = "v4"
    return TTS(cfg)


def main():
    items = []
    with open(LIST, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("|")
            if len(parts) >= 4:
                items.append({"name": os.path.basename(parts[0]), "text": "|".join(parts[3:])})
    tokens = {}
    for line in open(SEMANTIC, encoding="utf-8"):
        name, ids = line.rstrip("\n").split("\t", 1)
        tokens[name] = [int(x) for x in ids.split()]
    ref = json.load(open(REF, encoding="utf-8"))
    os.makedirs(OUT_DIR, exist_ok=True)
    print("load", flush=True)
    tts = load_tts()
    model = tts.t2s_model.model
    queue = []

    def batched(x, x_lens, prompts, bert_feature, top_k=-100, top_p=100,
                early_stop_num=-1, temperature=1.0, repetition_penalty=1.35, **kwargs):
        if not queue:
            raise RuntimeError("no precomputed tokens")
        ids = queue.pop(0)
        dev = next(model.parameters()).device
        return [torch.LongTensor(ids).to(dev)], [len(ids)]

    model.infer_panel_naive_batched = batched
    model.infer_panel_naive = batched
    model.infer_panel = batched
    cls = type(model)
    def batched_cls(self, x, x_lens, prompts, bert_feature, top_k=-100, top_p=100,
                    early_stop_num=-1, temperature=1.0, repetition_penalty=1.35, **kwargs):
        return batched(x, x_lens, prompts, bert_feature, top_k, top_p,
                       early_stop_num, temperature, repetition_penalty, **kwargs)
    cls.infer_panel_naive_batched = batched_cls
    cls.infer_panel_naive = batched_cls
    cls.infer_panel = batched_cls
    rows = []
    for i, item in enumerate(items, 1):
        ids = tokens.get(item["name"])
        if not ids:
            print("skip", item["name"], flush=True)
            continue
        queue[:] = [ids]
        req = {
            "text": item["text"], "text_lang": "zh",
            "ref_audio_path": ref["wav"], "prompt_text": ref["text"], "prompt_lang": "zh",
            "top_k": 15, "top_p": 1.0, "temperature": 0.70,
            "text_split_method": "cut0", "batch_size": 1, "speed_factor": 0.95,
            "return_fragment": False, "parallel_infer": False, "seed": 20261126,
        }
        t0 = time.time()
        result = None
        for sr, audio in tts.run(req):
            result = (sr, audio)
            break
        if result is None:
            raise RuntimeError("no audio")
        sr, audio = result
        out = os.path.join(OUT_DIR, item["name"])
        sf.write(out, audio, sr, subtype="PCM_16")
        dur = len(audio) / sr
        rows.append({"name": item["name"], "text": item["text"], "wav": out, "sr": sr,
                     "dur": dur, "wall": time.time() - t0, "rtf": (time.time() - t0) / dur})
        print(f"[GT] {i}/{len(items)} {item['name']} dur={dur:.2f}s", flush=True)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"GT": rows}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

