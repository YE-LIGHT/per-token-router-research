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
OUT_ROOT = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "roundtrip")
REF = os.environ.get("REF_JSON", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "ref.json"))
BASE_VITS = os.environ.get("BASE_SOVITS", os.path.join(GSV, "pretrained_models", "gsv-v4-pretrained", "s2Gv4.pth"))
GROUP_A_GPT = os.environ["GROUP_A_CKPT"]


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
    # first 5 Group A + first 5 Group B
    items = items[:5] + items[15:20]
    ref = json.load(open(REF, encoding="utf-8"))
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("load", flush=True)
    tts = load_tts()
    model = tts.t2s_model.model
    captured = []
    orig = model.infer_panel_naive_batched

    def capture(x, x_lens, prompts, bert_feature, **kwargs):
        ys, idxs = orig(x, x_lens, prompts, bert_feature, **kwargs)
        for t, idx in zip(ys, idxs):
            captured.append(t[-idx:].detach().cpu().tolist())
        return ys, idxs

    model.infer_panel_naive_batched = capture
    rows = {}
    for label in ("A", "A_ROUNDTRIP"):
        rows[label] = []
    def run_one(item, label, out_path):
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
        sf.write(out_path, audio, sr, subtype="PCM_16")
        dur = len(audio) / sr
        rows[label].append({"name": item["name"], "text": item["text"], "wav": out_path,
                            "dur": dur, "wall": time.time() - t0, "rtf": (time.time() - t0) / dur})

    # 1) generate A and capture its tokens
    for i, item in enumerate(items, 1):
        out = os.path.join(OUT_ROOT, "a_" + item["name"])
        run_one(item, "A", out)
        print("A", i, item["name"], flush=True)

    # 2) inject the captured tokens into the same TTS
    queue = list(captured)
    def inject(x, x_lens, prompts, bert_feature, **kwargs):
        if not queue:
            raise RuntimeError("queue empty")
        ids = queue.pop(0)
        return [torch.LongTensor(ids).cuda()], [len(ids)]
    model.infer_panel_naive_batched = inject
    model.infer_panel = inject
    for i, item in enumerate(items, 1):
        out = os.path.join(OUT_ROOT, "rt_" + item["name"])
        run_one(item, "A_ROUNDTRIP", out)
        print("RT", i, item["name"], flush=True)

    with open(os.path.join(OUT_ROOT, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print("wrote", OUT_ROOT)


if __name__ == "__main__":
    main()
