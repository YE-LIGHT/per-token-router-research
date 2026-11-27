import argparse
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

from TTS_infer_pack.TTS import TTS, TTS_Config

OUT_ROOT = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "baseline")
REF = os.environ.get("REF_JSON", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "ref.json"))
BASE_VITS = os.environ.get("BASE_SOVITS", os.path.join(GSV, "pretrained_models", "gsv-v4-pretrained", "s2Gv4.pth"))
MODELS = {
    "GROUP_A": os.environ["GROUP_A_CKPT"],
    "GROUP_B": os.environ["GROUP_B_CKPT"],
}
LISTS = {
    "GROUP_A": os.environ["GROUP_A_TEST_LIST"],
    "GROUP_B": os.environ["GROUP_B_TEST_LIST"],
}


def load_tts(gpt):
    cfg = TTS_Config(os.path.join(GSV, "configs", "tts_infer.yaml"))
    cfg.device = "cuda"
    cfg.is_half = True
    cfg.t2s_weights_path = gpt
    cfg.vits_weights_path = BASE_VITS
    cfg.version = "v4"
    return TTS(cfg)


def read_items():
    ref = json.load(open(REF, encoding="utf-8"))
    items = []
    for label, path in LISTS.items():
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= 15:
                    break
                parts = line.rstrip("\n").split("|")
                if len(parts) < 4:
                    continue
                items.append({"label": label, "name": os.path.basename(parts[0]),
                              "text": "|".join(parts[3:])})
    return ref, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    ref, items = read_items()
    if args.limit > 0:
        items = items[: args.limit]
    os.makedirs(OUT_ROOT, exist_ok=True)
    models = {k: v for k, v in MODELS.items() if not args.model or k == args.model}
    all_metrics = {}
    for label, gpt in models.items():
        out_dir = os.path.join(OUT_ROOT, label)
        os.makedirs(out_dir, exist_ok=True)
        print(f"load {label}", flush=True)
        tts = load_tts(gpt)
        rows = []
        for i, item in enumerate(items, 1):
            if item["label"] != label:
                continue
            out = os.path.join(out_dir, item["name"])
            req = {
                "text": item["text"], "text_lang": "zh",
                "ref_audio_path": ref["wav"], "prompt_text": ref["text"], "prompt_lang": "zh",
                "top_k": 15, "top_p": 1.0, "temperature": 0.70,
                "text_split_method": "cut0", "batch_size": 1, "speed_factor": 0.95,
                "return_fragment": False, "parallel_infer": True, "seed": 20261126,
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
            rows.append({"label": label, "name": item["name"], "text": item["text"],
                         "wav": out, "sr": sr, "dur": dur,
                         "wall": time.time() - t0, "rtf": (time.time() - t0) / max(dur, 1e-6)})
            print(f"[{label}] {i}/{len(items)} {item['name']} dur={dur:.2f}s", flush=True)
        all_metrics[label] = rows
        del tts
        torch.cuda.empty_cache()
    with open(os.path.join(OUT_ROOT, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(all_metrics, fh, ensure_ascii=False, indent=2)
    print("wrote", OUT_ROOT, flush=True)


if __name__ == "__main__":
    main()
