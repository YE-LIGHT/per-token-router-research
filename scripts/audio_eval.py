import json
import os
import re

import opencc
import librosa
import soundfile as sf
import torch
from faster_whisper import WhisperModel

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
WS = os.environ.get("VOICE_WORKSPACE", os.getcwd())
BASE = os.environ.get("BASELINE_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "baseline"))
METRICS = os.path.join(BASE, "metrics.json")
OUT_JSON = os.path.join(BASE, "eval.json")
OUT_MD = os.path.join(BASE, "eval.md")
CC = opencc.OpenCC("t2s")
PUNCT = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()《》【】\[\]—…·]+")


def norm(s):
    s = CC.convert(str(s))
    s = PUNCT.sub("", s)
    return s


def levenshtein(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    with open(METRICS, encoding="utf-8") as fh:
        data = json.load(fh)
    model = WhisperModel(
        os.environ.get("WHISPER_MODEL", "whisper-turbo"),
        device="cuda",
        compute_type="int8_float16",
    )
    result = {}
    for name, rows in data.items():
        out = []
        for row in rows:
            audio, sr = sf.read(row["wav"], dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            segs, info = model.transcribe(
                audio,
                language="zh",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            hyp = norm("".join(s.text for s in segs))
            ref = norm(row["text"])
            ed = levenshtein(ref, hyp)
            cer = ed / max(1, len(ref))
            out.append({
                "name": row["name"],
                "text": row["text"],
                "hyp": hyp,
                "ref_len": len(ref),
                "hyp_len": len(hyp),
                "ed": ed,
                "cer": cer,
                "dur": row["dur"],
                "rtf": row["rtf"],
            })
            print(f"[{name}] {row['name']} dur={row['dur']:.2f}s cer={cer:.3f} ref={len(ref)} hyp={len(hyp)}", flush=True)
        cers = [x["cer"] for x in out]
        durs = [x["dur"] for x in out]
        result[name] = {
            "samples": len(out),
            "cer_mean": sum(cers) / len(cers),
            "cer_median": sorted(cers)[len(cers) // 2],
            "empty_like": sum(1 for x in out if x["dur"] < 0.6),
            "dur_mean": sum(durs) / len(durs),
            "rows": out,
        }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("# Phase 0 B0/B1 基线评估\n\n")
        for name, r in result.items():
            fh.write(f"## {name}\n\n")
            fh.write(f"- samples: {r['samples']}\n")
            fh.write(f"- CER mean / median: {r['cer_mean']:.4f} / {r['cer_median']:.4f}\n")
            fh.write(f"- empty(<0.6s): {r['empty_like']}\n")
            fh.write(f"- duration mean: {r['dur_mean']:.2f}s\n\n")
        fh.write("## per sample\n\n")
        for name, r in result.items():
            fh.write(f"### {name}\n")
            for x in r["rows"]:
                fh.write(f"- {x['name']}: dur={x['dur']:.2f}s CER={x['cer']:.3f} hyp={x['hyp']!r}\n")
            fh.write("\n")
    for name, r in result.items():
        print(f"{name}: CER mean={r['cer_mean']:.4f} median={r['cer_median']:.4f} empty={r['empty_like']}/{r['samples']} dur={r['dur_mean']:.2f}s")
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
