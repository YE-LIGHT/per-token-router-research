import json
import os
import re

import numpy as np
import opencc
import librosa
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
WS = os.environ.get("VOICE_WORKSPACE", os.getcwd())
GEN = os.environ.get("SENTENCE_GEN_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "sentence_classifier", "gen"))
TEST = os.environ.get("BASELINE_ALL_DIR", os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "baseline_all"))
OUT = os.path.join(os.environ.get("VOICE_OUT_DIR", "outputs"), "reports", "sentence_classifier.json")
CC = opencc.OpenCC("t2s")
PUNCT = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()《》【】\[\]—…·]+")


def norm(s):
    return PUNCT.sub("", CC.convert(str(s)))


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    r = norm(ref)
    return lev(r, norm(hyp)) / max(1, len(r))


def punct_count(s):
    return sum(1 for c in s if c in "，。！？、；：")


def main():
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "whisper-turbo"), device="cuda", compute_type="int8_float16")

    def asr_feat(path, text):
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        segs, _ = model.transcribe(y, language="zh", beam_size=5, vad_filter=False,
                                   condition_on_previous_text=False, temperature=0.0)
        segs = list(segs)
        hyp = "".join(s.text for s in segs)
        avg_lp = float(np.mean([s.avg_logprob for s in segs])) if segs else -10.0
        return {"hyp": hyp, "cer": cer(text, hyp), "logprob": avg_lp, "dur": len(y) / 16000}

    gen = json.load(open(os.path.join(GEN, "metrics.json"), encoding="utf-8"))
    # A/B rows are keyed; pair by name
    pairs = {}
    for label in ("GROUP_A", "GROUP_B"):
        for r in gen.get(label, []):
            pairs.setdefault(r["name"], {})[label] = r
    rows = []
    for name, p in pairs.items():
        if "GROUP_A" not in p or "GROUP_B" not in p:
            continue
        fa = asr_feat(p["GROUP_A"]["wav"], p["GROUP_A"]["text"])
        fb = asr_feat(p["GROUP_B"]["wav"], p["GROUP_B"]["text"])
        X = [len(p["GROUP_A"]["text"]), punct_count(p["GROUP_A"]["text"]),
             p["GROUP_A"]["dur"], p["GROUP_B"]["dur"],
             fa["logprob"], fb["logprob"],
             abs(p["GROUP_A"]["dur"] - p["GROUP_B"]["dur"])]
        rows.append({"name": name, "X": X, "cer_a": fa["cer"], "cer_b": fb["cer"],
                     "label": 1 if fb["cer"] < fa["cer"] else 0})
    print("train rows", len(rows))
    # simple 80/20 split by order
    rng = np.random.default_rng(20261201)
    idx = rng.permutation(len(rows))
    n_val = max(1, int(len(rows) * 0.2))
    val = [rows[i] for i in idx[:n_val]]
    tr = [rows[i] for i in idx[n_val:]]
    scaler = StandardScaler().fit([r["X"] for r in tr])
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(scaler.transform([r["X"] for r in tr]), [r["label"] for r in tr])
    val_prob = clf.predict_proba(scaler.transform([r["X"] for r in val]))[:, 1]
    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.2, 0.8, 25):
        acc = float(((val_prob > thr) == (np.array([r["label"] for r in val]) == 1)).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    print("val_acc", best_acc, "thr", best_thr)

    # test
    ev = json.load(open(os.path.join(TEST, "eval_force_ab.json"), encoding="utf-8"))
    tm = json.load(open(os.path.join(TEST, "metrics.json"), encoding="utf-8"))
    wav_a = {r["name"]: r["wav"] for r in tm["GROUP_A"]}
    wav_b = {r["name"]: r["wav"] for r in tm["GROUP_B"]}
    arows = {r["name"]: r for r in ev["GROUP_A"]["rows"]}
    brows = {r["name"]: r for r in ev["GROUP_B"]["rows"]}
    test = []
    for name in arows:
        if name not in brows:
            continue
        a, b = arows[name], brows[name]
        fa = asr_feat(wav_a[name], a["text"])
        fb = asr_feat(wav_b[name], b["text"])
        X = [len(a["text"]), punct_count(a["text"]), a["dur"], b["dur"],
             fa["logprob"], fb["logprob"], abs(a["dur"] - b["dur"])]
        p = float(clf.predict_proba(scaler.transform([X]))[0, 1])
        test.append({"name": name, "p": p, "use_b": p > best_thr,
                     "cer_a": a["cer"], "cer_b": b["cer"]})
    sel = [(r["cer_b"] if r["use_b"] else r["cer_a"]) for r in test]
    out = {
        "train_n": len(rows), "val_n": len(val), "test_n": len(test),
        "val_acc": best_acc, "threshold": best_thr,
        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
        "test_cer_a": float(np.mean([r["cer_a"] for r in test])),
        "test_cer_b": float(np.mean([r["cer_b"] for r in test])),
        "test_cer_selected": float(np.mean(sel)),
        "test_use_b_rate": float(np.mean([r["use_b"] for r in test])),
        "test_oracle": float(np.mean([min(r["cer_a"], r["cer_b"]) for r in test])),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
