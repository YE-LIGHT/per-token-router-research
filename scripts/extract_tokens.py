import json
import os
import sys

import torch
import yaml
from torch import nn

AI = os.environ.get("VOICE_AI_ROOT", os.getcwd())
REPO = os.environ.get("GPT_SOVITS_ROOT", os.path.join(AI, "GPT-SoVITS"))
GSV = os.path.join(REPO, "GPT_SoVITS")
sys.path.insert(0, GSV)
os.chdir(REPO)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from module.models import SynthesizerTrnV3
from tools.my_utils import clean_path

OPT = os.path.join(REPO, "logs", os.environ.get("EVAL_EXP_V4", "eval_set_v4"))
LIST = os.environ.get("EVAL_LIST", os.path.join(os.environ.get("VOICE_DATA_DIR", "data"), "eval30.list"))
CKPT = os.path.join(GSV, "pretrained_models", "gsv-v4-pretrained", "s2Gv4.pth")
CONFIG = os.environ["SOVITS_TRAIN_CONFIG"]
HUBERT = os.path.join(OPT, "4-cnhubert")
OUT = os.path.join(OPT, "6-name2semantic-0.tsv")


def main():
    hps = yaml.safe_load(open(CONFIG, encoding="utf-8"))
    model_cfg = dict(hps["model"])
    model_cfg.pop("version", None)
    vq = SynthesizerTrnV3(
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        version="v3",
        **model_cfg,
    )
    vq = vq.half().cuda().eval()
    state = torch.load(CKPT, map_location="cpu", weights_only=False)["weight"]
    print(vq.load_state_dict(state, strict=False))
    names = []
    for line in open(LIST, encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        if len(parts) >= 4:
            names.append(os.path.basename(clean_path(parts[0])))
    out = []
    with torch.no_grad():
        for i, name in enumerate(names, 1):
            p = os.path.join(HUBERT, name + ".pt")
            if not os.path.exists(p):
                print("missing", name)
                continue
            feat = torch.load(p, map_location="cpu").half().cuda()
            codes = vq.extract_latent(feat)
            sem = " ".join(str(x) for x in codes[0, 0, :].tolist())
            out.append(f"{name}\t{sem}")
            print(i, name, len(codes[0, 0]), flush=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(out))
    print("wrote", OUT, len(out))


if __name__ == "__main__":
    main()
