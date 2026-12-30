"""Apply the final networks to healthy olive leaves from another country and another device.

Copy the folder raw/olea-europea/control of https://github.com/DrAlbertCruz/OQDS-GY-Dataset
to data/italy/control/.
Writes results/outside_test.csv.
"""
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zitouna.config import CLASSES, RESULTS, WEIGHTS
from zitouna.data import to_input
from zitouna.italy import load_italy
from zitouna.models import build, probabilities

NETWORKS = ("final_efficientnet_b0_mixed", "final_efficientnet_b0_photo")


def main():
    rows = []
    name, x = load_italy()
    for tag in NETWORKS:
        net = build("efficientnet_b0", pretrained=False)
        net.load_state_dict(torch.load(WEIGHTS / f"{tag}.pth", weights_only=True))
        p = probabilities(net.cuda(), x, to_input)
        for n, q in zip(name, p):
            rows.append(dict(model=tag, file=n, prediction=CLASSES[q.argmax()], confidence=round(float(q.max()), 4)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "outside_test.csv", index=False)
    print(pd.crosstab(df["model"], df["prediction"]))


if __name__ == "__main__":
    main()
