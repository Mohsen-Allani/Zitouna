"""Put the unpacked archives of the public dataset in data/raw/<class>/.

Download the archives of https://github.com/sinanuguz/CNN_olive_dataset and extract each one into a folder
of data/extracted/ with the name of the archive. The script then expects these folders:
Train1/Healthy, Train2/aculus_olearius, train3/train3, train4/train4 and test/test.

The authors' own test photos get the prefix "test_"; the others "train_".
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zitouna.config import CLASSES, RAW, ROOT

SOURCE = ROOT / "data" / "extracted"
FOLDERS = {
    "healthy": [("train", "Train1/Healthy"), ("test", "test/test/Healthy")],
    "aculus_olearius": [("train", "Train2/aculus_olearius"), ("test", "test/test/aculus_olearius")],
    "peacock_spot": [("train", "train3/train3"), ("train", "train4/train4"),
                     ("test", "test/test/olive_peacock_spot")],
}
EXPECTED = {"healthy": 1050, "aculus_olearius": 890, "peacock_spot": 1460}

for cls in CLASSES:
    (RAW / cls).mkdir(parents=True, exist_ok=True)
    for part, folder in FOLDERS[cls]:
        for p in sorted((SOURCE / folder).iterdir()):
            target = RAW / cls / f"{part}_{p.name}"
            if target.exists() and target.read_bytes() != p.read_bytes():
                raise SystemExit(f"two different photos are named {target.name}")
            shutil.copy2(p, target)
    n = len(list((RAW / cls).iterdir()))
    print(f"{cls:<18}{n:>6}", "ok" if n == EXPECTED[cls] else f"expected {EXPECTED[cls]}")
