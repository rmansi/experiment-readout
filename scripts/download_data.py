"""Download the two public randomized experiments used in the case studies.

* Hillstrom MineThatData e-mail test (64,000 customers, 3 arms).
* Criteo uplift v2.1 (13.98M users, 85/15 treatment/control).
"""

from pathlib import Path
from urllib.request import urlretrieve

DATA = Path(__file__).resolve().parents[1] / "data"

HILLSTROM = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
CRITEO = "https://huggingface.co/api/datasets/criteo/criteo-uplift/parquet/default/train/{i}.parquet"


def main() -> None:
    DATA.mkdir(exist_ok=True)
    target = DATA / "hillstrom.csv.gz"
    if not target.exists():
        print("downloading Hillstrom ...")
        urlretrieve(HILLSTROM, target)
    (DATA / "criteo").mkdir(exist_ok=True)
    for i in range(4):
        target = DATA / "criteo" / f"{i}.parquet"
        if not target.exists():
            print(f"downloading Criteo shard {i} (~90 MB) ...")
            urlretrieve(CRITEO.format(i=i), target)
    print("done")


if __name__ == "__main__":
    main()
