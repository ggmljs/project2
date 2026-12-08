"""Extract only the four official Fashion-MNIST data files from the supplied archive."""
import argparse
from pathlib import Path
import zipfile
from config import ROOT
from data import read_idx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT.parent / "fashion-mnist-master.zip")
    p.add_argument("--output", type=Path, default=ROOT / "datasets/fashion")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        for filename in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            matching = [n for n in z.namelist() if n.endswith("/data/fashion/" + filename)]
            if len(matching) != 1:
                raise ValueError(f"无法唯一定位Fashion-MNIST文件：{filename}")
            (args.output / filename).write_bytes(z.read(matching[0]))
    for filename in args.output.glob("*.gz"):
        print(filename.name, read_idx(filename).shape)


if __name__ == "__main__":
    main()
