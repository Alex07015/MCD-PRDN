import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

ROOT = Path(__file__).resolve().parent


def load_spectra(path, length):
    spectra = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(spectra, torch.Tensor) or spectra.ndim != 2 or not spectra.numel():
        raise ValueError(f"Expected a nonempty [bands, spectra] tensor in {path}")
    return interpolate(spectra.T.float()[:, None], size=length, mode="linear")[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "test_data_result/paper_models_dataset_split")
    parser.add_argument("--reference", type=Path, default=ROOT.parent / "train_data/val/pt_data81rb_val.pt")
    args = parser.parse_args()
    target = load_spectra(args.reference, 512).numpy()
    pairs = {}
    for task in ("denoise", "dewax"):
        files = list(args.source.glob(f"{task}_*inputs.npz"))
        if len(files) != 1:
            raise ValueError(f"Expected one {task} input archive in {args.source}, found {len(files)}")
        with np.load(files[0], allow_pickle=False) as source:
            indices = source["sample_indices"]
            raw = source["raw"]
            np.testing.assert_array_equal(indices, np.arange(len(target)))
            np.testing.assert_array_equal(source["target"], target)
            if raw.shape != target.shape or raw.dtype != target.dtype:
                raise ValueError(f"Unexpected {task} input format")
            if not np.isfinite(raw).all() or not np.isfinite(target).all():
                raise ValueError(f"Non-finite values in {task} pairs")
            pairs[task] = dict(gt_spec=torch.from_numpy(target), env_spec=torch.from_numpy(raw),
                               path=torch.from_numpy(indices))
    output = ROOT / "test_data"
    output.mkdir(exist_ok=True)
    for task, data in pairs.items():
        torch.save(data, output / f"{task}.pt")
        print(task, tuple(data["env_spec"].shape))


if __name__ == "__main__":
    main()
