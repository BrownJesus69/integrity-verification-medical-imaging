"""Write a deterministic synthetic MRI and Python reference normalized slabs."""

import argparse
import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from medtamper.data.slabs import extract_slab, normalize


def write_fixture(directory: Path) -> None:
    """Exercise orientation, six-connectivity, background, constant channels and edges."""
    directory.mkdir(parents=True, exist_ok=True)
    x, y, z = np.indices((16, 16, 3))
    brain = (x >= 3) & (x < 12) & (y >= 2) & (y < 13)
    image = np.zeros((16, 16, 3, 4), dtype=np.float32)
    image[..., 0] = np.where(brain, 1 + x * 0.375 + y * 1.25 + z * 3.125, 0)
    image[..., 1] = np.where(brain, -23 + x * 2.125 - y * 0.75 + z * 5.5, 17)
    image[..., 2] = np.where(brain, 7, -4)
    image[..., 3] = np.where(brain, (x - y) ** 2 * 0.0625 + z * 0.125, 900)
    # A diagonal-only satellite must not join the main component.
    image[2, 1, 0] = [1000, 2000, 3000, 4000]
    # An isolated positive component smaller than the main brain.
    image[15, 15, :] = [100, 200, 300, 400]
    affine = np.diag([-1.5, 2.0, -3.0, 1.0])
    volume = nib.Nifti1Image(image, affine)
    volume.header.set_slope_inter(1, 0)
    path = directory / "synthetic.nii.gz"
    path.write_bytes(gzip.compress(volume.to_bytes(), mtime=0))
    # Match cache.py: x,y,z,c -> z,c,y,x, with no affine-driven flips.
    cached = np.asanyarray(nib.load(path).dataobj).transpose(2, 3, 1, 0).astype(np.float32)
    normalized = normalize(cached, "mri", "branch")
    for k in (1, 3, 5):
        slabs = np.stack([extract_slab(normalized, i, k) for i in range(len(cached))])
        np.save(directory / f"slabs_{k}.npy", slabs.astype("<f4"), allow_pickle=False)
    (directory / "meta.json").write_text(
        json.dumps({"shape": list(cached.shape), "atol": 1e-6, "rtol": 1e-6}) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Write fixtures only to the explicitly supplied output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write_fixture(args.directory)


if __name__ == "__main__":
    main()
