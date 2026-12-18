# DeepBronchi

DeepBronchi is a deep learning framework for automated airway segmentation from chest CT scans.

![Training pipeline of DeepBronchi](DeepBronchi_Train.png)

## Installation

Python 3.10 or 3.11 is recommended. From the repository root, install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU inference, use a PyTorch build compatible with your CUDA environment.

## Inference

Model weights are not included in the repository and will be released upon acceptance. Place the checkpoint at `weights/model_weight.ckpt` or specify its path using `--checkpoint`.

**DICOM CT series (GPU)**

```bash
python deepbronchi_infer.py \
  --input /path/to/dicom_series \
  --output-dir /path/to/results/case001 \
  --checkpoint weights/model_weight.ckpt \
  --device cuda:0
```

**NIfTI CT volume (CPU)**

```bash
python deepbronchi_infer.py \
  --input /path/to/ct_hu.nii.gz \
  --output-dir /path/to/results/case002 \
  --checkpoint weights/model_weight.ckpt \
  --device cpu --save-probability
```

The input must be a single CT series or a 3D CT volume in original Hounsfield units (HU). Use a new, non-existing output directory for each case.

## Outputs

| File | Description |
| --- | --- |
| `airway.nii.gz` | Binary airway segmentation |
| `airway_largest_cc.nii.gz` | Segmentation after largest connected component extraction |
| `probability.nii.gz` | Optional probability map |
| `metadata.json` | Inference configuration and image metadata |

## License

Apache License 2.0. See [LICENSE](LICENSE).
