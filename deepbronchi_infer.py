#!/usr/bin/env python3
"""DeepBronchi: local CT DICOM/NIfTI -> airway masks, in one Python file.

Network and preprocessing extracted from the existing v1.0 inference package.
Requires a separate UNet+s_d checkpoint; no project imports or online downloads.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Sequence
import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
from scipy import ndimage

class InitWeights_He(object):

    def __init__(self, neg_slope=0.01):
        self.neg_slope = neg_slope

    def __call__(self, module):
        if isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d) or isinstance(module, nn.ConvTranspose2d) or isinstance(module, nn.ConvTranspose3d):
            module.weight = nn.init.kaiming_normal_(module.weight, a=0.01)
            if module.bias is not None:
                module.bias = nn.init.constant_(module.bias, 0)

class Encoder(nn.Module):

    def __init__(self, in_channels, channels=8):
        super(Encoder, self).__init__()
        self._in_channels = in_channels
        self._channels = channels
        self.conv1: nn.Module
        self.pooling = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv1 = nn.Sequential(nn.Conv3d(in_channels=self._in_channels, out_channels=self._channels, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels), nn.ReLU(inplace=True), nn.Conv3d(self._channels, self._channels * 2, 3, 1, 1), nn.InstanceNorm3d(self._channels * 2), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv3d(self._channels * 2, self._channels * 2, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels * 2), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 2, self._channels * 4, 3, 1, 1), nn.InstanceNorm3d(self._channels * 4), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv3d(self._channels * 4, self._channels * 4, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels * 4), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 4, self._channels * 8, 3, 1, 1), nn.InstanceNorm3d(self._channels * 8), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv3d(self._channels * 8, self._channels * 8, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels * 8), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 8, self._channels * 16, 3, 1, 1), nn.InstanceNorm3d(self._channels * 16), nn.ReLU(inplace=True))

    def forward(self, input):
        conv1 = self.conv1(input)
        x = self.pooling(conv1)
        conv2 = self.conv2(x)
        x = self.pooling(conv2)
        conv3 = self.conv3(x)
        x = self.pooling(conv3)
        conv4 = self.conv4(x)
        x = self.pooling(conv4)
        return ([conv4, conv3, conv2, conv1], x)

class Decoder(nn.Module):

    def __init__(self, channels, out_channels=1):
        super(Decoder, self).__init__()
        self._channels = channels
        self._out_channels = out_channels
        self.upsampling = nn.Upsample(scale_factor=2)
        self.conv5 = nn.Sequential(nn.Conv3d(self._channels * 16, self._channels * 16, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels * 16), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 16, self._channels * 32, 3, 1, 1), nn.InstanceNorm3d(self._channels * 32), nn.ReLU(inplace=True))
        self.conv6 = nn.Sequential(nn.Conv3d(self._channels * 32 + self._channels * 16, self._channels * 16, kernel_size=3, stride=1, padding=1), nn.InstanceNorm3d(self._channels * 16), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 16, self._channels * 16, 3, 1, 1), nn.InstanceNorm3d(self._channels * 16), nn.ReLU(inplace=True))
        self.conv7 = nn.Sequential(nn.Conv3d(self._channels * 16 + self._channels * 8, self._channels * 8, 3, 1, 1), nn.InstanceNorm3d(self._channels * 8), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 8, self._channels * 8, 3, 1, 1), nn.InstanceNorm3d(self._channels * 8), nn.ReLU(inplace=True))
        self.conv8 = nn.Sequential(nn.Conv3d(self._channels * 8 + self._channels * 4, self._channels * 4, 3, 1, 1), nn.InstanceNorm3d(self._channels * 4), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 4, self._channels * 4, 3, 1, 1), nn.InstanceNorm3d(self._channels * 4), nn.ReLU(inplace=True))
        self.conv9 = nn.Sequential(nn.Conv3d(self._channels * 4 + self._channels * 2, self._channels * 2, 3, 1, 1), nn.InstanceNorm3d(self._channels * 2), nn.ReLU(inplace=True), nn.Conv3d(self._channels * 2, self._channels * 2, 3, 1, 1), nn.InstanceNorm3d(self._channels * 2), nn.ReLU(inplace=True))
        self.conv10 = nn.Sequential(nn.Conv3d(16, 8, 3, 1, 1), nn.InstanceNorm3d(8), nn.ReLU(inplace=True), nn.Conv3d(8, 8, 3, 1, 1), nn.InstanceNorm3d(8), nn.ReLU(inplace=True))
        self.tail = nn.Conv3d(self._channels, self._out_channels, 1, 1, 0)

    def forward(self, skip_conncet, x):
        [conv4, conv3, conv2, conv1] = skip_conncet
        conv5 = self.conv5(x)
        x = self.upsampling(conv5)
        x = torch.cat([x, conv4], dim=1)
        conv6 = self.conv6(x)
        x = self.upsampling(conv6)
        x = torch.cat([x, conv3], dim=1)
        conv7 = self.conv7(x)
        x = self.upsampling(conv7)
        x = torch.cat([x, conv2], dim=1)
        conv8 = self.conv8(x)
        x = self.upsampling(conv8)
        x = torch.cat([x, conv1], dim=1)
        conv9 = self.conv9(x)
        x = self.conv10(conv9)
        seg_output = self.tail(x)
        return (seg_output, (conv8, conv7, conv6, conv5))

class UNet(nn.Module):

    def __init__(self, in_channels=1, channels=8) -> None:
        super(UNet, self).__init__()
        self._in_channels = in_channels
        self._channels = channels
        self.encoder = Encoder(in_channels=self._in_channels, channels=self._channels)
        self.decoder_body = Decoder(channels=self._channels)

    def forward(self, input):
        skip_connect, x = self.encoder(input)
        seg_output, deep_output = self.decoder_body(skip_connect, x)
        return (seg_output, deep_output)

class Deep_dense_supervision(nn.Module):

    def __init__(self, in_channels=48, mid_channels=54, out_channels=2 * 2 * 2):
        super(Deep_dense_supervision, self).__init__()
        self.initializer = InitWeights_He(0.01)
        self.deep_dense_layer = nn.Sequential(nn.Conv3d(in_channels, mid_channels, 1, 1, 0), nn.Conv3d(mid_channels, out_channels, 1, 1, 0))
        self.sigmoid = nn.Sigmoid()
        self.apply(self.initializer)

    def forward(self, input, ds=1):
        deep_output = self.deep_dense_layer(input)
        deep_output = self.sigmoid(deep_output)
        return deep_output

class Modeling(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = UNet(in_channels=1, channels=8)
        self.sigmoid = nn.Sigmoid()
        self.head1_outs = nn.ModuleList([Deep_dense_supervision(in_channels=c, mid_channels=64, out_channels=2 ** (3 * (i + 1))) for i, c in enumerate((32, 64, 128))])

    def forward(self, volume):
        segmentation, _ = self.backbone(volume)
        return self.sigmoid(segmentation)

def load_model(checkpoint, device):
    model = Modeling()
    with torch.serialization.safe_globals([argparse.Namespace]):
        data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = data.get('model_state_dict', data.get('state_dict', data))
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()

def lumTrans(img: np.ndarray) -> np.ndarray:
    """Clip CT values to [-1000, 400] HU and map them to uint8 [0, 255]."""
    lungwin = np.array([-1000.0, 400.0])
    newimg = (img - lungwin[0]) / (lungwin[1] - lungwin[0])
    newimg[newimg < 0] = 0
    newimg[newimg > 1] = 1
    return (newimg * 255).astype('uint8')

def _starts(length: int, patch: int, stride: int) -> list[int]:
    if stride <= 0 or patch <= 0:
        raise ValueError('cube size and stride must be positive')
    if stride > patch:
        raise ValueError('stride cannot exceed cube size (this would leave gaps)')
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts

def _segmentation_output(model_output: object) -> torch.Tensor:
    """Modeling returns segmentation first when auxiliary heads are enabled."""
    if isinstance(model_output, (tuple, list)):
        model_output = model_output[0]
    if not isinstance(model_output, torch.Tensor):
        raise TypeError(f'unsupported model output type: {type(model_output)!r}')
    return model_output

def sliding_window_inference(volume: np.ndarray, model: torch.nn.Module, device: torch.device, cube_size: Sequence[int], stride: Sequence[int], batch_size: int) -> np.ndarray:
    """Run overlapping cube inference and average probabilities in overlaps."""
    original_shape = tuple(volume.shape)
    padded_shape = tuple((max(n, p) for n, p in zip(original_shape, cube_size)))
    padded = np.zeros(padded_shape, dtype=np.float32)
    padded[:original_shape[0], :original_shape[1], :original_shape[2]] = volume
    axes = [_starts(n, p, s) for n, p, s in zip(padded_shape, cube_size, stride)]
    locations = [(z, y, x) for z in axes[0] for y in axes[1] for x in axes[2]]
    probability_sum = np.zeros(padded_shape, dtype=np.float32)
    overlap_count = np.zeros(padded_shape, dtype=np.float32)
    with torch.inference_mode():
        for first in range(0, len(locations), batch_size):
            batch_locations = locations[first:first + batch_size]
            patches = np.stack([padded[z:z + cube_size[0], y:y + cube_size[1], x:x + cube_size[2]] for z, y, x in batch_locations])[:, None]
            inputs = torch.from_numpy(patches).to(device=device, dtype=torch.float32)
            predictions = _segmentation_output(model(inputs)).detach().cpu().numpy()[:, 0]
            for prediction, (z, y, x) in zip(predictions, batch_locations):
                region = np.s_[z:z + cube_size[0], y:y + cube_size[1], x:x + cube_size[2]]
                probability_sum[region] += prediction
                overlap_count[region] += 1
    probabilities = probability_sum / np.maximum(overlap_count, 1)
    return probabilities[:original_shape[0], :original_shape[1], :original_shape[2]]

def keep_largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 26-connected foreground component in a 3-D mask."""
    labels, component_count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if component_count == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (labels == sizes.argmax()).astype(np.uint8)

def write_mask(mask: np.ndarray, reference: sitk.Image, destination: Path) -> None:
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(destination), True)

def read_ct(input_path: str | Path, series_uid: str | None = None) -> sitk.Image:
    """Read one series in one directory, or one scalar HU NIfTI volume.

    GDCM orders slices by geometry and applies DICOM rescale slope/intercept.
    Refuse ambiguous directories instead of silently choosing a CT series.
    """
    path = Path(input_path).expanduser().resolve()
    if path.is_dir():
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path)) or ()
        if not ids:
            raise ValueError('No DICOM series found in the input directory')
        if series_uid is None:
            if len(ids) != 1:
                raise ValueError(f'Multiple DICOM series found; specify --series-uid from {list(ids)}')
            series_uid = ids[0]
        if series_uid not in ids:
            raise ValueError('The requested DICOM Series Instance UID was not found')
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path), series_uid))
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.SetOutputPixelType(sitk.sitkFloat32)
        image = reader.Execute()
        for index in range(len(reader.GetFileNames())):
            if not reader.HasMetaDataKey(index, '0008|0060'):
                raise ValueError('Missing DICOM modality; expected CT')
            if reader.GetMetaData(index, '0008|0060').strip() != 'CT':
                raise ValueError('DICOM modality must be CT')
    elif path.is_file() and path.name.lower().endswith(('.nii', '.nii.gz')):
        if series_uid is not None:
            raise ValueError('--series-uid is only valid for DICOM directories')
        image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    else:
        raise ValueError('Input must be an existing DICOM series directory or .nii/.nii.gz file')
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or min(image.GetSize()) < 2:
        raise ValueError('Expected a scalar 3D CT volume, with at least two voxels per axis')
    if not all(np.isfinite(image.GetSpacing())) or min(image.GetSpacing()) <= 0:
        raise ValueError('Invalid CT voxel spacing')
    return image


def predict(
    input_path: str | Path,
    output_dir: str | Path,
    checkpoint: str | Path = Path(__file__).resolve().parent / 'weights/model_weight.ckpt',
    *,
    device: str = 'cuda:0',
    series_uid: str | None = None,
    cube_size: Sequence[int] = (128, 128, 128),
    stride: Sequence[int] = (64, 64, 64),
    batch_size: int = 1,
    threshold: float = 0.5,
    save_probability: bool = False,
) -> dict:
    """Complete single-case inference; returns output paths and parameters.

    Output directory must not already exist. A failed run leaves no completed
    output directory. Arrays use Z,Y,X; SimpleITK geometry uses X,Y,Z.
    """
    started = time.monotonic()
    cube_size, stride = tuple(cube_size), tuple(stride)
    if len(cube_size) != 3 or any(not isinstance(p, int) or p < 32 or p % 16 for p in cube_size):
        raise ValueError('Cube size must be three integer multiples of 16, each at least 32')
    if len(stride) != 3 or any(not isinstance(s, int) or s < 1 or s > p for s, p in zip(stride, cube_size)):
        raise ValueError('Stride must be three positive integers no greater than cube size')
    if not isinstance(batch_size, int) or batch_size < 1 or not 0 <= threshold <= 1:
        raise ValueError('Invalid batch size or threshold')
    selected = torch.device(device)
    if selected.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA devices are supported')
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu to run on CPU')
        if (selected.index or 0) >= torch.cuda.device_count():
            raise ValueError('Requested CUDA device is unavailable')
    destination = Path(output_dir).expanduser().resolve()
    source = Path(input_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    if destination.exists():
        raise FileExistsError('Output directory already exists; choose a new directory')
    if destination == source or destination in source.parents:
        raise ValueError('Output directory must not contain the input')
    print('[1/5] Read CT', flush=True)
    reference = read_ct(source, series_uid)
    hu = sitk.GetArrayFromImage(reference)
    if not np.isfinite(hu).all():
        raise ValueError('CT contains NaN or infinity')
    print('[2/5] Clip HU [-1000, 400], quantize uint8, normalize /255', flush=True)
    volume = lumTrans(hu).astype(np.float32) / 255.0
    del hu
    print('[3/5] Load UNet + s_d checkpoint (strict=True)', flush=True)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = load_model(checkpoint, selected)
    print('[4/5] Sliding-window inference and overlap averaging', flush=True)
    probability = sliding_window_inference(volume, model, selected, cube_size, stride, batch_size)
    if not np.isfinite(probability).all() or np.min(probability) < 0 or np.max(probability) > 1:
        raise RuntimeError('Model produced invalid probabilities')
    mask = (probability > threshold).astype(np.uint8)
    largest = keep_largest_connected_component(mask)
    print('[5/5] Save binary mask, largest 26-connected component and geometry', flush=True)
    outputs = {'airway': str(destination / 'airway.nii.gz'),
               'airway_largest_cc': str(destination / 'airway_largest_cc.nii.gz')}
    if save_probability:
        outputs['probability'] = str(destination / 'probability.nii.gz')
    metadata = dict(
        model='UNet + s_d', checkpoint_sha256=checkpoint_hash,
        preprocessing='HU clip [-1000,400] -> uint8 [0,255] -> float32 /255',
        resampling=False, reorientation=False, size_xyz=list(reference.GetSize()),
        spacing_xyz=list(reference.GetSpacing()), origin_xyz=list(reference.GetOrigin()),
        direction=list(reference.GetDirection()), cube_size_zyx=list(cube_size), stride_zyx=list(stride),
        batch_size=batch_size, threshold=threshold, threshold_operator='>', lcc_connectivity=26,
        foreground_voxels=int(mask.sum()), largest_cc_voxels=int(largest.sum()),
        device=str(selected), torch_version=str(torch.__version__), outputs=outputs,
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.deepbronchi-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'result'
        staging.mkdir()
        write_mask(mask, reference, staging / 'airway.nii.gz')
        write_mask(largest, reference, staging / 'airway_largest_cc.nii.gz')
        if save_probability:
            image = sitk.GetImageFromArray(probability.astype(np.float32))
            image.CopyInformation(reference)
            sitk.WriteImage(image, str(staging / 'probability.nii.gz'), True)
        (staging / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        # mkdir reserves the destination and prevents concurrent runs overwriting it.
        destination.mkdir()
        try:
            for file in staging.iterdir():
                file.rename(destination / file.name)
        except Exception:
            for file in destination.iterdir():
                file.unlink()
            destination.rmdir()
            raise
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='DICOM series directory or HU NIfTI')
    parser.add_argument('--output-dir', required=True, type=Path, help='New single-case output directory')
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).resolve().parent / 'weights/model_weight.ckpt')
    parser.add_argument('--series-uid', help='Select one series when the DICOM directory has multiple series')
    parser.add_argument('--device', default='cuda:0', help='cuda:0, cuda:1, or cpu')
    parser.add_argument('--cube-size', nargs=3, type=int, default=(128, 128, 128), metavar=('Z', 'Y', 'X'))
    parser.add_argument('--stride', nargs=3, type=int, default=(64, 64, 64), metavar=('Z', 'Y', 'X'))
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--save-probability', action='store_true')
    args = parser.parse_args(argv)
    try:
        result = predict(args.input, args.output_dir, args.checkpoint, device=args.device,
                         series_uid=args.series_uid, cube_size=args.cube_size, stride=args.stride,
                         batch_size=args.batch_size, threshold=args.threshold, save_probability=args.save_probability)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result['outputs'], indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
