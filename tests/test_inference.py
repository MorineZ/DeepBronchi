"""Synthetic CT tests; real checkpoint, no patient data."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import deepbronchi_infer as infer


class InferenceTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'weights/model_weight.ckpt').is_file(), 'Local checkpoint not provided')
    def test_reference_equivalence(self):
        # Independent original implementation, with the same local checkpoint.
        original = ROOT.parent / 'airway_seg_standalone/models'
        if not original.exists():
            self.skipTest('Original development source is not part of the release')
        spec = importlib.util.spec_from_file_location('reference_models', original / '__init__.py',
                                                     submodule_search_locations=[str(original)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
        from reference_models.modeling import load_model
        weights = ROOT / 'weights/model_weight.ckpt'
        current = infer.load_model(weights, torch.device('cpu'))
        reference = load_model(weights, torch.device('cpu'))
        torch.manual_seed(2)
        sample = torch.rand(1, 1, 32, 32, 32)
        with torch.inference_mode():
            torch.testing.assert_close(current(sample), reference(sample), rtol=0, atol=0)

    def test_overlap_padding_and_empty_lcc(self):
        np.testing.assert_array_equal(infer.lumTrans(np.array([-1200., -1000., -300., 400., 600.])), [0, 0, 127, 255, 255])
        volume = np.random.default_rng(3).random((9, 21, 23), dtype=np.float32)
        output = infer.sliding_window_inference(volume, torch.nn.Identity(), torch.device('cpu'),
                                                (16, 16, 16), (8, 8, 8), 3)
        np.testing.assert_allclose(output, volume, atol=1e-6)
        np.testing.assert_array_equal(infer.keep_largest_connected_component(np.zeros((4, 4, 4))), 0)
        mask = np.zeros((8, 8, 8), np.uint8)
        mask[0, 0, 0] = mask[1, 1, 1] = mask[7, 7, 7] = 1
        self.assertEqual(int(infer.keep_largest_connected_component(mask).sum()), 2)

    @unittest.skipUnless((ROOT / 'weights/model_weight.ckpt').is_file(), 'Local checkpoint not provided')
    def test_dicom_cli_real_checkpoint_geometry_and_hu(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = folder / 'dicom'
            source.mkdir()
            for series in (1, 2):
                for z in range(5):
                    image = sitk.GetImageFromArray(np.full((19, 21), -850 + 2*z, np.int16))
                    image.SetSpacing((.7, .8))
                    # Reverse filenames to test physical ordering rather than name order.
                    tags = {'0008|0060': 'CT', '0020|000e': f'1.2.826.0.1.3680043.2.1125.{series}',
                            '0020|000d': '1.2.826.0.1.3680043.2.1125.99',
                            '0020|0032': f'12\\-3\\{8+z*2}', '0020|0037': '0\\1\\0\\-1\\0\\0',
                            '0020|0013': str(z+1), '0028|0030': '0.8\\0.7',
                            '0028|1052': '-1024', '0028|1053': '2'}
                    for key, value in tags.items():
                        image.SetMetaData(key, value)
                    writer = sitk.ImageFileWriter()
                    writer.KeepOriginalImageUIDOn()
                    writer.SetFileName(str(source / f'{series}_{9-z}.dcm'))
                    writer.Execute(image)
            uid = '1.2.826.0.1.3680043.2.1125.1'
            with self.assertRaisesRegex(ValueError, 'Multiple DICOM'):
                infer.read_ct(source)
            reference = infer.read_ct(source, uid)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(reference)[:, 0, 0], [-850, -848, -846, -844, -842])
            np.testing.assert_allclose(reference.GetSpacing(), (.7, .8, 2))
            command = [sys.executable, str(ROOT / 'deepbronchi_infer.py'), '--input', str(source),
                       '--output-dir', str(folder / 'output'), '--series-uid', uid, '--device', 'cpu',
                       '--cube-size', '32', '32', '32', '--stride', '16', '16', '16', '--save-probability']
            process = subprocess.run(command, cwd=temporary, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            for name in ('airway', 'airway_largest_cc', 'probability'):
                image = sitk.ReadImage(str(folder / 'output' / f'{name}.nii.gz'))
                self.assertEqual(image.GetSize(), reference.GetSize())
                for getter in ('GetSpacing', 'GetOrigin', 'GetDirection'):
                    np.testing.assert_allclose(getattr(image, getter)(), getattr(reference, getter)())
                values = sitk.GetArrayFromImage(image)
                if name != 'probability':
                    self.assertTrue(set(np.unique(values)) <= {0, 1})
            metadata = json.loads((folder / 'output/metadata.json').read_text())
            self.assertEqual(metadata['checkpoint_sha256'], 'dc8efc869042d09530d34082652e24b59b590c5ce422334e1dc3e33743bfccdb')
            before = (folder / 'output/metadata.json').read_bytes()
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 1)
            self.assertEqual((folder / 'output/metadata.json').read_bytes(), before)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = sitk.GetImageFromArray(np.full((3, 4, 5), np.nan, np.float32))
            sitk.WriteImage(image, str(root / 'invalid.nii.gz'))
            with patch.object(infer, 'read_ct', return_value=image):
                with self.assertRaisesRegex(ValueError, 'NaN'):
                    infer.predict(root / 'invalid.nii.gz', root / 'result', device='cpu')
            self.assertFalse((root / 'result').exists())
            with self.assertRaises(ValueError):
                infer.predict(root, root / 'result', device='cpu', stride=(129, 64, 64))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
