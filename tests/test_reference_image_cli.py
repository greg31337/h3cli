#!/usr/bin/env python3
"""Parser coverage without model loading or numerical rendering comparisons."""

import os
os.environ["H3_OFFLINE"] = "1"  # Tests use provisioned weights; never fetch implicitly.
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY = Path(__file__).resolve().parents[1] / 'bin/h3cli'


class ReferenceImageCLI(unittest.TestCase):
    def preflight(self, root, *options):
        return subprocess.run([str(BINARY), '--models-path', str(root/'models'), '--offline',
                               '-p', 'A toy boat.', '--width', '256', '--height', '256',
                               '--frames', '22', '--steps', '2', *options],
                              cwd=root, capture_output=True, text=True, timeout=10)

    def test_extensionless_paths_reach_model_preparation(self):
        for name, suffix, png_directory in (('portrait', '.png', False),
                                             ('portrait', '.jpg', False),
                                             ('portrait', '.jpg', True),
                                             ('with spaces', '.png', False),
                                             ('.portrait', '.jpg', False),
                                             ('literal', '', False)):
            with self.subTest(name=name, suffix=suffix, png_directory=png_directory):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    images = root/'images.v1'
                    images.mkdir()
                    (images/(name+suffix)).touch()
                    if png_directory:
                        (images/(name+'.png')).mkdir()
                    result = self.preflight(root, '--ref-image', str(Path('images.v1')/name))
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn('offline: missing required model file', result.stderr)

    def test_each_repeated_ref_image_gets_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'one.png').touch()
            (root/'two.jpg').touch()
            result = self.preflight(root, '--ref-image', 'one', '--ref-image', str(root/'two'))
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn('offline: missing required model file', result.stderr)

    def test_explicit_extensions_and_missing_paths_still_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('portrait.jpg', 'portrait.png.png', 'absent.jpeg'):
                (root/name).touch()
            for name in ('portrait.png', 'absent', 'missing'):
                with self.subTest(name=name):
                    result = self.preflight(root, '--ref-image', name)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn('--ref-image input is unavailable: '+name, result.stderr)

    def test_modes(self):
        for mode in ('match', 'high', 'max'):
            with self.subTest(mode=mode):
                p = subprocess.run(['./bin/h3cli', '--ref-image-size', mode, '--help'], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn('high (long edge 2048)', p.stdout + p.stderr)

    def test_invalid_modes(self):
        for mode in ('', 'HIGH', '2048', 'auto', 'low'):
            with self.subTest(mode=mode):
                p = subprocess.run(['./bin/h3cli', '--ref-image-size', mode, '--help'], capture_output=True, text=True)
                self.assertEqual(p.returncode, 2)
                self.assertIn('must be match, high or max', p.stderr)


if __name__ == '__main__':
    unittest.main()
