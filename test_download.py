import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reproduce


class ArchiveTests(unittest.TestCase):
    def test_verified_download(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'archive.npz'
            with patch.object(reproduce, 'SIZE', 3), patch.object(reproduce, 'SHA', hashlib.sha256(b'abc').hexdigest()), patch.object(reproduce, 'urlopen', return_value=io.BytesIO(b'abc')):
                reproduce.download(target)
                self.assertEqual(target.read_bytes(), b'abc')

    def test_reject_corrupt_download(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'archive.npz'
            with patch.object(reproduce, 'SIZE', 3), patch.object(reproduce, 'urlopen', return_value=io.BytesIO(b'bad')):
                with self.assertRaises(ValueError):
                    reproduce.download(target)
            self.assertFalse(target.exists())
