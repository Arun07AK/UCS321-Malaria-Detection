"""Run from the project root: PYTHONPATH=. python -m unittest discover tests"""
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from src import data_loader
from src.config import CLASSES


class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.raw, self.processed, self.models = root / "raw", root / "processed", root / "models"
        self.models.mkdir()
        for name in CLASSES:
            (self.raw / name).mkdir(parents=True)
            for i in range(50):
                (self.raw / name / f"{name}_{i:03d}.png").touch()
        build = data_loader.build_manifest
        for attr, value in {
            "DATA_PROCESSED": self.processed,
            "MODELS_DIR": self.models,
            "build_manifest": lambda: build(self.raw),
        }.items():
            patcher = mock.patch.object(data_loader, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def images(splits):
        return {name: df["path"].tolist() for name, df in splits.items()}

    def test_split_does_not_depend_on_listing_order(self):
        listing = Path.iterdir
        results = []
        for reverse in (False, True):
            def iterdir(folder, reverse=reverse):
                return iter(sorted(listing(folder), reverse=reverse))

            with mock.patch.object(Path, "iterdir", iterdir):
                train, val, test = data_loader.split_manifest(data_loader.build_manifest())
            results.append(self.images({"train": train, "val": val, "test": test}))
        self.assertEqual(*results)

    def test_saved_split_is_kept_when_images_change(self):
        first = self.images(data_loader.load_split_manifests())
        (self.raw / CLASSES[0] / "added_later.png").touch()
        self.assertEqual(self.images(data_loader.load_split_manifests()), first)
        with self.assertRaises(FileExistsError):
            data_loader.save_split_manifests()
        self.assertEqual(self.images(data_loader.load_split_manifests()), first)

    def test_incomplete_split_is_not_replaced(self):
        data_loader.load_split_manifests()
        (self.processed / "val_manifest.csv").unlink()
        train = (self.processed / "train_manifest.csv").read_bytes()
        (self.raw / CLASSES[0] / "added_later.png").touch()
        with self.assertRaisesRegex(FileNotFoundError, "val_manifest.csv"):
            data_loader.load_split_manifests()
        self.assertEqual((self.processed / "train_manifest.csv").read_bytes(), train)

    def test_new_split_next_to_trained_models_warns(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data_loader.load_split_manifests()  # nothing trained yet: no warning
        for manifest in self.processed.iterdir():
            manifest.unlink()
        (self.models / "baseline_cnn.keras").touch()
        with self.assertWarnsRegex(UserWarning, "no saved split"):
            data_loader.load_split_manifests()


if __name__ == "__main__":
    unittest.main()
