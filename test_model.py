"""Command-line and batch prediction helpers.

The original file mixed plotting, OpenCV, and an interactive menu. This
module now provides a predictable API and a small CLI; use ``python ui.py``
for drawing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from main import DEFAULT_MODEL_PATH, DigitRecognitionModel, preprocess_array


class DigitTester:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model = DigitRecognitionModel(model_path)
        self.model.load_model()

    def preprocess_custom_image(self, image_path):
        return preprocess_array(image_path)[0]

    def test_custom_image(self, image_path):
        digit, confidence = self.model.predict_digit(image_path)
        print(f"{Path(image_path).name}: {digit} (confidence: {confidence:.3f})")
        return digit, confidence

    def batch_test_directory(self, directory_path):
        directory = Path(directory_path)
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        results = []
        for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in extensions):
            try:
                digit, confidence = self.test_custom_image(path)
                results.append({"filename": path.name, "prediction": digit, "confidence": confidence})
            except Exception as exc:
                print(f"{path.name}: skipped ({exc})")
        return results


def main():
    parser = argparse.ArgumentParser(description="Predict handwritten digit images")
    parser.add_argument("image", nargs="?", help="image file to classify")
    parser.add_argument("--directory", type=Path, help="classify all images in a directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if bool(args.image) == bool(args.directory):
        parser.error("provide exactly one of IMAGE or --directory")
    tester = DigitTester(args.model)
    if args.image:
        tester.test_custom_image(args.image)
    else:
        tester.batch_test_directory(args.directory)


if __name__ == "__main__":
    main()
