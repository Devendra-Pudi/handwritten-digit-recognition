# Handwritten Digit Recognition

A small TensorFlow/Keras MNIST classifier with a simple Python drawing UI.

## Quick start

Use a virtual environment, then install dependencies:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python setup.py                 # checks the environment; does not install/uninstall anything
python ui.py                    # draw a digit and click Predict
```

The UI loads `models/digit_recognition_model.h5` by default. If the model is
not present, train one first:

```bash
python main.py
```

The first training run downloads MNIST and can take several minutes. To test
an image without the UI:

```bash
python test_model.py path/to/digit.png
python test_model.py --directory path/to/images
python test_model.py image.png --model path/to/model.h5
```

## Project layout

- `main.py` — model definition, shared image preprocessing, training, and prediction API
- `ui.py` — minimal Tkinter canvas and image-picker UI
- `test_model.py` — scriptable single-image and directory testing
- `models/` — checked-in sample model used by the UI
- `outputs/` — generated training artifacts (ignored by Git)

## Preprocessing contract

All callers use `preprocess_array`: grayscale conversion, polarity detection,
digit cropping, square padding, 28×28 resize, and normalization to
white-on-black MNIST format. This avoids the old mismatch where the UI and
batch tester could feed differently shaped or inverted images.

## Audit notes / resolved red flags

- Removed the broken default path `./modelsdigit_recognition_model.h5`.
- Removed import-time training and plotting side effects.
- Removed OpenCV: Pillow is sufficient and reduces installation friction.
- Replaced the setup script's destructive TensorFlow uninstall/reinstall logic
  with a read-only environment check.
- Centralized model paths and preprocessing; paths are now independent of the
  current working directory.
- Training now uses sparse labels, a validation split (rather than tuning on
  the final test set), and portable `Path` output locations.
- `tkinter` is a system dependency; on Linux install it with the OS package
  manager if it is not included in Python.
