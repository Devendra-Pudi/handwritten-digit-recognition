"""Non-destructive environment check.

Dependency installation belongs to the caller or a virtual environment; this
script intentionally never uninstalls packages or modifies the interpreter.
"""
from importlib.util import find_spec


def main():
    required = {"tensorflow": "tensorflow", "numpy": "numpy", "Pillow": "PIL", "tkinter": "tkinter"}
    missing = [name for name, module in required.items() if find_spec(module) is None]
    if missing:
        print("Missing: " + ", ".join(missing))
        print("Install Python packages with: python -m pip install -r requirements.txt")
        if "tkinter" in missing:
            print("On Linux, install tkinter through your OS package manager (for example python3-tk).")
        return 1
    print("Environment looks ready. Start the drawing app with: python ui.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
