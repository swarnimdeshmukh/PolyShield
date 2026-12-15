"""Report Python and optional Apple Silicon acceleration availability."""
import platform
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"MPS built: {torch.backends.mps.is_built()}")
        print(f"MPS available: {torch.backends.mps.is_available()}")
    except ImportError:
        print("PyTorch: not installed (install the optional 'ml' dependencies)")
    try:
        import faiss

        print(f"FAISS: available ({faiss.__version__ if hasattr(faiss, '__version__') else 'version unknown'})")
    except ImportError:
        print("FAISS: not installed (install the optional 'ml' dependencies)")


if __name__ == "__main__":
    main()
