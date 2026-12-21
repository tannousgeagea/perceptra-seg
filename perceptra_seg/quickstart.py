"""Installation check: ``python -m perceptra_seg.quickstart``.

Reports which model packages are installed, then segments a dummy image with SAM v1
(downloads its checkpoint on first run).
"""

import importlib.util
import sys
import traceback

import numpy as np

_MODEL_PACKAGES = {
    "sam_v1": ("segment_anything", "git+https://github.com/facebookresearch/segment-anything.git"),
    "sam_v2": ("sam2", "git+https://github.com/facebookresearch/sam2.git"),
    "sam_v3": ("sam3", "git+https://github.com/facebookresearch/sam3.git"),
}


def main() -> None:
    print("perceptra-seg quickstart")
    print("=" * 50)

    try:
        from perceptra_seg import Segmentor, __version__

        print(f"✓ perceptra-seg {__version__} imported")
    except ImportError as e:
        print(f"✗ Failed to import perceptra_seg: {e}")
        sys.exit(1)

    device = "cpu"
    try:
        import torch

        print(f"✓ PyTorch {torch.__version__} available")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            device = "cuda"
    except ImportError:
        print('✗ PyTorch not available (install with: pip install "perceptra-seg[torch]")')

    for model, (package, pip_spec) in _MODEL_PACKAGES.items():
        if importlib.util.find_spec(package) is not None:
            print(f"✓ {model}: {package} installed")
        else:
            print(f'- {model}: not installed (pip install "{pip_spec}")')

    try:
        print(f"\nTesting basic segmentation (sam_v1 on {device})...")
        with Segmentor(model="sam_v1", device=device) as segmentor:
            result = segmentor.segment_from_box(
                np.zeros((480, 640, 3), dtype=np.uint8), (100, 100, 300, 300), output_formats=["numpy"]
            )
        print("✓ Segmentation successful!")
        print(f"  Mask shape: {result.mask.shape}")
        print(f"  Score: {result.score:.3f}")
        print(f"  Latency: {result.latency_ms:.1f}ms")
    except Exception as e:
        print(f"✗ Test failed: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 50)
    print("All checks passed! perceptra-seg is ready to use.")


if __name__ == "__main__":
    main()
