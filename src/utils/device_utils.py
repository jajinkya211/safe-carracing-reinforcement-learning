"""
Device Detection Utility for Cross-Platform Support

Automatically detects and selects the best available compute device:
1. CUDA (NVIDIA GPUs on Windows/Linux)
2. MPS (Apple Silicon on macOS)
3. CPU (fallback)

Usage:
    from src.utils.device_utils import get_device
    device = get_device()
"""

import torch
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_device(verbose=True):
    """
    Automatically detect and return the best available device.
    
    Priority:
        1. CUDA (if available)
        2. MPS (if available on macOS)
        3. CPU (fallback)
    
    Args:
        verbose (bool): If True, print device information
    
    Returns:
        str: Device string ('cuda', 'mps', or 'cpu')
    """
    if torch.cuda.is_available():
        device = "cuda"
        if verbose:
            logger.info(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"  CUDA version: {torch.version.cuda}")
            logger.info(f"  Device count: {torch.cuda.device_count()}")
    elif torch.backends.mps.is_available():
        device = "mps"
        if verbose:
            logger.info("✓ MPS (Apple Silicon) available")
            logger.info("  Running on macOS with Metal Performance Shaders")
    else:
        device = "cpu"
        if verbose:
            logger.info("⚠ No GPU detected, using CPU")
            logger.info("  Training will be significantly slower")
    
    if verbose:
        logger.info(f"→ Selected device: {device}")
    
    return device


def get_device_info():
    """
    Get detailed information about the current device setup.
    
    Returns:
        dict: Dictionary containing device information
    """
    info = {
        "device": get_device(verbose=False),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    
    if info["cuda_available"]:
        info["cuda_version"] = torch.version.cuda
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_device_count"] = torch.cuda.device_count()
    
    return info


def test_device_computation(device=None):
    """
    Test basic tensor operations on the selected device.
    
    Args:
        device (str, optional): Device to test. If None, auto-detect.
    
    Returns:
        bool: True if operations succeed, False otherwise
    """
    if device is None:
        device = get_device(verbose=False)
    
    try:
        logger.info(f"Testing computation on {device}...")
        
        # Create test tensors
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        
        # Perform computation
        z = torch.matmul(x, y)
        result = z.sum().item()
        
        logger.info(f"✓ Computation test passed (result: {result:.2f})")
        return True
    
    except Exception as e:
        logger.error(f"✗ Computation test failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("DEVICE DETECTION TEST")
    print("=" * 60)
    
    # Get device
    device = get_device(verbose=True)
    print()
    
    # Get detailed info
    print("Device Information:")
    print("-" * 60)
    info = get_device_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    print()
    
    # Test computation
    print("Running Computation Test:")
    print("-" * 60)
    success = test_device_computation(device)
    print()
    
    if success:
        print("✓ All tests passed! Device is ready for training.")
    else:
        print("✗ Tests failed. Check your PyTorch installation.")
    
    print("=" * 60)
