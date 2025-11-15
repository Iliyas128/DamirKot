"""
Check if all dependencies and requirements are properly installed
"""

import sys
import os


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    
    print("✅ Python version OK")
    return True


def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {package_name}: {version}")
        return True
    except ImportError:
        print(f"❌ {package_name}: NOT INSTALLED")
        return False


def check_poppler():
    """Check if Poppler is installed (Windows)"""
    import subprocess
    try:
        result = subprocess.run(
            ['pdftoppm', '-v'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0 or 'poppler' in result.stderr.lower():
            print(f"✅ Poppler: installed")
            return True
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    
    print("❌ Poppler: NOT INSTALLED")
    print("   Download from: https://github.com/oschwartz10612/poppler-windows/releases/")
    return False


def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  CUDA not available - training will use CPU (slower)")
            return True  # Not critical
    except ImportError:
        print("⚠️  Cannot check CUDA (torch not installed)")
        return True


def check_files():
    """Check if required files exist"""
    required_files = [
        'config.yaml',
        'selected_annotations.json',
        'masked_annotations.json',
        'utils.py',
        'data_preparation.py',
        'model_trainer.py',
        'inference.py',
        'main.py'
    ]
    
    required_dirs = [
        'pdfs'
    ]
    
    all_ok = True
    
    print("\n--- Checking Files ---")
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file}: NOT FOUND")
            all_ok = False
    
    print("\n--- Checking Directories ---")
    for directory in required_dirs:
        if os.path.isdir(directory):
            # Count files in directory
            files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
            print(f"✅ {directory}/ ({len(files)} PDF files)")
        else:
            print(f"❌ {directory}/: NOT FOUND")
            all_ok = False
    
    return all_ok


def main():
    """Main check function"""
    print("=" * 80)
    print("DIGITAL INSPECTOR - Setup Check")
    print("=" * 80)
    
    results = []
    
    print("\n--- Python Version ---")
    results.append(check_python_version())
    
    print("\n--- Python Packages ---")
    packages = [
        ('ultralytics', 'ultralytics'),
        ('opencv-python', 'cv2'),
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('pdf2image', 'pdf2image'),
        ('Pillow', 'PIL'),
        ('numpy', 'numpy'),
        ('pyyaml', 'yaml'),
        ('tqdm', 'tqdm'),
        ('matplotlib', 'matplotlib'),
        ('scikit-learn', 'sklearn'),
    ]
    
    for package_name, import_name in packages:
        results.append(check_package(package_name, import_name))
    
    print("\n--- System Tools ---")
    results.append(check_poppler())
    check_cuda()
    
    print("\n--- Project Files ---")
    results.append(check_files())
    
    print("\n" + "=" * 80)
    if all(results):
        print("✅ ALL CHECKS PASSED - Ready to run!")
        print("=" * 80)
        print("\nNext steps:")
        print("  1. Run full pipeline: python main.py --mode full")
        print("  2. Or step by step:")
        print("     - Prepare data: python main.py --mode prepare")
        print("     - Train model: python main.py --mode train")
        print("     - Run inference: python main.py --mode inference --model models/best.pt --document test.pdf")
    else:
        print("❌ SOME CHECKS FAILED")
        print("=" * 80)
        print("\nPlease fix the issues above and run this script again.")
        print("\nTo install missing packages:")
        print("  pip install -r requirements.txt")
    
    return all(results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


