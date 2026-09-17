"""Setup script for edi - installs Python deps, FFmpeg, and Ollama models."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REQUIRED_MODELS = ["qwen2.5vl", "qwen3"]
REQUIREMENTS_FILE = Path(__file__).parent / "requirements.txt"
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
FFMPEG_DIR = Path(__file__).parent / "ffmpeg"


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command and return the result."""
    print(f"$ {' '.join(str(c) for c in cmd)}")
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def check_python() -> bool:
    """Check if Python 3.10+ is available."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        print(f"[OK] Python {version.major}.{version.minor}.{version.micro}")
        return True
    print(f"[FAIL] Python 3.10+ required, found {version.major}.{version.minor}.{version.micro}")
    return False


def check_pip() -> bool:
    """Check if pip is available."""
    result = run([sys.executable, "-m", "pip", "--version"])
    if result.returncode == 0:
        print(f"[OK] pip found: {result.stdout.strip()}")
        return True
    print("[FAIL] pip not found")
    return False


def create_venv() -> Path | None:
    """Create a virtual environment in the project directory."""
    venv_path = Path(__file__).parent / "venv"
    if venv_path.exists():
        print(f"[OK] Virtual environment already exists at {venv_path}")
        return venv_path

    print(f"[*] Creating virtual environment at {venv_path}...")
    result = run([sys.executable, "-m", "venv", str(venv_path)])
    if result.returncode != 0:
        print(f"[FAIL] Failed to create virtual environment:\n{result.stderr}")
        return None
    print(f"[OK] Virtual environment created at {venv_path}")
    return venv_path


def get_pip_path(venv_path: Path) -> Path:
    """Get path to pip in virtual environment."""
    if platform.system() == "Windows":
        return venv_path / "Scripts" / "pip.exe"
    return venv_path / "bin" / "pip"


def get_python_path(venv_path: Path) -> Path:
    """Get path to python in virtual environment."""
    if platform.system() == "Windows":
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def install_requirements(venv_path: Path) -> bool:
    """Install Python dependencies from requirements.txt."""
    pip = get_pip_path(venv_path)
    python = get_python_path(venv_path)

    # Upgrade pip
    print("[*] Upgrading pip...")
    result = run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    if result.returncode != 0:
        print(f"[WARN] pip upgrade failed: {result.stderr}")

    # Install requirements
    print(f"[*] Installing dependencies from {REQUIREMENTS_FILE}...")
    result = run([str(pip), "install", "-r", str(REQUIREMENTS_FILE)])
    if result.returncode != 0:
        print(f"[FAIL] Failed to install dependencies:\n{result.stderr}")
        return False
    print("[OK] All Python dependencies installed")
    return True


def check_ffmpeg() -> bool:
    """Check if FFmpeg is available."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        print(f"[OK] FFmpeg found: {ffmpeg}")
        return True

    # Check common winget location
    winget_path = Path(
        os.environ.get("LOCALAPPDATA", "")
    ) / "Microsoft" / "WinGet" / "Packages"
    if winget_path.exists():
        for entry in winget_path.iterdir():
            if entry.name.startswith("Gyan.FFmpeg"):
                bin_dir = next(entry.iterdir()) / "bin" / "ffmpeg.exe"
                if bin_dir.exists():
                    print(f"[OK] FFmpeg found: {bin_dir}")
                    return True

    print("[FAIL] FFmpeg not found")
    return False


def install_ffmpeg() -> bool:
    """Download and install FFmpeg."""
    if FFMPEG_DIR.exists():
        print(f"[OK] FFmpeg already downloaded at {FFMPEG_DIR}")
        ffmpeg_bin = next(FFMPEG_DIR.iterdir()) / "bin"
        os.environ["PATH"] = str(ffmpeg_bin) + os.pathsep + os.environ.get("PATH", "")
        return check_ffmpeg()

    print("[*] Downloading FFmpeg...")
    zip_path = Path(__file__).parent / "ffmpeg.zip"

    try:
        urllib.request.urlretrieve(FFMPEG_URL, zip_path)
        print("[*] Extracting FFmpeg...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(FFMPEG_DIR)
        zip_path.unlink()

        ffmpeg_bin = next(FFMPEG_DIR.iterdir()) / "bin"
        os.environ["PATH"] = str(ffmpeg_bin) + os.pathsep + os.environ.get("PATH", "")

        if check_ffmpeg():
            print("[OK] FFmpeg installed successfully")
            return True
    except Exception as e:
        print(f"[FAIL] Failed to download/install FFmpeg: {e}")
        print("   Please install FFmpeg manually: winget install FFmpeg")
        return False

    return False


def check_ollama() -> bool:
    """Check if Ollama is available."""
    ollama = shutil.which("ollama")
    if not ollama:
        print("[FAIL] Ollama not found in PATH")
        return False

    result = run(["ollama", "list"])
    if result.returncode == 0:
        print("[OK] Ollama is available")
        return True

    print("[WARN] Ollama is installed but not running")
    return False


def start_ollama() -> bool:
    """Try to start Ollama service."""
    ollama = shutil.which("ollama")
    if not ollama:
        print("[FAIL] Ollama not installed")
        return False

    print("[*] Starting Ollama service...")
    try:
        creation_flags = 0
        if platform.system() == "Windows":
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        import time
        time.sleep(3)
        result = run(["ollama", "list"])
        if result.returncode == 0:
            print("[OK] Ollama started successfully")
            return True
    except Exception as e:
        print(f"[FAIL] Failed to start Ollama: {e}")

    print("[WARN] Please start Ollama manually")
    return False


def pull_ollama_models() -> bool:
    """Pull required Ollama models."""
    ollama = shutil.which("ollama")
    if not ollama:
        print("[FAIL] Ollama not found, cannot pull models")
        return False

    result = run(["ollama", "list"])
    if result.returncode != 0:
        if not start_ollama():
            return False

    for model in REQUIRED_MODELS:
        print(f"[*] Pulling Ollama model: {model}")
        result = run(["ollama", "pull", model])
        if result.returncode != 0:
            print(f"[FAIL] Failed to pull {model}: {result.stderr}")
            return False
        print(f"[OK] Model {model} pulled successfully")

    return True


def add_ffmpeg_to_path() -> None:
    """Add FFmpeg to system PATH permanently (Windows)."""
    if platform.system() != "Windows":
        return

    ffmpeg_bin = None
    if FFMPEG_DIR.exists():
        ffmpeg_dir = next(FFMPEG_DIR.iterdir())
        ffmpeg_bin = ffmpeg_dir / "bin"

    if not ffmpeg_bin or not ffmpeg_bin.exists():
        return

    ffmpeg_bin_str = str(ffmpeg_bin.resolve())

    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0, winreg.KEY_ALL_ACCESS) as key:
            current_path, _ = winreg.QueryValueEx(key, "PATH")
            if ffmpeg_bin_str not in current_path:
                new_path = current_path + ";" + ffmpeg_bin_str
                winreg.SetValueEx(key, "PATH", 0, winreg.REG_EXPAND_SZ, new_path)
                print("[OK] FFmpeg added to PATH (restart terminal to apply)")
            else:
                print("[OK] FFmpeg already in PATH")
    except Exception as e:
        print(f"[WARN] Could not add FFmpeg to PATH automatically: {e}")
        print(f"   Add this to your PATH manually: {ffmpeg_bin_str}")


def main() -> int:
    """Main setup function."""
    print("=" * 60)
    print("edi - Project Setup")
    print("=" * 60)

    if not check_python():
        return 1

    if not check_pip():
        return 1

    print()
    venv_path = create_venv()
    if not venv_path:
        return 1

    print()
    if not install_requirements(venv_path):
        return 1

    print()
    if not check_ffmpeg():
        print("[*] FFmpeg not found, attempting to install...")
        if not install_ffmpeg():
            return 1

    print()
    add_ffmpeg_to_path()

    print()
    if not check_ollama():
        print("[WARN] Ollama is not installed or not running")
        print("   Install from: https://ollama.ai")
        print("   Then run: ollama serve")
        print("   And pull models:")
        for model in REQUIRED_MODELS:
            print(f"     ollama pull {model}")
    else:
        print()
        pull_ollama_models()

    print()
    print("=" * 60)
    print("[OK] Setup complete!")
    print("=" * 60)
    print()
    print("To activate the virtual environment:")
    if platform.system() == "Windows":
        print(f"  {venv_path}\\Scripts\\activate")
    else:
        print(f"  source {venv_path}/bin/activate")
    print()
    print("To run the project:")
    print("  python main.py <video> \"<script>\"")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
