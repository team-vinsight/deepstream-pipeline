from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DEFAULT_CONFIG = (
    REPO_ROOT / "configs" / "deepstream" / "config_infer_yolo26n_seg.txt"
)

DEFAULT_DEVICE = "/dev/video0"

SOURCE_WIDTH = 640
SOURCE_HEIGHT = 480
SOURCE_FRAMERATE = 30

NETWORK_WIDTH = 640
NETWORK_HEIGHT = 480

DYNAMIC_CLASS_IDS = {63, 64, 65, 66, 67}