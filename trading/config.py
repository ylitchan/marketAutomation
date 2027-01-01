"""运行文件仍在原启动脚本所在目录。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
BINANCE_REQUEST_LOG = ROOT / "binance_requests.log"
STATE_FILES = {"AUTOBN": ROOT / "alert_all.json", "AUTOA": ROOT / "alert_all_A.json"}
