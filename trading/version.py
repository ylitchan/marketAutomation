"""启动时计算交易包的源码指纹，不读取配置或运行数据。"""

import hashlib
import logging
import os
from pathlib import Path


def strategy_version(root: Path) -> str | None:
    """按包内相对路径稳定排序；忽略机器路径和 Git 换行转换。"""

    def fail(error):
        raise error

    digest = hashlib.sha256()
    try:
        for folder, dirs, names in os.walk(root, onerror=fail):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(names):
                if not name.endswith(".py"):
                    continue
                path = Path(folder) / name
                digest.update(path.relative_to(root).as_posix().encode("utf-8"))
                digest.update(b"\0")
                digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
                digest.update(b"\0")
    except OSError:
        logging.getLogger(__name__).exception("无法获取策略版本")
        return None
    return digest.hexdigest()[:16]


STRATEGY_VERSION = strategy_version(Path(__file__).parent)
