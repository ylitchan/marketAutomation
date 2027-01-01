"""保留原有启动命令。导入时不创建账户或启动调度。"""

import asyncio

from trading.app import main

if __name__ == "__main__":
    asyncio.run(main())
