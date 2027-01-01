import aiohttp


class HttpSession:
    def __init__(self, timeout=10):
        self.timeout = timeout
        self._session = None

    async def get(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            )
        return self._session

    async def close(self):
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
