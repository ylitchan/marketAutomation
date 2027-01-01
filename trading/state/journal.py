"""只追加已同步的完整订单事件，按成功重放的字节边界续写。"""

import json
import logging
import os
from contextlib import ExitStack


class OrderJournal:
    def __init__(self, market, state_file):
        self.market = market
        self.filename = state_file + ".orders.jsonl"
        self.sequence = 0
        self._valid_bytes = 0

    def append(self, event):
        sequence = self.sequence + 1
        payload = (
            json.dumps({"sequence": sequence, **event}, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        try:
            with open(self.filename, "r+b" if self._valid_bytes else "a+b") as stream:
                if stream.seek(0, os.SEEK_END) < self._valid_bytes:
                    raise OSError("订单恢复日志短于已确认的写入位置")
                stream.seek(self._valid_bytes)
                stream.truncate()
                try:
                    if stream.write(payload) != len(payload):
                        raise OSError("订单恢复事件未完整写入")
                    stream.flush()
                    os.fsync(stream.fileno())
                except BaseException:
                    stream.seek(self._valid_bytes)
                    stream.truncate()
                    stream.flush()
                    try:
                        os.fsync(stream.fileno())
                    except OSError:
                        pass
                    raise
                self._valid_bytes += len(payload)
                self.sequence = sequence
        except OSError:
            if self.sequence != sequence:
                raise
            # 同步成功后关闭句柄报错不能把同一次模拟成交当作未发生。
            logging.getLogger(self.market).exception("恢复事件已同步，但关闭文件失败")

    def replay(self, sequence, apply_event):
        self.sequence = sequence
        self._valid_bytes = 0
        with ExitStack() as stack:
            try:
                journal = stack.enter_context(open(self.filename, "rb"))
            except FileNotFoundError:
                return
            for line in journal:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                sequence = event["sequence"]
                if not isinstance(sequence, int) or sequence <= 0:
                    raise ValueError("订单日志序号无效")
                if sequence > self.sequence:
                    apply_event(event)
                    self.sequence = sequence
                self._valid_bytes += len(line)

    def compact(self):
        # 快照已记录序号。删除失败不会让旧事件在下次启动时重复执行。
        try:
            os.remove(self.filename)
        except FileNotFoundError:
            pass
        self._valid_bytes = 0
