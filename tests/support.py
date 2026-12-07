"""测试用的临时 namespace：用 PID 归属保护并可靠清理测试目录。

为什么需要这个
--------------
`tempfile.TemporaryDirectory` 收尾时只做 `shutil.rmtree(ignore_errors=True)`，删除失败会被吞掉，
于是测试可能在 `data/runtime/` 留下目录。

还有第二个坑：`TemporaryDirectory.__del__` 会在对象被回收时删除目录。测试里常见的写法是
`tmp = self.enterContext(TemporaryDirectory(...))`，只取 `tmp.name` 就丢掉引用——于是目录可能在
测试体执行到一半时被删。这个类**没有 `__del__`**，删除只发生在显式 `cleanup()`。

三道防线
--------
1. `gc.collect()` + `remove_tree()`：显式收尾，多次重试并处理只读文件；
2. `sweep_stale()`：本轮第一次建目录前，清掉能确认所属进程已退出的遗留目录；
3. `atexit`：进程退出时对本进程建过、但还没删干净的目录再试一次。

正常清理未完成的目录仍可由进程退出时、或后续测试进程的清扫重试。
旧格式目录缺少归属信息，自动清扫时保留。
"""

from __future__ import annotations

import atexit
import gc
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

RUNTIME_ROOT = Path(__file__).resolve().parent.parent / 'data' / 'runtime'

# 测试专用的临时目录前缀。固定目录（如 rag-lab、rag-lab-tests、demo-<token>）不在其中。
# 注意：别用太短的前缀——`rag-` 会连 `rag-lab/` 这种固定索引一起匹配掉，这里只列真正一次性的。
TEMP_PREFIXES = ('harness-test-', 'capabilities-', 'jev-test-', 'qa-', 'web-harness-',
                 'web-rag-', 'legacy-graph-', 'eval-case-', 'probe-')

# 即使名字撞上前缀也绝不删的固定目录：它们被文档引用或是可复用索引，删了要重建。
KEEP_DIRS = frozenset({'rag-lab', 'rag-lab-tests', 'rag-lab-chroma', 'chroma', 'eval',
                       'vosk-model-small-cn-0.22'})

_CREATED: set[Path] = set()
_SWEPT = False

# 排查用：`SLOWNOTE_TEMP_VERBOSE=1` 时把释放/删除的每一步打到 stderr。
_VERBOSE = os.environ.get('SLOWNOTE_TEMP_VERBOSE') == '1'


def _note(*parts) -> None:
    if _VERBOSE:
        print('[temp]', *parts, file=sys.stderr, flush=True)



def _force_writable(func, target, _exc):
    """rmtree 的 onexc 回调：去掉只读位再删一次。"""
    try:
        os.chmod(target, stat.S_IWRITE)
        func(target)
    except OSError:
        pass


def remove_tree(path: Path | str, attempts: int = 6, delay: float = 0.15) -> None:
    """重试删除：先正常删，失败就 gc + 退避重来，最后一遍忽略只读位。

    比 `TemporaryDirectory(ignore_cleanup_errors=True)` 多做三件事：真的重试、把只读文件改可写、
    给 `SLOWNOTE_TEMP_VERBOSE=1` 留诊断输出。仍然删不掉时不静默——会打印还剩多少文件，
    但不让测试变红（测试目标是业务逻辑，磁盘回收失败不该判业务失败）。
    """
    target = Path(path)
    if not target.exists():
        _note('skip missing', target, 'abs=', target.absolute())
        return
    for attempt in range(attempts):
        if not target.exists():
            return
        try:
            shutil.rmtree(target)
            if target.exists():
                # rmtree 返回了但目录还在：只可能是路径解析不一致或删除后被重建。
                _note('phantom deletion', target.name, 'abs=', target.absolute(), 'exists=', target.exists())
            return
        except FileNotFoundError:
            _note('gone before delete', target.name)
            return
        except OSError as exc:
            _note('rmtree failed', target.name, f'attempt={attempt + 1}', type(exc).__name__,
                  getattr(exc, 'filename', ''), str(exc)[:80])
            if attempt == attempts - 1:
                shutil.rmtree(target, onexc=_force_writable)
                if target.exists():
                    _note('gave up, still exists', target.name,
                          'files=', sum(1 for _ in target.rglob('*') if _.is_file()))
                return
            gc.collect()
            time.sleep(delay)


def _owner_has_exited(pid: int) -> bool:
    """只在操作系统能确认 PID 已退出时允许清扫。"""
    if not 0 < pid <= 0xFFFFFFFF:
        return False
    if os.name == 'nt':
        import _winapi

        # Windows 的 os.kill(pid, 0) 会终止进程。用只允许等待的句柄检查状态。
        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as exc:
            # 对有效范围内的 PID，87 表示 PID 不存在。权限不足等状态按未知处理。
            return getattr(exc, 'winerror', None) == 87
        try:
            return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
        except OSError:
            return False
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except (OSError, OverflowError):
        return False
    return False


def sweep_stale(root: Path | str | None = None) -> int:
    """只清理带归属标记且所属进程已退出的临时目录，返回清掉的个数。"""
    base = Path(root) if root is not None else RUNTIME_ROOT
    if not base.is_dir():
        return 0
    cleaned = 0
    for entry in list(base.iterdir()):
        prefix = next((prefix for prefix in TEMP_PREFIXES if entry.name.startswith(prefix)), None)
        if prefix is None or entry.name in KEEP_DIRS or not entry.is_dir():
            continue
        owner = re.fullmatch(r'pid([1-9][0-9]{0,9})-.+', entry.name.removeprefix(prefix))
        if owner is None or not _owner_has_exited(int(owner[1])):
            continue
        remove_tree(entry, attempts=3)
        if not entry.exists():
            cleaned += 1
    _note('sweep_stale', base.name, 'cleaned', cleaned)
    return cleaned


def _cleanup_at_exit() -> None:
    """进程收尾再试一次：这时多数文件句柄已随解释器关闭释放。"""
    for path in list(_CREATED):
        if not path.exists():
            continue
        gc.collect()
        remove_tree(path, attempts=2, delay=0.05)


atexit.register(_cleanup_at_exit)


class TempNamespace:
    """`TemporaryDirectory` 的替代品：同样有 `.name`，但仅显式清理目录。"""

    def __init__(self, prefix: str, root: Path | str | None = None) -> None:
        global _SWEPT
        base = Path(root) if root is not None else RUNTIME_ROOT
        base.mkdir(parents=True, exist_ok=True)
        if not _SWEPT and base.resolve() == RUNTIME_ROOT.resolve():
            # 只清扫项目自己的 data/runtime；系统临时目录里可能有别的程序的同名前缀。
            _SWEPT = True
            sweep_stale(base)
        # 创建目录时同时确定所属 PID，其他进程看到目录时就能检查归属。
        self.name: str = tempfile.mkdtemp(prefix=f'{prefix}pid{os.getpid()}-', dir=base)
        self.path = Path(self.name)
        _CREATED.add(self.path)
        _note('created', self.path.name)

    def __fspath__(self) -> str:
        return self.name

    def __str__(self) -> str:
        return self.name

    def cleanup(self) -> None:
        gc.collect()
        remove_tree(self.path)
        if self.path.exists():
            # 删不掉就留在 _CREATED 里，交给 atexit 和下一轮的 sweep_stale。
            _note('deferred to atexit', self.path.name)
        else:
            _CREATED.discard(self.path)

    def __enter__(self) -> 'TempNamespace':
        return self

    def __exit__(self, *exc_info) -> None:
        self.cleanup()


def temp_namespace(prefix: str, root: Path | str | None = None) -> TempNamespace:
    return TempNamespace(prefix, root)
