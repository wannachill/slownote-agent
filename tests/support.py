"""测试用的临时 namespace：建在 data/runtime 下，销毁前先把 Chroma 彻底停掉。

为什么需要这个
--------------
`tempfile.TemporaryDirectory` 收尾时只做 `shutil.rmtree(ignore_errors=True)`。在 Windows 上，
Chroma 的 HNSW 索引（`data_level0.bin` 等）是内存映射文件，只要还有 system 没 stop，句柄就还挂着，
删除会失败；`ignore_cleanup_errors=True` 把失败吞掉，于是每跑一轮测试就在 `data/runtime/` 里
留下几十个几百 KB 的目录——2026-12-01 清出过 1712 项、745MB。

还有第二个坑：`TemporaryDirectory.__del__` 会在对象被回收时删除目录。测试里常见的写法是
`tmp = self.enterContext(TemporaryDirectory(...))`，只取 `tmp.name` 就丢掉引用——于是目录可能在
测试体执行到一半时被删，Chroma 读段时报 `Nothing found on disk`。这个类**没有 `__del__`**，
删除只发生在显式 `cleanup()`，从根上避开这个竞态。

三道防线
--------
1. `release_chroma()` + `gc.collect()` + `remove_tree()`：正常收尾，多数情况一次就干净；
2. `sweep_stale()`：本轮第一次建目录前，清掉能确认所属进程已退出的遗留目录；
3. `atexit`：进程退出时对本进程建过、但还没删干净的目录再试一次。

Chroma 的 mmap 释放与 `rmtree` 之间存在竞态。正常清理未完成的目录仍可由进程退出时、
或后续测试进程的清扫重试。旧格式目录缺少归属信息，自动清扫时保留。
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



def _under(child: str, parent: str) -> bool:
    """child 是否在 parent 之下（都按绝对路径规范化后比较）。"""
    try:
        return Path(child).resolve().is_relative_to(Path(parent).resolve())
    except (OSError, ValueError):
        return False


def release_chroma(path: Path | str) -> int:
    """把落在 path 之下的 Chroma system 全部 stop 掉，返回处理的 system 数。

    只碰 `persist_directory` 在 path 之内的 system，不会影响其它测试或默认索引。
    chromadb 的这两个属性是私有的，所以每一步都做存在性检查：API 变了就退化成 no-op，
    由后面的 `remove_tree` 重试兜底，而不是直接抛异常。
    """
    try:
        from chromadb.api.client import SharedSystemClient
    except Exception:            # chromadb 未安装（部分纯逻辑测试不需要它）
        return 0

    systems = getattr(SharedSystemClient, '_identifier_to_system', None)
    refcounts = getattr(SharedSystemClient, '_identifier_to_refcount', None)
    if not isinstance(systems, dict):
        return 0

    target = str(path)
    touched = 0
    for identifier in list(systems):
        system = systems.get(identifier)
        settings = getattr(system, 'settings', None)
        persist = str(getattr(settings, 'persist_directory', '') or '')
        if not persist or not _under(persist, target):
            continue
        # refcount 通常是 2（client 自身 + admin client），close() 会各减一次；
        # 这里不知道外面还持有几个 client，就把计数清到 system 真的被 pop 掉为止。
        for _ in range(8):
            if identifier not in systems:
                break
            SharedSystemClient._release_system(identifier)
        systems.pop(identifier, None)
        if isinstance(refcounts, dict):
            refcounts.pop(identifier, None)
        touched += 1
        _note('released', identifier)
    _note('release_chroma', Path(target).name, 'touched', touched)
    return touched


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
        release_chroma(entry)
        remove_tree(entry, attempts=3)
        if not entry.exists():
            cleaned += 1
    _note('sweep_stale', base.name, 'cleaned', cleaned)
    return cleaned


def _cleanup_at_exit() -> None:
    """进程收尾再试一次：这时大多数 Chroma/sqlite 句柄已经随解释器关闭释放。"""
    for path in list(_CREATED):
        if not path.exists():
            continue
        release_chroma(path)
        gc.collect()
        remove_tree(path, attempts=2, delay=0.05)


atexit.register(_cleanup_at_exit)


class TempNamespace:
    """`TemporaryDirectory` 的替代品：同样有 `.name`，退出时先停 Chroma 再删。"""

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
        release_chroma(self.path)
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
