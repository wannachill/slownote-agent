"""临时目录收尾工具自身的回归：删得掉、不误删、GC 不提前删。

这三条都是踩过坑的：`TemporaryDirectory.__del__` 曾在测试中途删掉 Chroma 段；
`sweep_stale` 的 `rag-` 前缀曾把固定的 `rag-lab/` 索引一起匹配掉。
"""

import gc
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    from .support import KEEP_DIRS, release_chroma, remove_tree, sweep_stale, temp_namespace
except ImportError:
    from support import KEEP_DIRS, release_chroma, remove_tree, sweep_stale, temp_namespace


class TempNamespaceTests(unittest.TestCase):
    def setUp(self) -> None:
        # 用系统临时目录，避免本测试自己被 sweep_stale 当成 targets。
        self.root = Path(tempfile.mkdtemp(prefix='support-test-', dir=tempfile.gettempdir()))

    def tearDown(self) -> None:
        remove_tree(self.root, attempts=3)

    def test_cleanup_removes_the_directory(self):
        ns = temp_namespace('probe-', root=self.root)
        self.assertTrue(ns.path.is_dir())
        ns.cleanup()
        self.assertFalse(ns.path.exists())

    def test_namespace_has_no_del_so_gc_never_deletes_mid_test(self):
        ns = temp_namespace('probe-', root=self.root)
        path = ns.path
        del ns
        gc.collect()
        self.assertTrue(path.exists(), '临时目录不能在对象被回收时消失')

    def test_context_manager_cleans_up_on_exception(self):
        with self.assertRaises(RuntimeError):
            with temp_namespace('probe-', root=self.root) as ns:
                path = ns.path
                raise RuntimeError('boom')
        self.assertFalse(path.exists())

    def test_name_is_usable_as_path(self):
        with temp_namespace('probe-', root=self.root) as ns:
            self.assertEqual(Path(ns).name, ns.path.name)
            self.assertEqual(str(ns), ns.name)


class SweepStaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix='sweep-test-', dir=tempfile.gettempdir()))

    def tearDown(self) -> None:
        remove_tree(self.root, attempts=3)

    def make(self, name: str, *, old: bool) -> Path:
        path = self.root / name
        path.mkdir()
        if old:
            os.utime(path, (1, 1))       # 早于本进程启动
        return path

    def test_preserves_directory_with_unknown_owner(self):
        old_directory = self.make('harness-test-old', old=True)
        self.assertEqual(sweep_stale(self.root), 0)
        self.assertTrue(old_directory.is_dir(), '旧格式目录的归属无法确认')

    def _child_command(self, source: str) -> list[str]:
        return [sys.executable, '-I', '-B', '-X', 'utf8', '-c', source,
                str(self.root), str(Path(__file__).resolve().parent)]

    def _sweep_from_peer(self) -> None:
        # 用实际的首次 TempNamespace 创建路径触发清扫，根目录指向系统临时区。
        completed = subprocess.run(self._child_command("""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
import support
support.RUNTIME_ROOT = Path(sys.argv[1])
with support.temp_namespace('probe-'):
    pass
"""), capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_concurrent_sweep_preserves_live_owner_then_cleans_orphan(self):
        command = self._child_command("""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from support import temp_namespace
root = Path(sys.argv[1])
namespace = temp_namespace('eval-case-', root=root)
(namespace.path / 'sentinel.txt').write_text('synthetic', encoding='utf-8')
(root / 'owner-ready').touch()
sys.stdin.read(1)
""")
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding='utf-8') as owner:
            try:
                deadline = time.monotonic() + 10
                while not (self.root / 'owner-ready').is_file():
                    if owner.poll() is not None:
                        self.fail(f'目录所属进程提前退出：{owner.stderr.read()}')
                    if time.monotonic() >= deadline:
                        self.fail('目录所属进程未及时就绪')
                    time.sleep(0.02)
                owned_directory, = self.root.glob('eval-case-*')
                # 明确命中旧清扫条件，避免目录时间精度让回归漏检。
                os.utime(owned_directory, (1, 1))
                self._sweep_from_peer()
                self.assertIsNone(owner.poll(), '第一次清扫时目录所属进程仍应存活')
                self.assertTrue(owned_directory.is_dir(), '另一个进程删掉了仍在使用的目录')
                self.assertEqual((owned_directory / 'sentinel.txt').read_text(encoding='utf-8'), 'synthetic')
            finally:
                if owner.poll() is None:
                    owner.kill()  # 模拟异常退出，跳过所属进程的 atexit 清理。
                owner.wait(timeout=10)

        self.assertTrue(owned_directory.is_dir(), '异常退出后目录应留给清扫进程')
        self._sweep_from_peer()
        self.assertFalse(owned_directory.exists(), '所属进程已退出，遗留目录应被清理')

    def test_never_touches_keep_dirs(self):
        self.assertIn('rag-lab', KEEP_DIRS)
        kept = self.make('rag-lab', old=True)
        cleaned = sweep_stale(self.root)
        self.assertEqual(cleaned, 0)
        self.assertTrue(kept.exists(), '固定索引目录必须留下')

    def test_ignores_unrelated_names(self):
        other = self.make('demo-9743230fc1e7', old=True)
        cleaned = sweep_stale(self.root)
        self.assertEqual(cleaned, 0)
        self.assertTrue(other.exists())


class ReleaseChromaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix='release-test-', dir=tempfile.gettempdir()))

    def tearDown(self) -> None:
        remove_tree(self.root, attempts=3)

    def test_closes_a_client_nobody_else_closed(self):
        """兜底场景：调用方忘了 close，也要能释放并删掉。"""
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(path=str(self.root / 'chroma'),
                                           settings=Settings(anonymized_telemetry=False))
        client.create_collection('probe')
        self.assertEqual(release_chroma(self.root), 1)
        remove_tree(self.root, attempts=3)
        self.assertFalse(self.root.exists())

    def test_no_system_means_zero(self):
        self.assertEqual(release_chroma(self.root), 0)
