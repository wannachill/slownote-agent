"""项目路径校验；供 MCP 子进程轻量复用。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def project_path(path: str | Path) -> Path:
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("运行文件必须放在当前项目下。")
    return resolved


def validate_runtime_path(path: str | Path, *, suffix: str = "") -> Path:
    runtime = ROOT / "data" / "runtime"
    resolved = project_path(path)
    if project_path(runtime) != runtime or resolved == runtime or not resolved.is_relative_to(runtime):
        raise ValueError("运行路径须位于项目 data/runtime 下。")
    if suffix and resolved.suffix != suffix:
        raise ValueError(f"运行文件必须以 {suffix} 结尾。")
    if suffix == ".sqlite3" and any(resolved.with_name(resolved.name + ext).is_symlink() for ext in ("-journal", "-wal", "-shm")):
        raise ValueError("SQLite 临时文件不能是符号链接。")
    return resolved
