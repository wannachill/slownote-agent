"""harness 运行入口：装配 LLM、工具、RAG、审计，对外提供统一 ask() 接口。"""

from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from openai import OpenAI

from rag import KnowledgeInvoker
from src.graph.state import RecordDraft, TurnResult
from src.guardrails.policy import draft_version, validate_draft
from src.runtime import DEEPSEEK_URL, project_path
from src.tools.mcp_client import LocalMcpReadTools, LocalMcpWriteTools
from src.tools.sqlite_feeding import open_feeding_tools

from .agent import AutonomousAgent, OpenAIClient, RuleClient
from .audit import AuditLog
from .tools import ToolResult, build_default_registry

CONFIRM_WORDS = ("确认", "确定", "记下", "好", "yes", "ok", "批准")
UNDO_WORDS = ("撤销", "撤回", "undo")


@contextmanager
def open_harness(
    *,
    offline: bool = True,
    namespace: str = "",
    llm_client: object | None = None,
) -> Iterator[tuple[AutonomousAgent, AuditLog]]:
    """构造自主 agent；offline=True 用规则客户端，保证零 key 可演示。"""
    prefix = f"data/runtime/{namespace}/" if namespace else "data/runtime/"
    mode = "offline-" if offline else ""
    records = project_path(f"{prefix}{mode}records.sqlite3")
    chroma = project_path(f"{prefix}chroma-harness")
    audit_db = project_path(f"{prefix}{mode}audit.sqlite3")
    for p in (records, audit_db):
        p.parent.mkdir(parents=True, exist_ok=True)

    audit = AuditLog(audit_db)
    with ExitStack() as stack:
        invoker = KnowledgeInvoker(corpus_dir=project_path("data/guides"), chroma_dir=chroma)
        stack.callback(invoker.close)
        try:
            invoker.index()
        except Exception:
            pass  # 索引失败时 RAG 工具返回空证据，不影响其余能力

        store = stack.enter_context(open_feeding_tools(records))
        read = LocalMcpReadTools(records, project_path("."))
        write = LocalMcpWriteTools(read)

        if llm_client is not None:
            llm = llm_client  # type: ignore[assignment]
        elif offline:
            llm = RuleClient()
        else:
            from dotenv import dotenv_values
            settings = dotenv_values(project_path(".env"), interpolate=False)
            key = (settings.get("DEEPSEEK_API_KEY") or "").strip()
            if not key:
                raise ValueError("请在 .env 配置 DEEPSEEK_API_KEY，或使用离线模式。")
            client = stack.enter_context(OpenAI(api_key=key, base_url=DEEPSEEK_URL, timeout=20, max_retries=0))
            llm = OpenAIClient(client, (settings.get("DEEPSEEK_MODEL") or "").strip() or "deepseek-v4-flash")

        state: dict[str, dict] = {"draft": {}, "last_entry_id": ""}

        def reader(query: str, baby_id: str, days: int = 1) -> ToolResult:
            now = datetime.now().astimezone()
            start = (now - timedelta(days=max(days - 1, 0))).replace(hour=0, minute=0, second=0, microsecond=0)
            end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            request = {"kind": "feeding", "start_inclusive": start, "end_exclusive": end}
            try:
                stats = read.summarize_records(baby_id, request)
                total = stats["totals_by_unit"].get("mL", 0)
                text = f"共 {stats['count']} 次喂养，合计 {total:g} mL（窗口 {days} 天）。"
                if stats["count"] == 0:
                    text += " 没有记录不代表没有喂养。"
                return ToolResult(True, text, {"count": stats["count"], "total_ml": total})
            except Exception:
                return ToolResult(False, "无法读取本地记录。")

        def propose_fn(kind: str, baby_id: str, value: float | None = None, unit: str | None = None,
                       note: str | None = None) -> ToolResult:
            draft: RecordDraft = {"kind": kind, "occurred_at": datetime.now().astimezone()}  # type: ignore[assignment]
            if value is not None and unit is not None:
                draft["value"] = value  # type: ignore[typeddict-item]
                draft["unit"] = unit    # type: ignore[typeddict-item]
            if note is not None:
                draft["note"] = note    # type: ignore[typeddict-item]
            review = validate_draft(draft)
            if review["status"] != "pass":
                return ToolResult(False, " ".join(review["reasons"]))
            version = draft_version(baby_id, f"harness-{id(state)}", draft)
            state["draft"][baby_id] = {"draft": draft, "version": version}
            preview = f"草稿：{kind}｜{value or ''} {unit or note or ''}｜draft_version={version}。尚未写入，请确认。"
            return ToolResult(True, preview, {"draft_version": version, "baby_id": baby_id})

        def commit_fn(draft_version: str, baby_id: str) -> ToolResult:
            item = state["draft"].get(baby_id)
            if not item or item["version"] != draft_version:
                return ToolResult(False, "草稿版本不匹配或已被替换，未写入。")
            draft = item["draft"]
            try:
                row = write.save_record(baby_id, draft, turn_id=f"harness-{id(state)}",
                                        confirmation_token=draft_version)
            except Exception:
                return ToolResult(False, "本地写入失败。")
            entry = audit.record(run_id=draft_version[:12], tool="commit_record", baby_id=baby_id,
                                 record_id=row["record_id"], after={"draft": str(draft)})
            state["last_entry_id"] = entry.entry_id
            state["draft"].pop(baby_id, None)
            return ToolResult(True, f"已记录 {row['record_id']}，可说「撤销」回滚。",
                              {"record_id": row["record_id"], "audit_id": entry.entry_id})

        def undo_fn(baby_id: str) -> ToolResult:
            entry_id = state["last_entry_id"]
            if not entry_id:
                return ToolResult(False, "没有可撤销的写入。")
            result = audit.undo(entry_id, deleter=lambda rid: store.delete_record(rid))
            return ToolResult(True if result.ok else False, result.message, {"record_id": result.record_id})

        registry = build_default_registry(
            reader=reader,
            invoker=invoker,
            propose_fn=propose_fn,
            commit_fn=commit_fn,
        )
        from .tools import ToolSpec
        registry.register(ToolSpec(
            name="undo_last",
            description="撤销最近一次 agent 写入。用户说撤销/撤回时用。",
            parameters={"type": "object", "additionalProperties": False, "properties": {"baby_id": {"type": "string"}}, "required": []},
            handler=lambda **kw: undo_fn(kw.get("baby_id", "default")),
            kind="commit",
        ))

        agent = AutonomousAgent(llm=llm, registry=registry, audit=audit)  # type: ignore[arg-type]
        yield agent, audit
