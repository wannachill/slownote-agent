"""harness 装配：MCP 只读取数，授权写入和审计使用同一本地事务服务。"""

import json
import logging
import math
import os
import re
from contextlib import ExitStack, contextmanager
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Callable, Iterator
from uuid import uuid4

import httpx
from openai import OpenAI

from rag import KnowledgeInvoker
from src.agents.health_advisor import HealthAdvisor
from rag.rerank import DEFAULT_LEXICAL_THRESHOLD, get_reranker
from rag.store import ChromaInitLockTimeout, is_chroma_sharing_error
from src.guardrails.policy import read_window, validate_draft
from src.memory.profile import ProfileConflict, SQLiteProfileStore
from src.paths import ROOT, project_path, validate_runtime_path
from src.runtime import DEEPSEEK_URL
from src.skills.weekly_report import generate_weekly_report
from src.tools.mcp_client import LocalMcpReadTools, PersistentStdioSession

from context import Budget, CompressionStore, TurnLog

from .agent import AutonomousAgent, LLMClient, OpenAIClient, RuleClient, SHANGHAI, explicit_proposal
from .audit import AuditLog
from .fast_route import GuideRouter, JevGuideRouter
from .memory import CheckpointConflict, DraftCheckpoint
from .tools import ToolContext, ToolResult, build_default_registry

LOGGER = logging.getLogger(__name__)


class HarnessConfigError(ValueError):
    """可直接呈现给用户的固定配置提示，不含配置值。"""


@contextmanager
def open_harness(*, offline: bool = True, namespace: str = '', llm_client: LLMClient | None = None,
                 session: str | None = None, guide_min_score: float | None = None,
                 jev_synthetic: bool = False, guide_router: GuideRouter | None = None,
                 context_budget: Budget | None = None,
                 read_session_factory: Callable[[Path, Path], PersistentStdioSession] | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(SHANGHAI)) -> Iterator[tuple[AutonomousAgent, AuditLog]]:
    """离线使用规则替身；默认库与旧 Graph 分开，不迁移或修改已有库。"""
    # 生产装配只接受显式合成演示开关；guide_router 注入用于进程内替身和离线契约测试。
    if jev_synthetic and (offline or guide_router is not None):
        raise HarnessConfigError('Jev 合成演示不能与离线模式或注入路由同时启用。')
    jev_key = os.environ.get('TYPESAFE_API_KEY', '').strip() if jev_synthetic else ''
    if jev_synthetic and not jev_key:
        raise HarnessConfigError('Jev 合成演示需要设置 TYPESAFE_API_KEY。')
    if namespace and not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', namespace):
        raise HarnessConfigError('invalid runtime namespace')
    if session is not None and not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', session):
        raise HarnessConfigError('invalid local session name')
    # 配置错误必须在初始化模型、SQLite、索引前报出，不能混成检索故障。
    raw_threshold = os.environ.get('SLOWNOTE_RAG_LEXICAL_THRESHOLD', DEFAULT_LEXICAL_THRESHOLD)
    try:
        threshold = float(raw_threshold if guide_min_score is None else guide_min_score)
    except (TypeError, ValueError):
        raise HarnessConfigError('SLOWNOTE_RAG_LEXICAL_THRESHOLD must be a finite number in [0, 1]') from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise HarnessConfigError('SLOWNOTE_RAG_LEXICAL_THRESHOLD must be a finite number in [0, 1]')
    prefix = f'data/runtime/{namespace}/' if namespace else 'data/runtime/'
    mode = 'offline' if offline else 'online'
    records = validate_runtime_path(f'{prefix}harness-{mode}-records.sqlite3', suffix='.sqlite3')
    # 摘要缓存单独一个库：它是可丢的派生数据，混进 records 会让人分不清哪个文件是证据。
    context_db = validate_runtime_path(f'{prefix}harness-{mode}-context.sqlite3', suffix='.sqlite3')
    # 对话轮次再单独一个库：它和摘要库的语义正相反——删了摘要只是回到整段重算，
    # 删了对话就是这段会话真没了。放同一个文件，用户没法判断删哪个安全。
    dialog_db = validate_runtime_path(f'{prefix}harness-{mode}-dialog.sqlite3', suffix='.sqlite3')
    chroma = validate_runtime_path(f'{prefix}chroma-harness-{mode}')
    with ExitStack() as stack:
        if jev_synthetic:
            transport = stack.enter_context(httpx.Client(timeout=2.0, trust_env=False, follow_redirects=False))
            guide_router = JevGuideRouter(transport, jev_key)
        if llm_client is not None:
            llm = llm_client
        elif offline:
            llm = RuleClient()
        else:
            from dotenv import dotenv_values

            settings = dotenv_values(project_path('.env'), interpolate=False)
            key = (settings.get('DEEPSEEK_API_KEY') or '').strip()
            if not key:
                raise HarnessConfigError('请在 .env 配置 DEEPSEEK_API_KEY，或使用离线模式。')
            client = stack.enter_context(OpenAI(api_key=key, base_url=DEEPSEEK_URL, timeout=20, max_retries=0))
            llm = OpenAIClient(client, (settings.get('DEEPSEEK_MODEL') or '').strip() or 'deepseek-v4-flash')

        def select_guide(prompt: str, payload: str) -> dict:
            from src.models.deepseek import ModelResponseError
            # 独立系统提示词和空工具白名单，固定 JSON 只用于选证据，永不展示模型正文。
            try:
                pick = llm.decide([{'role': 'system', 'content': prompt}, {'role': 'user', 'content': payload}], [])
                parsed = json.loads(pick.text) if not pick.calls else None
                if not isinstance(parsed, dict):
                    raise ValueError('expected citation selection object')
                return parsed
            except Exception as error:
                LOGGER.warning('harness.guide_selection_failed')
                raise ModelResponseError('guide selection unavailable') from error

        advisor = HealthAdvisor(select=None if offline else select_guide)

        records.parent.mkdir(parents=True, exist_ok=True)
        audit = AuditLog(records)
        session_id = f'named:{session}' if session is not None else f'ephemeral:{uuid4().hex}'
        checkpoint = DraftCheckpoint(records, session_id) if session is not None else None
        # 临时会话没有稳定身份，摘要也就无从复用；更重要的是不该把用户原话落进磁盘。
        context_store = CompressionStore(context_db) if session is not None else None
        # 对话轮次同理：只有具名会话才有「下次回来接着聊」这回事。
        turns = TurnLog(dialog_db, session_id) if session is not None else None
        profiles = SQLiteProfileStore(records)
        if read_session_factory is None:
            read_session = PersistentStdioSession(records, ROOT)
            stack.callback(read_session.close)
        else:
            # 注入者拥有会话生命周期，页面重跑时不能随单轮 runtime 关闭。
            read_session = read_session_factory(records, ROOT)
        read = LocalMcpReadTools(records, ROOT, transport=read_session)
        guide_invoker: KnowledgeInvoker | None = None
        guide_init_failed = False

        def get_guide_invoker() -> KnowledgeInvoker | None:
            nonlocal guide_invoker, guide_init_failed
            if guide_invoker is not None or guide_init_failed:
                return guide_invoker
            candidate = None
            try:
                candidate = KnowledgeInvoker(corpus_dir=project_path('data/guides'), chroma_dir=chroma,
                                             reranker=get_reranker(min_score=threshold))
                candidate.index()
            except Exception as error:
                if candidate is not None:
                    candidate.close()
                LOGGER.warning('harness.guide_index_failed')
                # 锁可能在下轮提问前释放。其余初始化故障仍在本次 runtime 内记住。
                guide_init_failed = not (isinstance(error, ChromaInitLockTimeout)
                                         or is_chroma_sharing_error(error))
                return None
            stack.callback(candidate.close)
            guide_invoker = candidate
            return guide_invoker

        def reader(ctx: ToolContext, query: str, days: int = 1) -> ToolResult:
            if not 1 <= days <= 7:
                return ToolResult(False, '查询窗口只支持 1–7 天。', code='invalid_window')
            today = ctx.now.date()
            window = read_window(ctx.text)
            if window in {'最近7天', '最近七天'}:
                days = 7
            end_day = today if window == '昨天' else today + timedelta(days=1)
            start = datetime.combine(end_day - timedelta(days=days), time.min, SHANGHAI)
            end = datetime.combine(end_day, time.min, SHANGHAI)
            stats = read.summarize_records(ctx.baby_id, {'kind': 'feeding', 'start_inclusive': start, 'end_exclusive': end})
            total = stats['totals_by_unit'].get('mL', 0)
            text = f"共 {stats['count']} 次喂养，合计 {total:g} mL（窗口 {days} 天）。"
            if stats['count'] == 0:
                text += ' 没有记录不代表没有喂养。'
            return ToolResult(True, text, {'count': stats['count'], 'total_ml': total})

        def weekly_report(ctx: ToolContext) -> ToolResult:
            # 不把进行中的今天与整天比较；两个受限 7 日窗口通过 MCP tools/list + call。
            end = datetime.combine(ctx.now.date(), time.min, SHANGHAI)
            report = generate_weekly_report(read, ctx.baby_id, {
                'kind': 'feeding', 'start_inclusive': end - timedelta(days=7), 'end_exclusive': end,
            }, compare_previous=True)
            return ToolResult(True, report['text'])

        def propose(ctx: ToolContext, **fields) -> ToolResult:
            # 先核对原话，防模型用范围内的另一个值绕过异常或缺单位输入。
            original = explicit_proposal(ctx.text, ctx.now)
            draft = {**fields, 'occurred_at': ctx.now.replace(second=0, microsecond=0)}
            review = validate_draft(draft)
            if review['status'] != 'pass':
                return ToolResult(False, ' '.join(review['reasons']), code='draft_rejected')
            if original is None or fields != original:
                return ToolResult(False, '无法按原话核对记录。请明确类别、数量和单位，或使用日记/自定义前缀。未写入。',
                                  code='draft_mismatch')
            return ToolResult(True, '草稿通过校验，尚未写入。', {'draft': draft})

        def commit(ctx: ToolContext, draft_version: str) -> ToolResult:
            if ctx.approved_draft is None:
                return ToolResult(False, '没有已批准的草稿。', code='not_approved')
            try:
                record_id = audit.commit(session_id=session_id, baby_id=ctx.baby_id, turn_id=ctx.turn_id,
                                         version=draft_version, draft=ctx.approved_draft, now=ctx.now,
                                         checkpoint=checkpoint, profile_version=ctx.profile_version)
            except CheckpointConflict:
                return ToolResult(False, '会话草稿已变更，请重新打开会话核对。未写入。', code='checkpoint_conflict')
            except ProfileConflict:
                return ToolResult(False, '默认奶量已变更，请更正草稿后重新确认。未写入。', code='profile_conflict')
            return ToolResult(True, '已记录，并留下写入审计。可输入「撤销」。', {'record_id': record_id})

        def undo(ctx: ToolContext) -> ToolResult:
            result = audit.undo(session_id=session_id, baby_id=ctx.baby_id, now=ctx.now)
            return ToolResult(result.ok, result.message, code='ok' if result.ok else 'no_undo')

        registry = build_default_registry(reader=reader, weekly_report=weekly_report,
                                          advisor=advisor, propose_fn=propose, commit_fn=commit, undo_fn=undo,
                                          get_invoker=get_guide_invoker)
        yield AutonomousAgent(llm=llm, registry=registry, clock=clock, checkpoint=checkpoint, profiles=profiles,
                              guide_router=guide_router, context_budget=context_budget,
                              context_store=context_store, session_id=session_id, turns=turns,
                              can_undo=lambda baby: audit.can_undo(session_id=session_id, baby_id=baby)), audit
