"""模型选择查询或提案；独立的宿主状态机处理用户批准、取消与撤销。"""

import hmac
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from threading import RLock
from time import monotonic
from typing import Any, Callable, Mapping, Protocol, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

from openai import OpenAI
from rag.wiki import NO_EVIDENCE_TEXT, query_overlap

from context import (KEEP_OBSERVATIONS, Budget, BudgetExceeded, CompressionStore, TurnLog, assemble,
                     clip_payload, mask_observations)

from src.graph.state import BabyProfile, RecordDraft
from src.guardrails.policy import (
    OLD_DEFAULT, WEEKLY, draft_label, draft_version, explicit_amount, explicit_other_draft, normalize, read_window,
    validate_draft,
)
from src.memory.profile import ProfileStore
from src.observability.ledger import HARNESS_TOOLS, Span, decision_round, span, status_from_result

from .fast_route import MIN_CONFIDENCE, MIN_PROBABILITY, GuideRouter, approved_question
from .memory import CheckpointConflict, DraftCheckpoint, PendingDraft
from .tool_scope import scope_for
from .tools import MODEL_KINDS, ToolContext, ToolKind, ToolRegistry, ToolResult

LOGGER = logging.getLogger(__name__)
SHANGHAI = ZoneInfo('Asia/Shanghai')
# 不在这里列举工具名：模型本轮看到的工具是路由给的子集（harness/tool_scope.py），
# system 里写死工具名会和窄视图自相矛盾——模型会去调它看不见的工具。
SYSTEM_PROMPT = ('你是本地育儿记录助手。查询记录、生成周报、提出草稿、检索育儿知识各有对应工具；'
                 '育儿知识必须先读本地指南目录，再读取相关页面或章节；目录无相关页，或页面内容不能直接回答问题时，明确说没有依据，不得外推。'
                 '只引用已读取指南原文中的出处，不要猜记录数值或单位。'
                 '不能批准、写入或撤销，也不能替工具宣称成功。')

# 反馈闭环：仅「模型参数可修正」的失败回灌给模型一次机会。
# 基础设施故障（tool_failed / guides_unavailable）、权限、确认、无证据等终态不重试。
# 回灌只带固定错误码与固定文案，绝不回灌业务值、原话、异常正文或身份。
MAX_RETRIES = 1
MAX_TOOL_CALLS = 12
RUN_DEADLINE_SECONDS = 60
RETRYABLE_CODES = frozenset({'invalid_arguments', 'draft_mismatch', 'invalid_page'})
_RETRY_HINT = {
    'invalid_arguments': '工具参数未通过校验，请检查必填项、类型和枚举后重试。',
    'draft_mismatch': '草稿与原话核对不一致，请仅使用原话中的数量和单位重试。',
    'invalid_page': '请先查看本地指南目录，再使用其中的 page_id 和章节标题读取。',
}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str


@dataclass(frozen=True)
class Decision:
    text: str = ''
    calls: tuple[ToolCall, ...] = ()


class LLMClient(Protocol):
    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Decision: ...


def _unique_object(items: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate tool argument')
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError('non-JSON numeric constant')


class OpenAIClient:
    """OpenAI 兼容适配器；协议异常不降级成空参数，供应商专属选项不默认发送。"""

    retry_on_tool_error = True

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client, self.model = client, model

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Decision:
        options = {'tools': tools, 'tool_choice': 'auto'} if tools else {}
        # Only an SDK request counts toward model usage; protocol validation stays in the enclosing decision span.
        with span('harness_completion', 'model') as request:
            response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                           max_tokens=512, **options)
            request.usage(response.usage)
        if len(response.choices) != 1:
            raise ValueError('expected one model choice')
        choice = response.choices[0]
        if choice.finish_reason not in {'stop', 'tool_calls'}:
            raise ValueError('unexpected completion status')
        msg = choice.message
        calls = []
        seen = set()
        for call in msg.tool_calls or []:
            if call.type != 'function' or not call.id or call.id in seen or not call.function.name:
                raise ValueError('invalid function call')
            args = json.loads(call.function.arguments, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(args, dict):
                raise ValueError('tool arguments must be a JSON object')
            seen.add(call.id)
            calls.append(ToolCall(call.function.name, args, call.id))
        if bool(calls) != (choice.finish_reason == 'tool_calls'):
            raise ValueError('inconsistent tool call status')
        return Decision(msg.content or '', tuple(calls))


# 控制命令由宿主入口发起，不携带事实；`更正：120ml` 不在集合里，它带新事实。
CONTROL_COMMANDS = frozenset({'确认', '/确认', '取消', '/取消', '更正', '/更正', '撤销', '/撤销', '/草稿'})


def is_control(text: str) -> bool:
    """这句话是否只是控制命令。入口据此决定要不要记进会话历史。"""
    return unicodedata.normalize('NFKC', text).strip().rstrip('。!').strip() in CONTROL_COMMANDS


def explicit_proposal(text: str, now: datetime) -> dict | None:
    """围绕明确的整句话术核对提案，不把未知句子一律写成自定义。"""
    # 单独接受这一种整句语序，不让去前缀后的「喝奶 + 数字」泛化为提案。
    if hit := re.fullmatch(r'记录一下喝奶(?P<amount>-?[0-9]{1,6})(?:毫升|ml)', normalize(text)):
        return {'kind': 'feeding', 'value': int(hit['amount']), 'unit': 'mL'}
    clean = re.sub(r'^\s*(?:帮我\s*)?(?:记一下|记录一下)\s*[:：]?\s*', '', text, count=1)
    if (amount := explicit_amount(clean)) is not None:
        return {'kind': 'feeding', 'value': amount, 'unit': 'mL'}
    other = explicit_other_draft({'text': clean, 'received_at': now, 'baby_id': '', 'turn_id': '', 'source': 'text'})
    return {key: val for key, val in other.items() if key != 'occurred_at'} if other else None


class RuleClient:
    """确定性离线替身：演示工具循环，不是 LLM，也不持有草稿或审批权。"""

    # 规则替身不会产生参数类失败；保留直接失败语义，不参与「模型看报错自我修正」。
    retry_on_tool_error = False

    @staticmethod
    def _last_tool_name(messages: list[dict[str, Any]]) -> str | None:
        if not messages or messages[-1].get('role') != 'tool':
            return None
        tool_id = messages[-1].get('tool_call_id')
        for message in reversed(messages[:-1]):
            for call in message.get('tool_calls', ()):
                if call.get('id') == tool_id:
                    return call.get('function', {}).get('name')
        return None

    @staticmethod
    def _guide_read(question: str, listing: str) -> Decision:
        candidates = []
        for line in listing.splitlines():
            match = re.search(r'\[(?P<title>[^]]+)\]\((?P<path>[^)]+)\).*`(?P<page_id>[^`]+)`：(?P<summary>.+)', line)
            if not match:
                continue
            description = f"{match['title']} {match['summary']}"
            score = query_overlap(question, description)
            candidates.append((score, match['page_id']))
        if not candidates:
            return Decision(NO_EVIDENCE_TEXT)
        score, page_id = max(candidates, key=lambda candidate: candidate[0])
        if score == 0:
            return Decision(NO_EVIDENCE_TEXT)
        section = None
        if page_id == 'nhs-first-foods':
            if any(word in question for word in ('准备', '坐稳', '吞咽', '信号')):
                section = 'Signs your baby is ready for solid foods'
            else:
                section = 'When to start introducing solid foods'
        elif page_id == 'nhs-bottle':
            section = ('How to bottle feed your baby' if any(word in question for word in ('姿势', '喂养'))
                       else 'Throw away unused milk')
        arguments = {'page_id': page_id}
        if section is not None:
            arguments['section'] = section
        return Decision(calls=(ToolCall('read_guide_page', arguments, 'rule-guide-read'),))

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Decision:
        if messages[-1]['role'] == 'tool':
            result = json.loads(messages[-1]['content'])
            name = self._last_tool_name(messages)
            if name == 'list_guide_pages':
                question = next((message['content'] for message in reversed(messages) if message.get('role') == 'user'), '')
                return self._guide_read(question, result.get('content', ''))
            return Decision(result.get('content', ''))
        text = messages[-1]['content']
        if proposal := explicit_proposal(text, datetime.now(SHANGHAI)):
            name, args = 'propose_record', proposal
        elif normalize(text, query=True) in WEEKLY:
            name, args = 'weekly_report', {}
        elif read_window(text):
            name, args = 'query_records', {'query': text}
        elif any(word in text for word in ('辅食', '奶瓶', '指南', '怎么', '能不能', '吗', '天气', '疫苗',
                                          '发烧', '发热', '吃什么药', '要不要', '?', '？')):
            name, args = 'list_guide_pages', {}
        else:
            return Decision('请明确记录类型、数量和单位，或提出一个清楚的问题。未写入。')
        if name not in {tool['function']['name'] for tool in tools}:
            return Decision('当前没有可用工具处理这个请求。')
        return Decision(calls=(ToolCall(name, args, 'rule-1'),))


@dataclass(frozen=True)
class AgentStep:
    turn: int
    tool_calls: tuple[str, ...]
    tool_results: tuple[str, ...]  # 固定状态码，不保留模型正文、工具参数和业务值。


@dataclass
class AgentResult:
    text: str
    steps: list[AgentStep] = field(default_factory=list)
    error: str | None = None
    status: str = 'done'
    draft_version: str | None = None
    evidence: list[dict] = field(default_factory=list)


class AutonomousAgent:
    MAX_TURNS = 6
    DRAFT_TTL = timedelta(minutes=15)

    def __init__(self, *, llm: LLMClient, registry: ToolRegistry, clock: Callable[[], datetime],
                 can_undo: Callable[[str], bool], checkpoint: DraftCheckpoint | None = None,
                 profiles: ProfileStore | None = None, guide_router: GuideRouter | None = None,
                 context_budget: Budget | None = None,
                 context_store: CompressionStore | None = None,
                 session_id: str = '', turns: TurnLog | None = None) -> None:
        self.llm, self.registry, self._clock, self._can_undo = llm, registry, clock, can_undo
        self._checkpoint, self._profiles = checkpoint, profiles
        self._guide_router = guide_router
        self._context_budget = context_budget or Budget()
        # 只有「有名字的会话」才落盘摘要：临时会话不该把用户原话写进磁盘。
        self._context_store, self._session_id = context_store, session_id
        # 对话轮的库句柄交回宿主（页面刷新后靠它接续）。agent 自己不读也不写：历史仍由
        # 调用方通过 run(history=...) 传进来，agent 里再存一份就是第二份真相。
        self.turns = turns
        self._draft = checkpoint.load() if checkpoint is not None else None
        self._repreview_required = self._draft is not None
        self._lock = RLock()

    def _refresh_checkpoint(self) -> None:
        if self._checkpoint is None:
            return
        try:
            latest = self._checkpoint.load()
        except Exception:
            LOGGER.warning('harness.checkpoint_reload_failed')
            self._draft = None
            self._repreview_required = True
            return
        current_version = self._draft.draft_version if self._draft and self._draft.state == 'pending' else None
        latest_version = latest.draft_version if latest else None
        if current_version != latest_version:
            self._draft = latest
            self._repreview_required = latest is not None

    def _reload_after_conflict(self) -> None:
        self._draft = None
        self._repreview_required = True
        self._refresh_checkpoint()

    @property
    def pending_draft(self) -> PendingDraft | None:
        with self._lock:
            self._refresh_checkpoint()
            if self._draft and self._draft.state == 'pending' and self._active(self._now()):
                item = self._draft
                return replace(item, draft=dict(item.draft))
            return None

    def preview_pending(self, *, baby_id: str) -> tuple[str, str] | None:
        """给可信交互层：返回 (回显文本, 草稿版本)，没有有效草稿时返回 None。

        与 `confirm()` 成对使用——页面拿到的版本必须来自它展示的那份回显，
        所以不给「只看版本不问文案」的入口。文案复用 `_preview`，避免入口各写一份。
        """
        with self._lock:
            item = self.pending_draft
            if item is None or item.baby_id != baby_id:
                return None
            return self._preview(item, []).text, item.draft_version

    def _now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise ValueError('harness clock must be timezone aware')
        return now.astimezone(SHANGHAI)

    def _active(self, now: datetime) -> bool:
        if not self._draft or self._draft.state not in {'pending', 'approved'}:
            return False
        age = now.astimezone(UTC) - self._draft.created_at.astimezone(UTC)
        if not timedelta(0) <= age < self.DRAFT_TTL:
            item = self._draft
            self._draft = replace(item, state='expired')
            if self._checkpoint is not None:
                try:
                    self._checkpoint.discard(item)
                except CheckpointConflict:
                    self._reload_after_conflict()
                except Exception:
                    LOGGER.warning('harness.checkpoint_expiry_cleanup_failed')
            return False
        return True

    def load_profile(self, *, baby_id: str) -> BabyProfile | None:
        """可信交互层专用；不向模型暴露画像或保存工具。"""
        return self._profiles.load(baby_id) if self._profiles is not None else None

    def save_confirmed_profile(self, *, baby_id: str, amount_ml: int, expected_version: str | None) -> BabyProfile:
        """可信入口已单独回显并确认默认量；和喂养记录提交不是同一操作。"""
        if self._profiles is None:
            raise ValueError('profile store not configured')
        return self._profiles.save_confirmed({'baby_id': baby_id, 'version': '',
                                              'confirmed_defaults': {'amount_ml': amount_ml}},
                                             expected_version=expected_version)

    @staticmethod
    def _preview(item: PendingDraft, steps: list[AgentStep]) -> AgentResult:
        source = '（来自已确认的默认奶量）' if item.profile_version is not None else ''
        when = item.draft['occurred_at'].astimezone(SHANGHAI)
        text = f'草稿：{draft_label(item.draft)}{source}｜北京时间 {when:%Y-%m-%d %H:%M}。尚未写入，请输入「确认」。'
        return AgentResult(text, steps, status='needs_confirmation', draft_version=item.draft_version)

    def _stage(self, baby_id: str, turn_id: str, draft: RecordDraft, steps: list[AgentStep], *,
               profile_version: str | None = None) -> AgentResult:
        item = PendingDraft(baby_id, draft_version(baby_id, turn_id, draft), self._now(), 'pending', turn_id,
                            draft, profile_version)
        try:
            if self._checkpoint is not None:
                self._checkpoint.save_new(item)
        except CheckpointConflict:
            self._reload_after_conflict()
            return AgentResult('会话草稿已变更，已刷新本地状态。未写入。', steps, 'checkpoint_conflict', 'rejected')
        except Exception:
            LOGGER.warning('harness.checkpoint_save_failed')
            return AgentResult('无法保存待确认草稿；请重新打开会话。未写入记录。', steps, 'checkpoint_failed', 'rejected')
        self._draft = item
        self._repreview_required = False
        return self._preview(item, steps)

    def _propose_default(self, baby_id: str, now: datetime) -> AgentResult:
        if self._active(now):
            return AgentResult('已有待确认草稿，请先确认、取消或更正。', error='draft_pending', status='rejected')
        try:
            profile = self.load_profile(baby_id=baby_id)
        except Exception:
            LOGGER.warning('harness.profile_load_failed')
            return AgentResult('默认奶量暂不可用，请明确提供数量和单位。未写入。', error='profile_unavailable', status='rejected')
        if profile is None:
            return AgentResult('当前宝宝还未设置默认奶量，请明确提供数量和单位。未写入。',
                               error='no_profile_default', status='needs_clarification')
        draft: RecordDraft = {'kind': 'feeding', 'unit': 'mL', 'value': profile['confirmed_defaults']['amount_ml'],
                              'occurred_at': now.replace(second=0, microsecond=0)}
        if validate_draft(draft)['status'] != 'pass':
            return AgentResult('默认奶量无效，请明确提供数量和单位。未写入。', error='invalid_profile', status='rejected')
        return self._stage(baby_id, uuid4().hex, draft, [], profile_version=profile['version'])

    def _host_kinds(self, baby_id: str, now: datetime) -> frozenset[ToolKind]:
        kinds = set(MODEL_KINDS)
        if self._active(now) and self._draft and self._draft.baby_id == baby_id and self._draft.state == 'approved':
            kinds.add('commit')
        try:
            if self._can_undo(baby_id):
                kinds.add('undo')
        except Exception:
            LOGGER.warning('harness.undo_lookup_failed')
        return frozenset(kinds)

    def action_schemas(self, *, baby_id: str) -> list[dict]:
        """给可信交互层的能力视图；绝不作为模型工具列表。"""
        with self._lock:
            return self.registry.schemas(allowed=self._host_kinds(baby_id, self._now()))

    def confirm(self, *, baby_id: str, draft_version: str) -> AgentResult:
        """只给可信入口：调用此 API 即显式审批，版本必须是入口看到的当前回显。"""
        with span('harness_confirm', 'harness') as event:
            result = self._confirm(baby_id=baby_id, draft_version=draft_version)
            self._trace_result(event, result)
            return result

    def _confirm(self, *, baby_id: str, draft_version: str) -> AgentResult:
        with self._lock:
            self._refresh_checkpoint()
            now = self._now()
            item = self._draft
            if (not self._active(now) or item is None or item.state != 'pending' or item.baby_id != baby_id
                    or not isinstance(draft_version, str) or not draft_version.isascii()
                    or not hmac.compare_digest(item.draft_version, draft_version)):
                return AgentResult('没有匹配且有效的待确认草稿，未写入。', error='invalid_confirmation', status='rejected')
            if self._repreview_required:
                return AgentResult('请先输入 /草稿 重新查看回显，再明确确认。未写入。',
                                   error='repreview_required', status='rejected')
            self._draft = replace(item, state='approved')
            try:
                allowed = self._host_kinds(baby_id, now) & {'commit'}
                result = self.registry.call('commit_record', {'draft_version': draft_version}, allowed=allowed,
                                            context=ToolContext(baby_id, now, turn_id=item.turn_id, approved_draft=item.draft,
                                                                profile_version=item.profile_version))
                if result.ok:
                    self._draft = replace(item, state='committed')
                elif result.code == 'checkpoint_conflict':
                    self._reload_after_conflict()
                return self._action_result('commit_record', result)
            finally:
                # 失败后可重新显式审批，但本次授权无论如何不跨轮。
                if self._draft and self._draft.state == 'approved':
                    self._draft = item

    @staticmethod
    def _action_result(name: str, result: ToolResult) -> AgentResult:
        return AgentResult(result.content, [AgentStep(1, (name,), (result.code,))],
                           error=None if result.ok else result.code, status='done' if result.ok else 'rejected')

    @staticmethod
    def _trace_result(event: Span, result: AgentResult) -> None:
        event.status(status_from_result({'status': result.status}))
        event.code(result.error or result.status)

    def run(self, user_text: str, *, baby_id: str = 'default', max_turns: int | None = None,
            history: Sequence[Mapping[str, Any]] | None = None) -> AgentResult:
        """跑一轮。`history` 是此前的对话消息（不含 system 与当前输入）。

        传递原始历史而不是传压缩结果：压缩发生在拼装时，调用方不承担预算知识。
        """
        with span('harness_turn', 'entry') as event:
            result = self._run(user_text, baby_id=baby_id, max_turns=max_turns, history=history)
            self._trace_result(event, result)
            return result

    def _run(self, user_text: str, *, baby_id: str, max_turns: int | None,
             history: Sequence[Mapping[str, Any]] | None = None) -> AgentResult:
        with self._lock:
            self._refresh_checkpoint()
            now = self._now()
            clean = unicodedata.normalize('NFKC', user_text).strip()
            command = clean.rstrip('。!').strip()
            item = self._draft
            was_pending = item is not None and item.state == 'pending'
            active = self._active(now)
            if command == '/草稿':
                if not active or item is None or item.baby_id != baby_id:
                    return AgentResult('没有属于当前宝宝的有效待确认草稿。', error='no_pending', status='rejected')
                self._repreview_required = False
                return self._preview(item, [])
            if command in {'确认', '/确认'}:
                return self.confirm(baby_id=baby_id, draft_version=item.draft_version if item and active else '')
            correction = re.fullmatch(r'\s*/?更正\s*[:：]\s*(.+?)\s*', user_text)
            if command in {'取消', '/取消', '更正', '/更正'} or correction or (command in {'撤销', '/撤销'} and was_pending):
                if not active or item is None or item.baby_id != baby_id:
                    return AgentResult('没有属于当前宝宝的有效待确认草稿。', error='no_pending', status='rejected')
                try:
                    if self._checkpoint is not None:
                        self._checkpoint.discard(item)
                except CheckpointConflict:
                    self._reload_after_conflict()
                    return AgentResult('会话草稿已变更，已刷新本地状态。未写入。', error='checkpoint_conflict', status='rejected')
                except Exception:
                    LOGGER.warning('harness.checkpoint_discard_failed')
                    return AgentResult('无法丢弃草稿，请重新打开会话核对。未写入。', error='checkpoint_failed', status='rejected')
                self._draft = replace(item, state='superseded' if correction or '更正' in command else 'cancelled')
                if not correction:
                    return AgentResult('已丢弃待确认草稿，未写入。', status='cancelled')
                user_text = correction[1]
            elif command in {'撤销', '/撤销'}:
                with span('harness_undo', 'harness') as event:
                    allowed = self._host_kinds(baby_id, now) & {'undo'}
                    result = (self._action_result('undo_last', self.registry.call('undo_last', {}, allowed=allowed,
                                                                               context=ToolContext(baby_id, now)))
                              if allowed else AgentResult('本会话没有可撤销的写入。', error='no_undo', status='rejected'))
                    self._trace_result(event, result)
                    return result
            if normalize(user_text) in OLD_DEFAULT:
                with span('harness_default', 'harness') as event:
                    result = self._propose_default(baby_id, now)
                    self._trace_result(event, result)
                    return result
            deadline = monotonic() + RUN_DEADLINE_SECONDS
            first = None if active else self._guide_fast_decision(user_text)
            return self._run_model(user_text, baby_id, now, max_turns, deadline=deadline, first=first, history=history)

    def _guide_fast_decision(self, text: str) -> Decision | None:
        # 不是形状过滤：只有与预置字面量完全匹配的输入才能外发。
        if self._guide_router is None or (question := approved_question(text)) is None:
            return None
        with span('harness_guide_fast_route', 'harness') as event:
            try:
                hint = self._guide_router.classify(question)
            except Exception:
                # 禁止输出供应商异常正文、请求原文和密钥。
                event.status('error')
                event.code('route_unavailable')
                LOGGER.warning('harness.guide_fast_route_unavailable')
                return None
            if hint.label != 'guide' or not (MIN_CONFIDENCE <= hint.confidence <= 1
                                            and MIN_PROBABILITY <= hint.probability <= 1):
                event.code('route_abstain')
                return None
            event.code('route_selected')
            # 首轮只浏览目录；后续仍由工具循环选择页面，证据必须来自读取的原文。
            return Decision(calls=(ToolCall('list_guide_pages', {}, 'guide-fast-route'),))

    def _mask_stale_observations(self, messages: list[dict[str, Any]], *,
                                 tools: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """预算已经超了：把旧观测换成占位符，救回来就返回新列表，救不回返回 None。

        只试一次、不复位：被遮蔽的观测在这次 run 里不会再回来。回到「省不下 token 又留着
        原文」等于什么都没做，而反复遮蔽会让后面的轮次越削越空。
        """
        masked = mask_observations(messages, keep=KEEP_OBSERVATIONS)
        if masked.masked == 0 or masked.saved <= 0:
            return None
        try:
            self._context_budget.enforce(masked.messages, tools=tools)
        except BudgetExceeded:
            return None
        # 只有真的救回了这一轮才记一笔：遮蔽失败时消息列表会被丢弃，记成「省了 token」是假的。
        with span('harness_observation', 'harness') as event:
            event.code('obs_masked')
        return masked.messages

    def _run_model(self, user_text: str, baby_id: str, now: datetime, max_turns: int | None,
                   *, deadline: float, first: Decision | None = None,
                   history: Sequence[Mapping[str, Any]] | None = None) -> AgentResult:
        with span('harness_tool_scope', 'harness') as scope_event:
            scope = scope_for(user_text)
            scope_event.code(scope.code)
        # 首轮只给路由选中的工具（省 schema 的 token），后续轮扩到全量——后续轮的意图
        # 常被第一轮结果改写（查完才决定要不要记）。
        tools = self.registry.schemas(only=scope.names)
        try:
            assembly = assemble(system=SYSTEM_PROMPT, tools=tools, history=history or (),
                                user_text=user_text, budget=self._context_budget,
                                store=self._context_store, session_id=self._session_id)
        except BudgetExceeded:
            # 硬约束（system / 工具契约 / 当前输入）本身就装不下：缩减规则或工具是产品决策，
            # 不能由压缩层偷偷决定，所以这里如实报错。
            return AgentResult('本轮上下文超出预算，未执行。请缩短提问或新开会话。',
                               error='context_over_budget', status='rejected')
        with span('harness_context', 'harness') as context_event:
            source = assembly.compression.summary_source
            context_event.code(f'{assembly.level}_{source}' if source != 'none' else assembly.level)
        messages = assembly.messages
        steps: list[AgentStep] = []
        context = ToolContext(baby_id, now, user_text, uuid4().hex)
        verified_read: str | None = None
        guide_listed = False
        tool_calls = 0
        tool_budget = AgentResult('本轮工具调用次数已达上限，请缩小问题范围后重试。',
                                  steps, error='tool_budget', status='rejected')
        timeout = AgentResult('本轮处理已超时，请缩小问题范围后重试。',
                              steps, error='run_timeout', status='rejected')
        # 只在派发边界止损，不强制中断已进入的同步模型或工具调用。
        retries = 0  # 本次 run 已回灌的错误次数；每个失败最多给模型一次修正机会。
        limit = min(self.MAX_TURNS, max(1, max_turns)) if max_turns is not None else self.MAX_TURNS
        for turn in range(1, limit + 1):
            with decision_round(turn):
                if monotonic() >= deadline:
                    return timeout
                if turn > 1:
                    # 第二轮起工具列表回到全量，schema 变大要挤占额度：每轮实测一次再发请求。
                    tools = self.registry.schemas()
                    try:
                        self._context_budget.enforce(messages, tools=tools)
                    except BudgetExceeded:
                        # 观察遮蔽：只有预算已经不够时才动旧观测——没有失败风险时不损失信息。
                        masked_messages = self._mask_stale_observations(messages, tools=tools)
                        if masked_messages is None:
                            return AgentResult('上下文已超出预算，本轮未继续。请缩短提问或新开会话。',
                                               steps, error='context_over_budget', status='rejected')
                        messages = masked_messages
                    if monotonic() >= deadline:
                        return timeout
                try:
                    if turn == 1 and first is not None:
                        decision = first
                    else:
                        name = 'harness_rule' if isinstance(self.llm, RuleClient) else 'harness_decide'
                        with span(name, 'harness'):
                            decision = self.llm.decide(messages, tools)
                except Exception:
                    LOGGER.warning('harness.model_failed')
                    return AgentResult('模型调用失败，请重试。', steps, error='model_failed', status='rejected')
                if monotonic() >= deadline:
                    return timeout
                if not decision.calls:
                    # 窄视图下模型可能因为看不见要用的工具而说不出话：扩到全量再问一次，
                    # 把「漏召回」从功能失败降级成多一次调用。最后一轮不扩，避免空转到上限。
                    if turn == 1 and scope.narrowed and turn < limit:
                        with span('harness_tool_scope_expand', 'harness') as expand:
                            expand.code('empty_decision')
                        continue
                    if guide_listed:
                        return AgentResult(NO_EVIDENCE_TEXT, steps, status='refused')
                    # 保留工具循环，但不展示无证据的模型话术（包括模型没调用指南工具的情况）。
                    if verified_read is not None:
                        return AgentResult(verified_read, steps)
                    return AgentResult('没有可核验的工具结果，暂无法作答。若要记录，请说明类别、数量和单位；若要查询，请提出具体问题。',
                                       steps, error='ungrounded_response', status='refused')
                if len(decision.calls) > 8:
                    return AgentResult('工具调用数量超出限制。', steps, error='tool_limit', status='rejected')
                # 剩余预算装不下整批就不派发，避免只执行模型请求的一部分。
                if tool_calls + len(decision.calls) > MAX_TOOL_CALLS:
                    return tool_budget
                # 预检整批权限：一个越权调用即拒绝整批，不留下半套提案。
                for call in decision.calls:
                    spec = self.registry.get(call.name)
                    if spec is None or spec.kind not in MODEL_KINDS:
                        safe_name = spec.name if spec and spec.name in HARNESS_TOOLS else 'unknown'
                        with span('harness_tool_gate', 'harness') as gate:
                            gate.status('error')
                            gate.code('not_allowed')
                        steps.append(AgentStep(turn, (safe_name,), ('not_allowed',)))
                        return AgentResult('模型请求了未授权工具，未执行。', steps, 'not_allowed', 'rejected')
                assistant_calls = [{'id': c.id, 'type': 'function', 'function': {
                    'name': c.name, 'arguments': json.dumps(c.arguments, ensure_ascii=False)}} for c in decision.calls]
                messages.append({'role': 'assistant', 'content': decision.text or None, 'tool_calls': assistant_calls})
                for call in decision.calls:
                    if monotonic() >= deadline:
                        return timeout
                    if call.name == 'propose_record' and self._active(now):
                        return AgentResult('已有待确认草稿，请先确认、取消或更正。', steps, 'draft_pending', 'rejected')
                    tool_calls += 1  # 校验失败和回灌后重新执行也消耗预算。
                    result = self.registry.call(call.name, call.arguments, context=context)
                    steps.append(AgentStep(turn, (call.name,), (result.code,)))
                    if monotonic() >= deadline:
                        return timeout
                    if not result.ok:
                        # 反馈闭环：可修正的工具失败把脱敏错误码回灌给模型一次，让其有界重试。
                        # 只回灌固定 code 与固定提示，绝不回灌原话、业务值、异常正文或身份。
                        if (getattr(self.llm, 'retry_on_tool_error', False) is True and result.code in RETRYABLE_CODES
                                and retries < MAX_RETRIES and turn < limit):
                            retries += 1
                            observation = json.dumps({'ok': False, 'code': result.code,
                                                      'hint': _RETRY_HINT[result.code]}, ensure_ascii=False)
                            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': observation})
                            with span('harness_tool_feedback', 'harness') as feedback:
                                feedback.code(result.code)
                            continue
                        return AgentResult(result.content, steps, result.code, 'rejected')
                    if call.name == 'propose_record':
                        draft = result.data['draft']
                        return self._stage(baby_id, context.turn_id, draft, steps)
                    if call.name == 'weekly_report':
                        return AgentResult(result.content, steps)  # 展示 Skill 的确定性统计，不让模型重算。
                    if call.name == 'list_guide_pages':
                        if result.code == 'no_evidence':
                            return AgentResult(NO_EVIDENCE_TEXT, steps, status='refused')
                        guide_listed = True
                    if call.name == 'read_guide_page':
                        # 不把空证据返给生成模型「自行补答」，也不让它改写引用。
                        return AgentResult(result.content, steps, status='refused' if result.code == 'no_evidence' else 'done',
                                           evidence=result.data.get('evidence', []))
                    if call.name != 'list_guide_pages':
                        verified_read = result.content
                    # 观测先进模型之前就封顶：工具能返回任意长度，不能让一次调用把窗口吃掉。
                    observation = clip_payload({'ok': result.ok, 'content': result.content, **result.data})
                    if observation.clipped:
                        with span('harness_observation', 'harness') as clip_event:
                            clip_event.code('obs_clipped')
                    messages.append({'role': 'tool', 'tool_call_id': call.id,
                                     'content': json.dumps(observation.payload, ensure_ascii=False)})
                if tool_calls >= MAX_TOOL_CALLS:
                    return tool_budget
        return AgentResult('已达到最大工具轮次，请缩小问题范围后重试。', steps, 'max_turns', 'rejected')
