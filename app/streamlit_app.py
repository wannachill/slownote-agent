"""Streamlit 本地工作台：走 harness 主循环，多轮上下文与草稿确认都在同一条链路上。

刷新后能接着聊，靠的是两个库：草稿在 checkpoint，对话轮次在 dialog 库。`session_state`
只是本次请求的副本——浏览器会话一断，它什么都不剩。
"""

import atexit
import hashlib
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import harness
from app.asr import TranscriptionError, load_model, transcribe_wav
from harness import is_control
from src.memory.profile import ProfileConflict
from src.paths import validate_runtime_path
from src.tools.mcp_client import PersistentStdioSession

st.set_page_config(page_title="SlowNote · 育儿手记", layout="wide")

st.markdown('''
<style>
.stApp { font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif; }
[data-testid="stMainBlockContainer"] { max-width: 1130px; padding-top: 4.3rem; }
[data-testid="stHeadingWithActionElements"] h1 {font-size:1.72rem; letter-spacing:-0.035em;}
[data-testid="stHeadingWithActionElements"] h2 {font-size:1.27rem;}
[data-testid="stVerticalBlockBorderWrapper"] {background:transparent;}
[data-testid="stMarkdownContainer"] p {overflow-wrap:anywhere;}
[data-testid="stText"] {white-space:pre-wrap; overflow-wrap:anywhere; font-family:inherit;}
[data-testid="stText"] pre {white-space:pre-wrap; overflow-wrap:anywhere; font-family:inherit;}
.sn-mast {display:flex; align-items:center; gap:.55rem; color:#242320; font-weight:650; padding-bottom:.6rem; border-bottom:1px solid #dcdad6;}
.sn-mast svg {width:21px;height:21px;}
[data-testid="stAppDeployButton"] {display:none;}
.sn-steps {color:#55534e; border-top:1px solid #dedcd7; padding-top:.9rem; margin-top:.3rem;font-size:.86rem;}
.sn-steps strong {color:#1d5fbf;}
@media(max-width:640px){[data-testid="stMainBlockContainer"]{padding-top:3.95rem;}}
</style>
<div class="sn-mast"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 3.5h12a2 2 0 0 1 2 2v15H6a2 2 0 0 1-2-2v-13a2 2 0 0 1 1-2zM7 8h8M7 12h5m-8 5h15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>SlowNote</div>
''', unsafe_allow_html=True)
st.title("育儿手记")
st.caption("本地工作台 · 演示宝宝 · 仅使用合成资料")

MODE = st.radio("运行模式", ("本地演示", "DeepSeek"), horizontal=True,
                help="本地演示不联网；DeepSeek 模式将送出你提交的合成文字。语音始终在本地转写。")
offline = MODE == "本地演示"
MODE_KEY = "local" if offline else "remote"
# 仅持有高熵会话句柄，不在 URL 保存育儿文字或数据；不要分享此链接。
raw_id = st.query_params.get("session", "")
if len(raw_id) != 32 or any(c not in "0123456789abcdef" for c in raw_id):
    raw_id = st.session_state.setdefault("local-session-id", uuid4().hex)
    st.query_params["session"] = raw_id
# 会话名进 harness 的 checkpoint、摘要库与对话库：刷新页面后草稿和历史都能恢复。
THREAD = f"{MODE_KEY}-{raw_id}"
BABY = "demo-baby"
RESULT = f"result-{THREAD}"
HISTORY = f"history-{THREAD}"

STATUS_LABELS = {"done": "已完成", "needs_clarification": "需要核对", "cancelled": "已取消",
                 "refused": "缺少依据", "rejected": "未执行"}
GUIDE_UNAVAILABLE = {"guides_unavailable", "guide_advisor_unavailable"}


@st.cache_resource(show_spinner=False)
def voice_model():
    return load_model(validate_runtime_path("data/runtime/vosk-model-small-cn-0.22"))


def close_read_session(session: PersistentStdioSession) -> None:
    atexit.unregister(session.close)
    session.close()


@st.cache_resource(show_spinner=False, on_release=close_read_session)
def read_session(db: Path, root: Path) -> PersistentStdioSession:
    # 缓存键含真实库路径与项目根目录：同库共享只读连接，不共享其他 namespace 的库。
    session = PersistentStdioSession(db, root)
    atexit.register(session.close)
    return session


def web_runtime():
    # 与 CLI 同一套 harness：多轮历史、工具循环、审批写入、上下文预算与摘要落盘都在这条链路上。
    return harness.open_harness(offline=offline, session=THREAD, read_session_factory=read_session)


def label_for(result) -> str:
    """把结果映射成用户看得懂的标签。指南三态与普通状态不能混成一句话。"""
    if result.evidence:
        return "有指南出处"
    if result.error in GUIDE_UNAVAILABLE:
        return "指南暂不可用"
    if result.status == "refused":
        return "缺少指南依据" if result.error is None else "缺少依据"
    if result.error == "context_over_budget":
        return "本轮上下文超出预算"
    return STATUS_LABELS.get(result.status, "结果")


def recall(agent) -> list[dict]:
    """把这段会话的历史读回来：真相在 dialog 库，`session_state` 是本次请求的副本。

    刷新页面后 `session_state` 清空、界面上的草稿却还在（草稿走 checkpoint），这时若
    历史不补回来，用户会以为它记得，其实只记得那条草稿。所以只在键不存在时读库，
    存在就用内存那份——一次操作里读一次库就够，不必每轮往返。
    """
    if HISTORY not in st.session_state:
        st.session_state[HISTORY] = agent.turns.load() if agent.turns is not None else []
    return st.session_state[HISTORY]


def record(agent, history: list[dict], text: str, reply: str) -> None:
    # 先落盘再进内存：落盘失败就别在界面上假装记住了。
    turn = [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
    if agent.turns is not None:
        agent.turns.append(turn)
    history.extend(turn)


def submit(text: str) -> None:
    with st.spinner("正在整理输入…"), web_runtime() as (agent, _):
        history = recall(agent)
        result = agent.run(text, baby_id=BABY, history=history)
        if not is_control(text):
            # 只记「这句话」和「这句回复」；压缩与拼装发生在下一轮进来的时候。
            record(agent, history, text, result.text)
    st.session_state[RESULT] = result
    st.rerun()


def confirm(version: str) -> None:
    # 直接调审批入口，不走模型：点按钮本身就是显式授权，版本来自刚展示的回显。
    # 页面每次操作都是新进程内实例，所以先 /草稿 重看一次当前回显——跨进程恢复的
    # 旧回显不可信，这一步正是 repreview 要求的那一眼；版本对不上就不写。
    with st.spinner("正在写入…"), web_runtime() as (agent, _):
        fresh = agent.run("/草稿", baby_id=BABY)
        result = (fresh if fresh.draft_version != version
                  else agent.confirm(baby_id=BABY, draft_version=version))
    st.session_state[RESULT] = result
    st.rerun()


def discard() -> None:
    with st.spinner("正在丢弃草稿…"), web_runtime() as (agent, _):
        result = agent.run("取消", baby_id=BABY)
    st.session_state[RESULT] = result
    st.rerun()


def view() -> None:
    with web_runtime() as (agent, _):
        pending = agent.preview_pending(baby_id=BABY)
        profile = agent.load_profile(baby_id=BABY)
        resumed = len(recall(agent)) // 2
    entry, journal = st.columns([1.12, 1], gap="large", vertical_alignment="top")
    with entry:
        st.header("写一条手记")
        st.caption("记录喂养、成长或日常，也可以查询记录。")
        if resumed:
            st.caption(f"已接续此前 {resumed} 轮对话。")
        if pending:
            st.caption("一条草稿正在等待核对。确认或放弃后再开始下一条。")
        else:
            text_tab, audio_tab = st.tabs(["文字", "录音"])
            with text_tab:
                with st.form(f"text-{THREAD}", clear_on_submit=True, border=False):
                    text = st.text_area("输入一句话", placeholder="例如：刚喝了 120 毫升", max_chars=300, height=106)
                    if st.form_submit_button("提交", type="primary", width="stretch"):
                        submit(text)
            with audio_tab:
                st.caption("录音不落盘。请先核对识别文字，再提交。")
                recording = st.audio_input("录制最多 30 秒", sample_rate=16000, key=f"audio-{THREAD}")
                if recording is not None:
                    audio = recording.getvalue()
                    fingerprint = hashlib.sha256(audio).hexdigest()
                    transcription = f"transcription-{THREAD}"
                    if st.button("本地转写", key=f"asr-{THREAD}"):
                        try:
                            with st.spinner("正在本地转写…"):
                                st.session_state[transcription] = (fingerprint, transcribe_wav(audio, voice_model()))
                        except TranscriptionError as error:
                            st.warning(str(error))
                    saved = st.session_state.get(transcription)
                    if saved and saved[0] == fingerprint:
                        with st.form(f"voice-form-{THREAD}-{fingerprint}", border=False):
                            reviewed = st.text_area("校对转写文字", value=saved[1][:300], max_chars=300)
                            if st.form_submit_button("提交已校对文字", type="primary"):
                                submit(reviewed)
        st.markdown(f'<div class="sn-steps">1 输入 &nbsp; / &nbsp; {"<strong>2 核对</strong>" if pending else "2 核对"} &nbsp; / &nbsp; 3 确认写入</div>', unsafe_allow_html=True)
    with journal:
        st.header("核对与结果")
        if pending:
            preview, version = pending
            with st.container(border=True):
                st.caption("待确认 · 尚未写入")
                st.text(preview)
                yes, cancel = st.columns(2)
                if yes.button("确认写入", type="primary", width="stretch"):
                    confirm(version)
                if cancel.button("放弃草稿", width="stretch"):
                    discard()
        else:
            result = st.session_state.get(RESULT)
            with st.container(border=True):
                if result and result.status != "needs_confirmation":
                    st.caption(label_for(result))
                    st.text(result.text)
                    for i, item in enumerate(result.evidence, 1):
                        # 检索 locator 已包含标题；本地 Markdown 来源可以没有网页链接。
                        locator = f"[{i}] {item['locator']}"
                        if url := item.get("url"):
                            st.link_button(locator, url)
                        else:
                            st.caption(locator)
                else:
                    st.caption("还没有本轮结果")
                    st.write("提交记录后先在这里核对；查询与指南结果也会显示在这里。")
        with st.expander("宝宝画像 · 默认奶量", expanded=True):
            default = profile["confirmed_defaults"]["amount_ml"] if profile else None
            st.caption(f"当前：{default} mL" if default else "当前：未设置")
            st.caption("只有你明确保存的数值会用于「还是老样子」。")
            with st.form(f"profile-{THREAD}-{profile['version'] if profile else 'new'}", border=False):
                amount = st.number_input("默认奶量（mL）", min_value=1, max_value=500, step=1, value=default)
                if st.form_submit_button("保存默认值"):
                    if amount is None:
                        st.warning("请填写一个整数毫升数。")
                    else:
                        try:
                            with web_runtime() as (agent, _):
                                agent.save_confirmed_profile(baby_id=BABY, amount_ml=amount,
                                                             expected_version=profile["version"] if profile else None)
                        except ProfileConflict as error:
                            st.warning(str(error))
                        else:
                            st.rerun()

    with st.expander("示例与快捷查询", expanded=True):
        st.caption("体重 6.8 kg · 日记：下午散步 · 自定义：会挥手了")
        quick = st.columns([1, 1, 1.45])
        if quick[0].button("查今天奶量", disabled=bool(pending), width="stretch"):
            submit("今天喝了多少奶？")
        if quick[1].button("生成喂养周报", disabled=bool(pending), width="stretch"):
            submit("生成周报")
        if quick[2].button("查指南：什么时候添加辅食？", disabled=bool(pending), width="stretch"):
            submit("什么时候添加辅食？")


try:
    view()
except (ValueError, OSError, sqlite3.Error) as error:
    st.error(str(error))
