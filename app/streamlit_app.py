"""Streamlit 本地工作台：先校对转写，再回显草稿；用户确认才写入。"""

import hashlib
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.asr import TranscriptionError, load_model, transcribe_wav
from src.memory.profile import ProfileConflict
from src.paths import validate_runtime_path
from src.runtime import open_runtime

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
thread_id = f"{MODE_KEY}-{raw_id}"
BABY = "demo-baby"
ZONE = ZoneInfo("Asia/Shanghai")


@st.cache_resource(show_spinner=False)
def voice_model():
    return load_model(validate_runtime_path("data/runtime/vosk-model-small-cn-0.22"))


def submit(text: str, *, source="text") -> None:
    with st.spinner("正在整理输入…"), open_runtime(offline=offline) as (agent, _):
        result = agent.handle_turn(thread_id=thread_id, turn={
            "turn_id": uuid4().hex, "baby_id": BABY, "text": text, "source": source,
            "received_at": datetime.now(ZONE).replace(microsecond=0),
        })
    st.session_state[f"result-{thread_id}"] = result
    st.rerun()


def resolve(action, version) -> None:
    with st.spinner("正在处理确认…"), open_runtime(offline=offline) as (agent, _):
        result = agent.resume_confirmation(thread_id=thread_id, decision={"action": action, "draft_version": version})
    st.session_state[f"result-{thread_id}"] = result
    st.rerun()


def view() -> None:
    with open_runtime(offline=offline) as (agent, profiles):
        pending = agent.pending(thread_id=thread_id)
        profile = profiles.load(BABY)
    entry, journal = st.columns([1.12, 1], gap="large", vertical_alignment="top")
    with entry:
        st.header("写一条手记")
        st.caption("记录喂养、成长或日常，也可以查询记录。")
        if pending:
            st.caption("一条草稿正在等待核对。确认、取消或重填后再开始下一条。")
        else:
            text_tab, audio_tab = st.tabs(["文字", "录音"])
            with text_tab:
                with st.form(f"text-{thread_id}", clear_on_submit=True, border=False):
                    text = st.text_area("输入一句话", placeholder="例如：刚喝了 120 毫升", max_chars=300, height=106)
                    if st.form_submit_button("提交", type="primary", width="stretch"):
                        submit(text)
            with audio_tab:
                st.caption("录音不落盘。请先核对识别文字，再提交。")
                recording = st.audio_input("录制最多 30 秒", sample_rate=16000, key=f"audio-{thread_id}")
                if recording is not None:
                    audio = recording.getvalue()
                    fingerprint = hashlib.sha256(audio).hexdigest()
                    transcription = f"transcription-{thread_id}"
                    if st.button("本地转写", key=f"asr-{thread_id}"):
                        try:
                            with st.spinner("正在本地转写…"):
                                st.session_state[transcription] = (fingerprint, transcribe_wav(audio, voice_model()))
                        except TranscriptionError as error:
                            st.warning(str(error))
                    saved = st.session_state.get(transcription)
                    if saved and saved[0] == fingerprint:
                        with st.form(f"voice-form-{thread_id}-{fingerprint}", border=False):
                            reviewed = st.text_area("校对转写文字", value=saved[1][:300], max_chars=300)
                            if st.form_submit_button("提交已校对文字", type="primary"):
                                submit(reviewed, source="voice")
        st.markdown(f'<div class="sn-steps">1 输入 &nbsp; / &nbsp; {"<strong>2 核对</strong>" if pending else "2 核对"} &nbsp; / &nbsp; 3 确认写入</div>', unsafe_allow_html=True)
    with journal:
        st.header("核对与结果")
        if pending:
            with st.container(border=True):
                st.caption("待确认 · 尚未写入")
                st.text(pending["preview"])
                yes, cancel, revise = st.columns(3)
                if yes.button("确认写入", type="primary", width="stretch"):
                    resolve("approve", pending["draft_version"])
                if cancel.button("取消", width="stretch"):
                    resolve("cancel", pending["draft_version"])
                if revise.button("重新填写", width="stretch"):
                    resolve("revise", pending["draft_version"])
        else:
            result = st.session_state.get(f"result-{thread_id}")
            with st.container(border=True):
                if result and result["status"] != "needs_confirmation":
                    labels = {"done": "已完成", "error": "处理失败", "needs_clarification": "需要核对", "cancelled": "已取消", "refused": "缺少依据"}
                    st.caption(labels.get(result["status"], "结果"))
                    st.text(result["text"])
                    for i, item in enumerate(result.get("evidence", []), 1):
                        st.link_button(f"[{i}] {item['title']} · {item['locator']}", item["url"])
                else:
                    st.caption("还没有本轮结果")
                    st.write("提交记录后先在这里核对；查询与指南结果也会显示在这里。")
        with st.expander("宝宝画像 · 默认奶量", expanded=True):
            default = profile["confirmed_defaults"]["amount_ml"] if profile else None
            st.caption(f"当前：{default} mL" if default else "当前：未设置")
            st.caption("只有你明确保存的数值会用于「还是老样子」。")
            with st.form(f"profile-{thread_id}-{profile['version'] if profile else 'new'}", border=False):
                amount = st.number_input("默认奶量（mL）", min_value=1, max_value=500, step=1, value=default)
                if st.form_submit_button("保存默认值"):
                    if amount is None:
                        st.warning("请填写一个整数毫升数。")
                    else:
                        try:
                            profiles.save_confirmed({"baby_id": BABY, "version": "", "confirmed_defaults": {"amount_ml": amount}},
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
