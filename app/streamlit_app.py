"""演示 UI 占位。语音录制与 ASR 分离，避免文字也依赖语音服务。"""

import streamlit as st

st.set_page_config(page_title="SlowNote Agent")
st.title("SlowNote Agent")
st.info("当前为阶段 1：本地架构骨架。文字闭环将在阶段 2 实现，浏览器录音入口在阶段 3 实现。")
