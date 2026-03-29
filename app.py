import streamlit as st
import pandas as pd
import torch
import torch.nn as nn

# --- 1. 模拟一个简单的 AI 风险评估模型 ---
class RiskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

# --- 2. 页面配置 ---
st.set_page_config(page_title="骑手安全智能干预系统", layout="wide")

# 加载模型并检测 Mac 芯片加速 (MPS)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = RiskModel().to(device)

# --- 3. 侧边栏：输入模块 ---
st.sidebar.header("📋 骑手实时状态采集")
with st.sidebar:
    hr = st.slider("当前心率 (BPM)", 60, 150, 80)
    work_h = st.slider("工作时长 (小时)", 0.0, 12.0, 2.0)
    emotion = st.selectbox("心理情绪识别", ["平静", "焦虑", "烦躁"])
    traffic = st.selectbox("交通状况", ["畅通", "缓行", "拥堵"])
    st.markdown("---")
    st.write(f"运行设备: **{device.type.upper()} 加速中**")

# --- 4. 核心逻辑判定 ---
# 业务规则逻辑
is_risk = hr > 100 or work_h >= 4 or emotion in ["焦虑", "烦躁"]

# AI 模型计算逻辑 (模拟推理)
input_tensor = torch.randn(1, 4).to(device) 
risk_prob = model(input_tensor).item()

# --- 5. 主界面布局 ---
st.title("🛡️ 骑手安全与情绪智能干预系统")
st.markdown("基于 **PyTorch** 深度学习模型与生理指标的实时监控方案")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🤖 智能决策引擎")
    if not is_risk:
        st.success("✅ 状态：安全。骑手目前生理与心理指标平稳，维持正常派单。")
    else:
        st.error("🚨 状态：预警。检测到潜在安全风险，系统已介入。")
        st.markdown("**已执行干预措施：**")
        if hr > 100 or work_h >= 4:
            st.warning("- **疲劳预警**：强制下线休息 15 分钟，已通知所属站点。")
        if emotion in ["焦虑", "烦躁"]:
            st.info("- **压力对冲**：后续订单送达时间自动补偿 +5 分钟，降低骑手焦虑。")

with col2:
    st.subheader("📈 预期运行增益")
    m1, m2, m3 = st.columns(3)
    m1.metric("单均时效", "+0.8 min", delta="安全冗余")
    m2.metric("违章风险", "-18%", delta="-2.1%", delta_color="inverse")
    m3.metric("安全评分", "+35%", delta="优")
    
    # 展示压力波动模拟图
    chart_data = pd.DataFrame({"传统模式": [50, 60, 90, 40], "干预模式": [45, 50, 65, 42]})
    st.line_chart(chart_data)

st.divider()
st.caption("演示备注：本系统通过硬件传感器采集心率，利用 AI 模型预测情绪波动，实现从‘事后处理’向‘事前干预’的转变。")