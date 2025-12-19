import streamlit as st
from python_a2a import AgentNetwork
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from config import Config
import json
from datetime import datetime
import pytz
import re
import logging

# ======================== 1. 日志配置 ========================
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(handler)

# ======================== 2. 页面配置 ========================
st.set_page_config(page_title="基于A2A的查询智能助手",layout="wide",page_icon="📊")

# 简洁界面
st.markdown("""
<style>
body {
    font-family: 'Arial', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #1e1b4b 0%, #3b3e99 100%);
    color: #f5f5d5;
}
.stTextInput > div > input {
    background-color: #3a4a77;
    color: #f5f5d5;
    border-radius: 12px;
    border: 1px solid #7a8acc;
    padding: 12px;
}
.stChatMessage {
    background-color: #2c3e50;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 15px;
    box-shadow: 0 3px 6px rgba(0,0,0,0.2);
    color: #ecf0f1;
    font-size: 1.1em;
    line-height: 1.5;
}
.stChatMessage.user {
    background-color: #34495e;
    color: #ecf0f1;
    font-size: 1.1em;
    line-height: 1.5;
}
.stExpander {
    background-color: #3a4a77;
    border-radius: 12px;
    border: 1px solid #7a8acc;
    transition: all 0.3s ease;
}
.stExpander > summary {
    font-size: 1.3em;
    font-weight: 500;
    color: #d4d9ff;
}
.stExpander:hover {
    border-color: #8a9cff;
    box-shadow: 0 4px 10px rgba(0,0,0,0.25);
}
h1 {
    color: #d4d9ff;
    font-weight: 300;
    font-size: 2.5em;
}
h2, h3 {
    color: #d4d9ff;
    font-weight: 300;
}
.card-title {
    color: #8a9cff;
    font-size: 1.6em;
    margin-bottom: 10px;
}
.card-content {
    color: #f5f5d5;
    font-size: 0.95em;
}
.footer {
    text-align: center;
    color: #d4d9ff;
    padding: 20px;
    font-size: 1.2em;
}
</style>
""", unsafe_allow_html=True)

# ======================== 3. 会话状态初始化 ========================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_network" not in st.session_state:
    # 仅初始化订单Agent网络
    network = AgentNetwork(name="Assistant Network")
    network.add("Order Query Assistant", "http://localhost:5005")
    network.add("Rag Query Assistant", "http://localhost:5006")
    st.session_state.agent_network = network

    # 加载LLM（用于手工意图识别+结果格式化）
    conf = Config()
    st.session_state.llm = ChatOpenAI(
        model=conf.model_name,
        api_key=conf.api_key,
        base_url=conf.api_url,
        temperature=0
    )

    # 订单Agent URL
    st.session_state.agent_urls = {
        "Order Query Assistant": "http://localhost:5005",
        "Rag Query Assistant": "http://localhost:5006"
    }
    # 对话历史（用于意图识别上下文）
    st.session_state.conversation_history = ""

# ======================== 4. 核心Prompt（手工意图识别+结果格式化） ========================
# 4.1 订单专属意图识别Prompt（修复模板变量错误，优化日期提取逻辑）
intent_prompt = ChatPromptTemplate.from_template("""
系统提示：您是一个专业的意图识别专家，基于用户查询和对话历史，识别意图并提取槽位。严格遵守规则：
- 支持意图：['order' (订单查询), 'rag' (rag查询)] 或其组合（如 ['order', 'rag']）。
- 如果意图超出范围，返回意图 'out_of_scope'。
- 提取槽位：
  - order: city (城市，多个用逗号分隔), date (日期，必须转换为YYYY-MM-DD格式)。
  - rag:  type(类型,例如：人工智能、玄幻、科技)。
- 日期提取规则（优先级：用户明确日期 > 对话历史日期 > 默认值）：
  1. 优先从用户最新查询中提取明确的日期表述，包括：
     - 中文格式：X年X月X日、今年X月X日、本月X日、昨天/今天/明天/后天；
     - 数字格式：YYYY-MM-DD、YYYY/MM/DD、YYYY.MM.DD（均转换为YYYY-MM-DD）；
     - 相对日期：上周、上个月、去年等（转换为具体日期）；
  2. 如果用户查询中明确提到了日期（如"2025-07-08的订单"），必须使用用户指定的日期；
  3. 仅当用户查询中完全没有提及任何日期信息时（如"查询订单"），才使用默认日期{current_date}；
- 如果意图为组合，只提取公共槽位，并在后续处理中分别填充。
- 如果槽位缺失，返回 'missing_slots' 列表和追问消息,不得回复空信息。
- 对于order：如果用户没有指定city，则保持city为空（不设置默认值）；date严格按上述日期规则提取。
- 输出严格为JSON：{{"intents": ["intent1", "intent2"], "slots": {{"intent1": {{"slot1": "value1"}}, "intent2": {{"slot2": "value2"}}}}, "missing_slots": {{"intent1": ["slot1"]}}, "follow_up_message": "追问消息"}}。不要添加额外文本！
- 当前日期：{current_date} (Asia/Shanghai)
- 基于整个对话历史填充槽位，优先最新查询。
- 示例：
  用户输入"帮我查询今年7月15日的订单" → slots.order.date = "2025-07-15"（假设今年是2025）；
  用户输入"查询2024年8月1日北京的订单" → slots.order.city = "北京", slots.order.date = "2024-08-01"；
  用户输入"查询2025-07-08的订单信息" → slots.order.date = "2025-07-08", slots.order.city = ""；
  用户输入"查询订单" → slots.order.date = "{current_date}", slots.order.city = ""；
  用户输入"查询北京订单" → slots.order.city = "北京", slots.order.date = "{current_date}"。
当前对话历史：{conversation_history}
用户查询：{query}
""")

# 4.2 订单结果格式化Prompt
summarize_order_prompt = ChatPromptTemplate.from_template("""
系统提示：将原始订单数据格式化为清晰的中文文本，规则：
1. 核心信息：订单编号、金额、商品、创建时间；
2. 状态映射：1→待支付 2→已支付 3→已取消 4→已完成；
3. 无数据时提示："未查询到符合条件的订单，请核对订单号/日期后重试"；
4. 格式简洁，分条展示，语气专业友好，100-150字。

查询条件：{query_str}
原始订单数据：{raw_response}
""")

summarize_rag_prompt = ChatPromptTemplate.from_template(
    """
系统提示：您是一位小说阅读专家，基于用户查询生成小说描述。规则：
- 推荐的描述、原因。
- 基于槽位：小说类型。
- 语气：热情推荐，。
- 备注：内容生成，仅供参考。
- 保持中文，150-250字。

查询：{query}
槽位：{slots}
    """
)

# ======================== 5. 主界面布局 ========================
st.title("📊 基于A2A的查询智能助手")
st.markdown("欢迎体验！输入相关问题，系统将识别意图并调用相关Agent。")

col1, col2 = st.columns([2, 1])

# ======================== 6. 左侧对话区域（手工意图判断核心逻辑） ========================
with col1:
    st.subheader("💬 对话")

    # 展示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 用户输入处理
    if prompt := st.chat_input("请输入查询需求..."):
        # 记录用户消息
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.conversation_history += f"\nUser: {prompt}"
        logger.info(f"1: {prompt}{st.session_state.conversation_history}")
        # 获取 LLM 和当前日期/年份（提前计算年份，避免模板中索引）
        llm = st.session_state.llm
        current_date = datetime.now(pytz.timezone('Asia/Shanghai')).strftime('%Y-%m-%d')
        current_year = current_date[:4]  # 提前计算当前年份，作为独立变量
        logger.info(f"2: {current_date}, 当前年份：{current_year}")
        with st.spinner("正在识别意图..."):
            try:
                # ========== 步骤1：调用LLM识别意图 ==========
                # 直接传入提前计算好的current_year，无需再处理模板
                chain = intent_prompt | llm
                intent_response = chain.invoke({ "conversation_history": st.session_state.conversation_history, "query": prompt, "current_date": current_date, "current_year": current_year  }).content.strip()

                logger.info(f"意图识别原始响应: {intent_response}")
                # 清理响应，确保是JSON
                intent_response = re.sub(r'^```json\s*|\s*```$', '', intent_response).strip()
                logger.info(f"清理后响应: {intent_response}")
                intent_output = json.loads(intent_response)

                # 提取意图/槽位/缺失信息
                intents = intent_output.get("intents", [])
                slots = intent_output.get("slots", {})
                missing_slots = intent_output.get("missing_slots", {})
                follow_up_message = intent_output.get("follow_up_message", "")
                logger.info(f"解析意图输出: {intent_output}")

                # ========== 步骤2：手工判断意图分支 ==========
                if "out_of_scope" in intents: # 超出范围意图
                    response = "您好！我是专属查询助手，仅支持订单和小说信息的查询。如果您有任何相关方面的需求，请随时告诉我，我会尽力为您提供帮助!"

                elif missing_slots: # 缺失关键槽位
                    response = follow_up_message
                    st.session_state.conversation_history += f"\nAssistant: {response}"

                else:
                    responses = []
                    routed_agents = []
                    for intent in intents:
                        agent_name = "Order Query Assistant" if intent == "order" else "Rag Query Assistant" if intent == "rag" else None
                        if agent_name:
                            # 构建查询语句，确保满足服务器要求
                            intent_slots = slots.get(intent, {})

                            if intent == "order":
                                # 仅在date完全缺失时设置默认值（强化防御逻辑）
                                if not intent_slots.get("city"):
                                    intent_slots["city"] = "北京,上海,广州,深圳"
                                if not intent_slots.get("date"):
                                    intent_slots["date"] = current_date
                                query_str = f"{intent_slots['city']} {intent_slots['date']}"
                            else :
                                query_str = f"{intent_slots['type']}"

                            # 调用代理（同步，确保顺序）
                            agent = st.session_state.agent_network.get_agent(agent_name)
                            raw_response = agent.ask(query_str)
                            logger.info(f"{agent_name} 原始响应: {raw_response}")

                            # 总结
                            if agent_name == "Order Query Assistant":
                                chain = summarize_order_prompt | llm
                                sum_response = chain.invoke( {"query_str": query_str, "raw_response": raw_response}).content.strip()
                                logger.info(f"{agent_name} 原始响应: {sum_response}")

                            else:  # Rag Query Assistant
                                chain = summarize_rag_prompt | llm
                                sum_response = chain.invoke( {"query": query_str,"slots": slots}).content.strip()

                            responses.append(sum_response)
                            routed_agents.append(agent_name)
                        else:
                            responses.append("暂不支持此意图。")

                    response = "\n\n".join(responses)
                    if routed_agents:
                        response = f"**路由至：{', '.join(set(routed_agents))}**\n\n" + response
                    st.session_state.conversation_history += f"\nAssistant: {response}"

                # 显示助手消息
                with st.chat_message("assistant"):
                    st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except json.JSONDecodeError as json_err:
                logger.error(f"意图识别JSON解析失败，响应内容: {intent_response}")
                error_message = f"意图识别JSON解析失败：{str(json_err)}。请重试。"
                with st.chat_message("assistant"):
                    st.markdown(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})
            except Exception as e:
                logger.error(f"处理异常: {str(e)}")
                error_message = f"处理失败：{str(e)}。请重试。"
                with st.chat_message("assistant"):
                    st.markdown(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})

# ======================== 7. 右侧Agent信息区域 ========================
with col2:
    st.subheader("🛠️ 多Agent信息")
    for agent_name in st.session_state.agent_network.agents.keys():
        agent_card = st.session_state.agent_network.get_agent_card(agent_name)
        agent_url = st.session_state.agent_urls.get(agent_name, "未知地址")

        with st.expander(f"Agent: {agent_name}", expanded=False):
            st.markdown(f"<div class='card-title'>核心技能</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-content'>{[skill.name for skill in agent_card.skills]}</div>",  unsafe_allow_html=True)
            st.markdown(f"<div class='card-title'>功能描述</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-content'>{agent_card.description}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-title'>服务地址</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-content'>{agent_url}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-title'>运行状态</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='card-content'>在线 ✅</div>", unsafe_allow_html=True)

# ======================== 8. 页脚 ========================
st.markdown("---")
st.markdown( '<div class="footer">Powered by cjh | 查询系统 v1.0</div>', unsafe_allow_html=True)