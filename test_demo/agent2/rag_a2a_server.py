#!/usr/bin/env python
"""
通用A2A SQL查询服务器：包含A2A框架、日志、启动逻辑
无需修改，直接运行
"""
import colorlog
import logging
import sys
from datetime import datetime
import pytz
from python_a2a import A2AServer, run_server, AgentCard, AgentSkill, TaskStatus, TaskState
from rag_langgraph_core import build_novel_recommend_graph,State


# ======================== 日志配置 ========================
def init_logger():
    """初始化彩色日志"""
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s - %(levelname)s - %(message)s',
        log_colors={'INFO': 'green', 'ERROR': 'red', 'WARNING': 'yellow'}
    ))
    logger = colorlog.getLogger()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = init_logger()

agent_card = AgentCard(
    name="Rag Query Assistant",  # 通用业务查询助手（适配时修改）
    description="基于LangChain提供通用业务数据查询服务的助手",  # 适配时修改
    url="http://localhost:5006",  # 适配时修改端口
    version="1.0.0",
    capabilities={"streaming": True, "memory": True},
    skills=[
        AgentSkill(
            name="生成小说",  # 适配时修改技能名
            description="根据用户要求生成对应小说",  # 适配时修改
            examples=[""]  # 适配时修改示例
        )
    ]
)

# ======================== A2A服务器核心 ========================
class UniversalSQLQueryServer(A2AServer):
    """通用SQL查询A2A服务器"""

    def __init__(self):
        # 加载业务Agent配置
        super().__init__(agent_card=agent_card)

        # 初始化LangGraph
        self.sql_graph = build_novel_recommend_graph()

    def handle_task(self, task):
        """处理客户端任务（通用逻辑）"""
        # 提取用户输入
        message_data = task.message or {}
        content = message_data.get("content", {})
        conversation = content.get("text", "") if isinstance(content, dict) else ""
        logger.info(f"处理对话：{conversation}")

        try:
            # 初始化LangGraph状态
            initial_state = State(
                conversation=conversation,
                type="",
            )
            logger.info(f"初始化state状态：{initial_state}")
            # 运行LangGraph
            graph_result = self.sql_graph.invoke(initial_state)
            logger.info(f"graph结果：{graph_result}")
            # 结果处理

            task.artifacts = [{"parts": [{"type": "text", "text": graph_result["recommended_books"]}]}]
            task.status = TaskStatus(state=TaskState.COMPLETED)

        except Exception as e:
            logger.error(f"任务处理失败: {str(e)}")
            error_msg = f"查询失败: {str(e)} 请重试或提供更多细节。"
            task.artifacts = [{"parts": [{"type": "text", "text": error_msg}]}]
            task.status = TaskStatus(state=TaskState.COMPLETED)

        return task


# ======================== 启动逻辑 ========================
def main():
    # 初始化服务器
    server = UniversalSQLQueryServer()

    # 打印服务器信息
    print("\n=== 通用SQL查询服务器 ===")
    print(f"名称: {server.agent_card.name}")
    print(f"描述: {server.agent_card.description}")
    print(f"版本: {server.agent_card.version}")
    print("\n支持技能:")
    for skill in server.agent_card.skills:
        print(f"- {skill.name}: {skill.description}")
        print(f"  示例: {', '.join(skill.examples)}")

    # 启动服务器
    logger.info("启动服务器：0.0.0.0:5006")
    run_server(server, host="0.0.0.0", port=5006)


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except KeyboardInterrupt:
        logger.info("程序被用户中断")
        print("\n✅ 程序已退出")
        sys.exit(0)