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

# 导入通用LangGraph和业务配置
from langgraph_core import build_universal_sql_graph, SQLState
from business_config import get_agent_card_config
from business_config import UniversalConfig  # 基础配置内联到业务配置，减少文件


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


# ======================== A2A服务器核心 ========================
class UniversalSQLQueryServer(A2AServer):
    """通用SQL查询A2A服务器"""

    def __init__(self):
        # 加载业务Agent配置
        agent_config = get_agent_card_config()
        agent_card = self._build_agent_card(agent_config)
        super().__init__(agent_card=agent_card)

        # 初始化LangGraph
        self.sql_graph = build_universal_sql_graph()
        self.conf = UniversalConfig()  # 基础配置

    def _build_agent_card(self, config: dict) -> AgentCard:
        """构建Agent卡片"""
        skills = [
            AgentSkill(
                name=skill["name"],
                description=skill["description"],
                examples=skill["examples"]
            ) for skill in config["skills"]
        ]
        return AgentCard(
            name=config["name"],
            description=config["description"],
            url=config["url"],
            version=config["version"],
            capabilities=config["capabilities"],
            skills=skills
        )

    def handle_task(self, task):
        """处理客户端任务（通用逻辑）"""
        # 提取用户输入
        message_data = task.message or {}
        content = message_data.get("content", {})
        conversation = content.get("text", "") if isinstance(content, dict) else ""
        logger.info(f"处理对话：{conversation}")

        try:
            # 日期/时区处理
            tz = pytz.timezone(self.conf.timezone)
            current_date = datetime.now(tz).strftime('%Y-%m-%d')

            # 初始化LangGraph状态
            initial_state = SQLState(
                conversation=conversation,
                current_date=current_date,
                timezone=self.conf.timezone,
                sql=None,
                need_prompt=False,
                prompt_message="",
                sql_result=None,
                final_response=None,
                error=None
            )
            logger.info(f"初始化state状态：{initial_state}")
            # 运行LangGraph
            graph_result = self.sql_graph.invoke(initial_state)
            logger.info(f"graph结果：{graph_result}")
            # 结果处理
            if graph_result["need_prompt"]:
                task.status = TaskStatus(
                    state=TaskState.INPUT_REQUIRED,
                    message={"role": "agent", "content": {"text": graph_result["prompt_message"]}}
                )
            else:
                task.artifacts = [{"parts": [{"type": "text", "text": graph_result["final_response"]}]}]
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
    logger.info("启动服务器：0.0.0.0:5005")
    run_server(server, host="0.0.0.0", port=5005)


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except KeyboardInterrupt:
        logger.info("程序被用户中断")
        print("\n✅ 程序已退出")
        sys.exit(0)