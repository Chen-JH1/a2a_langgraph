"""
通用LangGraph框架：SQL生成/执行/格式化（无需修改）
依赖business_config.py的业务配置
"""
import json
import logging
from typing import TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError


# 导入业务配置和基础配置
from business_config import (
    UniversalConfig,  # 基础配置内联
    get_business_schema,
    get_sql_prompt_template,
    format_business_result
)

logger = logging.getLogger(__name__)


# ======================== 状态 ========================
class SQLState(TypedDict):
    """通用SQL查询状态"""
    conversation: str  # 对话历史
    current_date: str  # 当前日期
    timezone: str  # 时区
    sql: str | None  # 生成的SQL
    need_prompt: bool  # 是否追问
    prompt_message: str  # 追问消息
    sql_result: list[dict] | None  # SQL结果
    final_response: str | None  # 最终响应
    error: str | None  # 异常信息


# ======================== 通用节点函数 ========================
def generate_sql_node(state: SQLState) -> SQLState:
    """生成SQL/判断追问"""
    conf = UniversalConfig()
    llm = ChatOpenAI(
        model=conf.model_name,
        api_key=conf.api_key,
        base_url=conf.api_base,
        temperature=conf.temperature,
        streaming=conf.streaming,
    )

    # 加载业务配置
    schema = get_business_schema()
    prompt_template = get_sql_prompt_template()
    sql_prompt = ChatPromptTemplate.from_template(prompt_template)

    try:
        # 生成SQL/追问指令
        chain = sql_prompt | llm
        output = chain.invoke({
            "schema": schema,
            "conversation": state["conversation"],
            "current_date": state["current_date"],
            "timezone": state["timezone"]
        }).content.strip()

        # 解析输出
        if output.startswith('{'):
            prompt_data = json.loads(output)
            return { **state, "need_prompt": True, "prompt_message": prompt_data.get("message", "请补充查询条件"), "sql": None, "error": None }
        else:
            return {**state, "sql": output, "need_prompt": False, "error": None}
    except Exception as e:
        logger.error(f"SQL生成失败: {str(e)}")
        return { **state, "need_prompt": True, "prompt_message": "查询条件无效，请补充清晰的条件", "sql": None, "error": str(e) }



def execute_sql_node(state: SQLState) -> SQLState:
    """执行SQL"""
    if not state["sql"]:
        return {**state, "sql_result": None, "error": "无有效SQL"}

    conf = UniversalConfig()
    try:
        # 数据库连接池
        engine = create_engine(
            conf.db_url,
            pool_size=conf.db_pool_size,
            max_overflow=conf.db_max_overflow,
            pool_pre_ping=True
        )

        # 执行SQL
        with engine.connect() as conn:
            result = conn.execute(text(state["sql"]))
            sql_result = [dict(row._mapping) for row in result.fetchall()]

        engine.dispose()
        logger.info(f"SQL执行成功，返回{len(sql_result)}条数据")
        return {**state, "sql_result": sql_result, "error": None}

    except SQLAlchemyError as e:
        logger.error(f"SQL执行失败: {str(e)}")
        return {**state, "sql_result": None, "error": f"数据库失败：{str(e)}"}
    except Exception as e:
        logger.error(f"SQL执行异常: {str(e)}")
        return {**state, "sql_result": None, "error": f"执行失败：{str(e)}"}


def format_result_node(state: SQLState) -> SQLState:
    """格式化结果（调用业务函数）"""
    final_response = format_business_result(state["sql_result"], state["error"])
    return {**state, "final_response": final_response}


def prompt_user_node(state: SQLState) -> SQLState:
    """返回追问消息"""
    return {**state, "final_response": state["prompt_message"]}


# ======================== 构建LangGraph ========================
def build_universal_sql_graph() -> StateGraph:
    """构建通用SQL查询图"""
    graph = StateGraph(SQLState)

    # 添加节点
    graph.add_node("generate_sql", generate_sql_node)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("format_result", format_result_node)
    graph.add_node("prompt_user", prompt_user_node)

    # 分支判断
    def should_prompt(state: SQLState) -> Literal["prompt_user", "execute_sql"]:
        return "prompt_user" if state["need_prompt"] else "execute_sql"

    # 流程边
    graph.add_edge(START, "generate_sql")
    graph.add_conditional_edges("generate_sql", should_prompt, {
        "prompt_user": "prompt_user",
        "execute_sql": "execute_sql"
    })
    graph.add_edge("execute_sql", "format_result")
    graph.add_edge("prompt_user", END)
    graph.add_edge("format_result", END)

    return graph.compile()


if __name__ == '__main__':
    # 构建图
    graph = build_universal_sql_graph()

    # 测试用例1: 正常查询
    print("=== 测试用例1: 正常查询 ===")
    from datetime import datetime
    import pytz

    from test_demo import showGraph
    showGraph.showGraphInCode(graph, "order_agent.jpg")


    test_state = SQLState(
        conversation="user: 我的2025-07-20订单",
        current_date=datetime.now(pytz.timezone('Asia/Shanghai')).strftime('%Y-%m-%d'),
        timezone="Asia/Shanghai",
        sql=None,
        need_prompt=False,
        prompt_message="",
        sql_result=None,
        final_response=None,
        error=None
    )

    result = graph.invoke(test_state)
    if result.get("need_prompt"):
        print(f"需要追问: {result['prompt_message']}")
    else:
        print(f"SQL: {result.get('sql', 'N/A')}")
        print(f"最终响应: {result.get('final_response', 'N/A')}")



    # 测试用例2: 需要追问的情况
    # print("\n=== 测试用例2: 不完整查询 ===")
    # from datetime import datetime
    # import pytz
    # test_state2 = SQLState(
    #     conversation="user: 你好",
    #     current_date=datetime.now(pytz.timezone('Asia/Shanghai')).strftime('%Y-%m-%d'),
    #     timezone="Asia/Shanghai",
    #     sql=None,
    #     need_prompt=False,
    #     prompt_message="",
    #     sql_result=None,
    #     final_response=None,
    #     error=None
    # )
    #
    # result2 = graph.invoke(test_state2)
    # if result2.get("need_prompt"):
    #     print(f"需要追问: {result2['prompt_message']}")
    # else:
    #     print(f"SQL: {result2.get('sql', 'N/A')}")
    #     print(f"最终响应: {result2.get('final_response', 'N/A')}")

