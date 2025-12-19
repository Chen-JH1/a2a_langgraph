"""
通用LangGraph框架：小说推荐Agent（已修复可运行）
功能：根据用户输入的小说类型，推荐对应的小说名称
"""
import json
import logging
from typing import TypedDict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END


# ======================== 基础配置 ========================
# 配置日志（方便调试）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ======================== 状态定义 ========================
class State(TypedDict):
    """小说推荐Agent的状态定义"""
    conversation: str  # 对话历史
    type: str  # 小说类型
    recommended_books: Optional[str]  # 新增：存储推荐结果



# ======================== 提示词模板 ========================
novel_template = """
系统提示：你是专业的图书管理员，基于对话生成书籍或小说，仅输出书名。
规则：
- 如果用户提供了明确的小说类型，直接返回该类型下的2本小说书名，每行一本
- 如果用户没有提供明确的小说类型，返回：{{\"status\": \"input_required\", \"message\": \"请提供书籍类型，如玄幻、科技\"}}

用户输入：{conversation}

请严格按照以上规则回复：
"""


# ======================== 核心节点函数 ========================
def generate_book_node(state: State) -> State:
    """
    小说推荐核心节点：根据对话历史生成推荐结果
    关键修复：补充LLM调用逻辑、返回更新后的state
    """
    # 初始化LLM（使用deepseek模型）
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key="sk-52e226ac3cac46838cb282b45b1a648e",
        base_url="https://gateway.ai.cloudflare.com/v1/d2cbfe461e343906da9615cbceab35c6/test1/deepseek",
        temperature=0,  # 固定输出，适合推荐场景
        streaming=False,  # 关闭流式，简化结果处理
    )

    # 使用 ChatPromptTemplate 包装模板字符串
    prompt = ChatPromptTemplate.from_template(novel_template)
    chain = prompt | llm

    # 调用LLM生成结果
    try:
        # 传入对话历史参数
        llm_response: BaseMessage = chain.invoke({"conversation": state["conversation"]})
        # 提取LLM返回的内容
        book_result = llm_response.content.strip()

        # 更新状态：存储推荐结果
        state["recommended_books"] = book_result
        logger.info(f"成功生成小说推荐结果：{book_result}")

    except Exception as e:
        logger.error(f"生成推荐结果失败：{str(e)}", exc_info=True)
        state["recommended_books"] = json.dumps({
            "status": "error",
            "message": f"推荐失败：{str(e)}"
        })

    # 必须返回更新后的state（LangGraph节点核心要求）
    return state


# ======================== 构建LangGraph ========================
def build_novel_recommend_graph():
    """
    构建小说推荐的LangGraph图
    """
    graph = StateGraph(State)

    # 添加核心节点
    graph.add_node("generate_book", generate_book_node)

    # 定义流程：开始 → 生成推荐 → 结束
    graph.add_edge(START, "generate_book")
    graph.add_edge("generate_book", END)

    # 编译图并返回
    return graph.compile()




# ======================== 测试运行 ========================
if __name__ == '__main__':
    # 1. 构建小说推荐图
    novel_graph = build_novel_recommend_graph()
    logger.info("小说推荐Agent构建完成")

    # 3. 测试用例1：正常查询（玄幻小说）
    print("\n=== 测试用例1: 玄幻小说推荐 ===")
    test_state_1 = State(
        conversation="user: 推荐玄幻小说",
        type="玄幻",
        recommended_books=None  # 初始值为None
    )
    result_1 = novel_graph.invoke(test_state_1)
    print(f"输入：{test_state_1['conversation']}")
    print(f"推荐结果：{result_1['recommended_books']}")

    # # 4. 测试用例2：无有效类型（触发提示）
    # print("\n=== 测试用例2: 无有效类型输入 ===")
    # test_state_2 = State(
    #     conversation="user: 你好",
    #     type="未知",
    #     recommended_books=None
    # )
    # result_2 = novel_graph.invoke(test_state_2)
    # print(f"输入：{test_state_2['conversation']}")
    # print(f"推荐结果：{result_2['recommended_books']}")
