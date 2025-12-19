"""
业务配置文件：仅需修改此文件适配新业务
包含：基础配置（LLM/数据库）+ 业务专属配置（Schema/Prompt/格式化）
"""


# ======================== 基础配置（通用，改值即可） ========================
class UniversalConfig:
    """LLM+数据库基础配置"""
    # LLM配置
    model_name = "deepseek-chat"
    api_key = "sk-52e226ac3cac46838cb282b45b1a648e"  # 替换为你的LLM密钥
    api_base = "https://gateway.ai.cloudflare.com/v1/d2cbfe461e343906da9615cbceab35c6/test1/deepseek"  # 替换为你的LLM地址
    temperature = 0
    streaming = True

    # 数据库配置
    db_url = "mysql+pymysql://root:root@localhost:3306/test01?charset=utf8mb4"
    db_pool_size = 10
    db_max_overflow = 20

    # 时区
    timezone = "Asia/Shanghai"


# ======================== 业务专属配置（必改） ========================
def get_business_schema():
    """业务表结构（示例：订单表，替换为你的表）"""
    return """
CREATE TABLE IF NOT EXISTS order_data (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    order_no VARCHAR(32) NOT NULL COMMENT '订单编号',
    user_id VARCHAR(64) NOT NULL COMMENT '用户ID',
    order_amount DECIMAL(10,2) COMMENT '订单金额(元)',
    order_status TINYINT COMMENT '1-待支付 2-已支付 3-已取消 4-已完成',
    date DATETIME COMMENT '创建时间',
    product_name VARCHAR(128) COMMENT '商品名称',
    city VARCHAR(256) COMMENT '配送地址'
) ENGINE=INNODB DEFAULT CHARSET=utf8mb4 COMMENT='订单表';
    """


def get_sql_prompt_template():
    """SQL生成Prompt（示例：订单查询，替换为你的业务）"""
    return """
系统提示：你是专业的订单SQL生成器，基于对话生成SELECT语句，仅输出SQL或追问JSON。
- 无结果不编造，输出纯SQL
示例：
- 对话: user: 我的2025-07-30订单
  输出: SELECT * FROM order_data WHERE DATE(date) = '2025-07-30'
- 对话: user: 你好
  输出: {{"status": "input_required", "message": "请提供订单查询条件，如订单号、日期、状态"}}

【对话历史】: {conversation}
【数据库表结构】:{schema}
【当前日期】: {current_date} ({timezone})
    """


def format_business_result(sql_result: list[dict], error: str = None) -> str:
    """结果格式化（示例：订单，替换为你的业务）"""
    if error:
        return f"查询失败：{error}"
    if not sql_result:
        return "未查询到订单数据，请补充条件重试"

    # 订单状态映射
    lines = []
    for idx, order in enumerate(sql_result, 1):
        lines.append(
            f"【订单{idx}】\n"
            f"编号：{order.get('order_no', '-')}\n"
            f"金额：{order.get('order_amount', 0)}元\n"
            f"商品：{order.get('product_name', '-')}"
            f"状态：{order.get('order_status', '-')}"
            f"配送地址：{order.get('city', '-')}"
        )
    return "\n\n".join(lines)


def get_agent_card_config():
    """Agent卡片配置（示例：订单查询，替换为你的业务）"""
    return {
        "name": "Order Query Assistant",
        "description": "订单查询助手，支持自然语言查订单",
        "url": "http://localhost:5005",
        "version": "1.0.0",
        "capabilities": {"streaming": True, "memory": True},
        "skills": [
            {
                "name": "execute order query",
                "description": "查询订单信息",
                "examples": ["我的2025-07-30订单", "订单号OD20250730001详情"]
            }
        ]
    }