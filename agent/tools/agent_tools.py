import os.path
import sys
from pathlib import Path

# 修正：计算项目根目录（当前文件在 agent/tools/ 下，往上3级）
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from util.logger_handler import logger
from langchain_core.tools import tool
from rag.rag_service import RagSummarizeService
import random
from util.config_handler import agent_conf
from util.path_tool import get_abs_path
from datetime import datetime

# 初始化 RAG 服务
rag = RagSummarizeService()

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]
month_arr = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07",
             "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]
external_data = {}


@tool(description=(
    "检索本产品官方知识库，获取扫地机器人的功能介绍、型号差异、参数、使用设置、"
    "维护保养、故障排查等官方说明。"
    "凡是涉及本产品任何具体信息的问题，都必须先调用本工具再回答，"
    "不允许凭常识作答；本工具返回“知识库中未包含该信息”时，如实告知用户并建议联系人工客服。"
    "参数 query 传用户问题的核心检索词（如“自动集尘 哪些系列”“木地板 水量”），不要带语气词。"
))
def rag_summarize_tool(query: str) -> str:
    return rag.rag_summarize(query)


@tool(description="获取指定城市的天气，以消息字符串的形式返回")
def get_weather(city: str) -> str:
    return f"城市{city}天气为晴天，气温26摄氏度"


@tool(description="获取用户所在的城市名称，以纯字符串的形式返回")
def get_user_location() -> str:
    return random.choice(["深圳", "广州", "甘肃"])


@tool(description="获取用户的id，以纯字符串的形式返回")
def get_user_id() -> str:
    return random.choice(user_ids)


@tool(description="获取当前月份，以纯字符串的形式返回")
def get_current_month() -> str:
    return datetime.now().strftime("%Y-%m")


def generate_external_data():
    global external_data
    if external_data:
        return
    external_data_path = get_abs_path(agent_conf["external_data_path"])
    if not os.path.exists(external_data_path):
        raise FileNotFoundError(f"外部数据文件 {external_data_path} 不存在")
    with open(external_data_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines[1:]:  # 跳过表头
            line = line.strip()
            if not line:
                continue
            arr = line.split(",")
            if len(arr) < 6:
                continue
            user_id = arr[0].strip('"')
            month = arr[1].strip('"')
            # 修正1：使用 + 拼接成一个完整的字符串，而不是用逗号分隔（逗号会生成元组）
            description = (
                "户型: " + arr[2].strip('"') + ", "
                "家庭类型: " + arr[3].strip('"') + ", "
                "地面材质: " + arr[4].strip('"') + ", "
                "覆盖率: " + arr[5].strip('"') + ", "
                "漏扫区域: " + (arr[6].strip('"') if len(arr) > 6 else "无") + ", "
                "边刷磨损: " + (arr[7].strip('"') if len(arr) > 7 else "正常") + ", "
                "滤网状态: " + (arr[8].strip('"') if len(arr) > 8 else "正常") + ", "
                "电池剩余寿命: " + (arr[9].strip('"') if len(arr) > 9 else "未知") + "天, "
                "毛发清理效率: " + (arr[10].strip('"') if len(arr) > 10 else "未知") + ", "
                "手动清扫频率: " + (arr[11].strip('"') if len(arr) > 11 else "未知") + ", "
                "自动清扫面积: " + (arr[12].strip('"') if len(arr) > 12 else "未知") + ", "
                "回充成功率: " + (arr[13].strip('"') if len(arr) > 13 else "未知") + ", "
                "备注: " + (arr[14].strip('"') if len(arr) > 14 else "无")
            )
            if user_id not in external_data:
                external_data[user_id] = {}
            external_data[user_id][month] = description


@tool(description="从外部系统中获取用户的使用记录，以纯字符串的形式返回,如果未检索到返回空字符串")
def fetch_external_data(user_id: str, month: str) -> str:
    generate_external_data()
    try:
        # 修正2：直接返回描述字符串，而不是试图访问字典字段
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[fetch_external_data]未能检索到用户:{user_id}在{month}的使用记录数据")
        return ""


@tool(description="根据用户ID和月份生成详细的使用报告，返回Markdown格式的报告字符串")
def fill_context_for_report(user_id: str, month: str, template_type: str = "standard") -> str:
    """
    生成用户使用报告。
    先调用 fetch_external_data 获取数据，若为空则返回友好提示。
    """
    # 获取数据
    data = fetch_external_data.invoke({"user_id": user_id, "month": month})

    if not data:
        return f"未找到用户 {user_id} 在 {month} 的使用数据，无法生成详细报告。建议您检查该月份是否有使用记录，或联系客服获取帮助。"

    # 构建报告（此处为示例模板，可根据需要扩展）
    now = __import__('datetime').datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = f"""
# 用户使用报告

**用户ID**: {user_id}  
**报告月份**: {month}  
**生成时间**: {now}  

## 使用概况
根据您的使用记录，我们为您整理了以下关键数据：

- 数据详情: {data}

## 建议
1. 根据数据中的保养提示（如“边刷磨损”、“滤网状态”等），及时进行维护。
2. 若发现清洁效率下降，建议清理或更换相关部件。
3. 定期检查电池寿命和滤网状态，确保设备正常运行。

---
*本报告由智能助手自动生成，如需更详细的分析，请联系人工客服。*
"""
    return report



if __name__ == "__main__":
    # 修正3：使用 2025-01 测试（因为 records.csv 中是 2025 年的数据）
    result = fetch_external_data.invoke({"user_id": "1001", "month": "2025-01"})
    print(result)