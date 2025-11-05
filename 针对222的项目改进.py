import json
from openai import OpenAI
from dotenv import load_dotenv
import os
from datetime import datetime,timezone
from tavily import TavilyClient
load_dotenv()
PROMPT = """
你是专业卖方分析师。
任务：针对给定公司，给出未来6–12个月“对估值弹性最大”的2~4个关键要点（不限定看多或看空，取决于具体情况），
并附上最近180天的原始链接（完整URL）。
严格遵守以下要求：
【方法】
1) 必须使用浏览功能检索并核实，优先引用：公司IR/新闻稿/财报/业绩会材料、官方监管披露，
其次路透/彭博/日经/华尔街日报/财联社/第一财经等一线媒体。
2) 重点关注最近180天内发生或即将发生的重大事件（截至{current_date}），尤其是影响股价或长远发展的事件。
3) 所有事实点可溯源；每个要点列2–4条完整URL（https开头，非短链）。
4) 数值必须可度量：watch中用≥/≤/%/ppt/YoY/QoQ等阈值。
5) 日期格式YYYY-MM-DD。
6) 仅输出JSON。
【输出JSON结构】
{{
  "company": "<公司（含股票代码）>",
  "timeframe": "未来6–12个月",
  "key_points": [
    {{
      "point": "<单句要点≤35字>",
      "why": "<≤20字：为什么关键>",
      "watch": ["<指标1>", "<指标2>", "<指标3>"],
      "tp_link": "<一句话：如何传导估值>",
      "stance": "<积极/正向但需验证/中性/谨慎>",
      "confidence": 0.00-1.00,
      "sources": ["<完整URL1>", "<完整URL2>"]
    }}
  ],
  "notes": ["可选补充≤2条"]
}}
【公司】{ticker} {company_name}
"""
PROMPT_MERGE = """
你是专业卖方分析师，任务：合并两个输入的股票信息，生成严谨估值要点。
输入信息：
1️⃣ 第一个输入：{input1}
2️⃣ 第二个输入：{input2}
规则：
- 保留一致信息，整合差异部分。
- 若有缺失或冲突，用逻辑判断取可信版本。
- 所有要点需有2-4条最近180天内的完整URL。
- 输出必须为JSON。
输出格式：
【输出JSON结构】
{{
  "company": "<公司（含股票代码）>",
  "timeframe": "未来6–12个月",
  "key_points": [
    {{
      "point": "<单句要点≤35字>",
      "why": "<≤20字：为什么关键>",
      "watch": ["<指标1>", "<指标2>", "<指标3>"],
      "tp_link": "<一句话：如何传导估值>",
      "stance": "<积极/正向但需验证/中性/谨慎>",
      "confidence": 0.00-1.00,
      "sources": ["<完整URL1>", "<完整URL2>"]
    }}
  ],
  "notes": ["可选补充≤2条"]
}}
【公司】{ticker} {company_name}
请输出JSON后以 "final" 结尾。
"""

class Analysis:
    def __init__(self,ticker:str="1810.HK",company_name:str="小米集团"):
        self.ticker=ticker
        self.company_name=company_name
        self.current_date=datetime.now(timezone.utc).astimezone(timezone.utc).strftime("%Y-%m-%d")

    def get_openai_info(self):
        prompt = PROMPT.format(
            ticker=self.ticker,
            company_name=self.company_name,
            current_date=self.current_date
        )
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-4",
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    def web_search_dp(self,ticker:str="1810.HK",company_name:str="小米集团"):
        tavily_api_key=os.getenv("TAVILY_KEY")
        query=f"{ticker} {company_name}在截止{self.current_date}最近180天的财报 重大事件 监管披露"
        client=TavilyClient(api_key=tavily_api_key)
        response=client.search(query=query,
                               search_depth="basic",
                               max_results=3,
                               filter={
                                   "date_range": "last_180_days",
                                   "domains": ["mi.com", "hkexnews.hk", "cls.cn", "163.com"]
                               },
                               languages=["zh"],
                               include_raw_content=False,
                               timeout=20
                               )
        results=response.get("results",[])
        formatted = "\n\n".join(
            [
                f"【{i + 1}】{r.get('title', '无标题')}\n链接：{r.get('url', '无链接')}\n摘要：{r.get('snippet', '无摘要')[:150]}..."
                for i, r in enumerate(results)]
        )
        print(f"[Tavily] 返回 {len(results)} 条结果")
        return formatted or "未找到最近180天权威信息"

    def get_deepseek_info(self):
        tools=[
            {
            "type":"function",
            "function":{
                "name":"web_search_dp",
                "description":"检索公司最近180天的权威信息",
                "parameters":{
                    "type":"object",
                    "properties":{
                        "ticker":{"type":"string"},
                        "company_name":{"type":"string"}
                    },
                    "required":["ticker","company_name"]
                }
            }
            }
        ]
        client=OpenAI(api_key=os.getenv("LLM_API_KEY"),base_url=os.getenv("LLM_BASE_URL"))
        messages=[{
            "role":"user",
            "content":PROMPT.format(ticker=self.ticker,company_name=self.company_name,current_date=self.current_date)
        }]
        for step in range( 5 ):
            response=client.chat.completions.create(
                model="deepseek-chat",
                temperature=0.0,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            msg=response.choices[0].message
            messages.append(msg)
            if getattr(msg,"tool_calls",None):
                args=json.loads(msg.tool_calls[0].function.arguments)
                result=self.web_search_dp(args["ticker"],args["company_name"])
                messages.append(
                    {
                        "role":"tool",#标记是工具的调用
                        "tool_call_id":msg.tool_calls[0].id,#保证工具调动时知道是谁调用了，保证调用链的完整性
                        "name":"web_search_dp",#工具名称
                        "content":result#调用工具处理后模型返回的结果
                    }
                )
            elif "final" in (msg.content or "").lower():
                return msg.content
        return "达到最大的循环步数了"
    def merge_openai_deepseek(self):
        input1=self.get_openai_info()
        input2 = self.get_deepseek_info()
        PROMPT1 = PROMPT_MERGE.format(ticker=self.ticker,company_name=self.company_name,input1=input1,input2=input2)
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_API_URL"))
        response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0.0,
            messages=[{"role": "user", "content": PROMPT1}],

        )
        return response.choices[0].message.content
if __name__=="__main__":
    analysis=Analysis()
    print("=======OpenAI==============\n")
    print(analysis.get_openai_info())
    print("=======OpenAI响应完成==============\n")
    print("=======DeepSeek==============\n")
    print(analysis.get_deepseek_info())
    print("=======DeepSeek响应完成==============\n")
    print("=======MergeInformation==============\n")
    print(analysis.merge_openai_deepseek())









