"""V3 adds diverse date/ranking families; old holdout is regression only."""
from quantpilot_business_v2 import gold, heldout, time_range
from quantpilot_business_v2 import seeds as v2_seeds

DATE_PATTERNS = [
    "帮我看{asset}从{start}到{end}的K线。",
    "{asset}的量价研究：开始日期{start}，结束日期{end}。",
    "取{start}至{end}这段行情，分析{asset}的技术趋势。",
    "分析{asset}的技术走势，日期范围为{start}~{end}。",
    "{start}到{end}期间，{asset}的量能和均线怎么样？",
    "这次只看{asset}的价格走势，窗口限定{start}至{end}。",
    "{asset}，区间{start}~{end}，看K线变化。",
    "我要{asset}在{start}到{end}之间的技术面分析。",
]
SCOPE_PATTERNS = [
    "在{scope}里面按成交额选前五，再比较这些股票。{time}",
    "不是分析指数本身，范围是{scope}，挑三只成交最活跃的股票对比。{time}",
    "把{scope}中的个股按涨幅排个序，展示前十只的差异。{time}",
    "从{scope}中挑出五只换手最活跃的个股，横向对照。{time}",
    "这次做股票池筛选：{scope}，按成交量排名取前五只比较。{time}",
    "{scope}有哪些股票成交最活跃？选前三只比较。{time}",
    "比较{scope}里成交额最大的五只股票。{time}",
    "研究范围为{scope}，找出换手率排名前三的股票作对照。{time}",
]
OUTPUTS = ["", "不用生成看板。", "不做可视化。", "请生成看板。"]


def new_holdout():
    # Separate questions/labels, never generated from DATE_PATTERNS or SCOPE_PATTERNS.
    cases = [
        ("不是要看整个指数：只研究科创50的K线。", gold(["科创50"], "technical")),
        ("在科创50成分股里按成交额取前四名，比较各自走势。", gold([], "comparison", scope="科创50成分股")),
        ("分析紫金矿业，窗口是2022-02-07至2022-05-20，看技术面。", gold(["紫金矿业"], "technical", time_range("2022-02-07至2022-05-20", "date_range", start="2022-02-07", end="2022-05-20"))),
        ("紫金矿业的技术面，做个看板。", gold(["紫金矿业"], "technical")),
        ("回测159915，历史区间2025-02-10到2025-06-27，别扩到今天。", gold(["159915"], "backtest", time_range("2025-02-10到2025-06-27", "date_range", start="2025-02-10", end="2025-06-27"))),
        ("159915双均线信号怎么设计？先不回测。", gold(["159915"], "strategy")),
        ("建设银行的财务情况，不用生成看板。", gold(["建设银行"], "fundamental", answer="不用生成看板")),
        ("银行板块里比较最近四个报告期净利润排名前五的股票。", gold([], "comparison", time_range("最近四个报告期", "reporting_period", 4), scope="银行板块")),
        ("中证红利成分股中，挑近15个交易日换手最活跃的六只比较，不做可视化。", gold([], "comparison", time_range("近15个交易日", "trading_day", 15), answer="不做可视化", scope="中证红利成分股")),
        ("中证红利本身近15个交易日K线如何？", gold(["中证红利"], "technical", time_range("近15个交易日", "trading_day", 15))),
        ("中国海油2026-02-03至2026-05-29的分红公告，只研究这段。", gold(["中国海油"], "events", time_range("2026-02-03至2026-05-29", "date_range", start="2026-02-03", end="2026-05-29"))),
        ("中国海油的分红公告，整理一下。", gold(["中国海油"], "events")),
        ("我持有中国联通和中国电信，看看组合集中度。", gold(["中国联通", "中国电信"], "portfolio_risk")),
        ("对比中国联通和中国电信的表现，近7个月，不用生成看板。", gold(["中国联通", "中国电信"], "comparison", time_range("近7个月", "month", 7), answer="不用生成看板")),
        ("光伏板块按成交额挑前四只，做个股票对比看板。", gold([], "comparison", scope="光伏板块")),
        ("阳光电源整体怎么样？不做可视化。", gold(["阳光电源"], "comprehensive", answer="不做可视化")),
        ("我要国电南瑞2021-08-02到2021-11-26的现金流分析。", gold(["国电南瑞"], "fundamental", time_range("2021-08-02到2021-11-26", "date_range", start="2021-08-02", end="2021-11-26"))),
        ("国电南瑞现金流如何，不指定时间。", gold(["国电南瑞"], "fundamental")),
        ("上证50成分股中选过去12周涨幅最高的三只比较。", gold([], "comparison", time_range("过去12周", "week", 12), scope="上证50成分股")),
        ("只看上证50自身的技术趋势，不是成分股排名。", gold(["上证50"], "technical")),
        ("用2020-04-01至2020-10-30的数据回测510500。", gold(["510500"], "backtest", time_range("2020-04-01至2020-10-30", "date_range", start="2020-04-01", end="2020-10-30"))),
        ("对510500制定动量规则，不用生成看板。", gold(["510500"], "strategy", answer="不用生成看板")),
        ("片仔癀和云南白药，近75天的组合相关性风险。", gold(["片仔癀", "云南白药"], "portfolio_risk", time_range("近75天", "day", 75))),
        ("把片仔癀与云南白药近75天的表现作横向比较。", gold(["片仔癀", "云南白药"], "comparison", time_range("近75天", "day", 75))),
    ]
    return [{"query": q, "gold": g, "intent": "new_holdout", "family": f"v3-authored-{i // 2}",
             "pair_group": f"v3-authored-{i // 2}", "split": "holdout",
             "annotation_method": "separately_authored_expected_fields"} for i, (q, g) in enumerate(cases)]


def seeds():
    rows = [r for r in v2_seeds() if r["split"] != "holdout"]
    for r in heldout():
        rows.append(dict(r, split="regression", annotation_method="previously_examined_v2_holdout"))
    dates = [("2023-02-01", "2023-07-31"), ("2024-04-02", "2024-10-18"), ("2025-03-05", "2025-11-14")]
    for family in range(8):
        split = "train" if family < 6 else "valid" if family == 6 else "test"
        for asset in ["宁德时代", "中证500", "510300"]:
            for start, end in dates:
                for suffix in OUTPUTS:
                    query = DATE_PATTERNS[family].format(asset=asset, start=start, end=end) + suffix
                    # Select the exact span from the first date through the second date.
                    evidence = query[query.index(start):query.index(end) + len(end)]
                    rows.append({"query": query, "gold": gold([asset], "technical",
                                 time_range(evidence, "date_range", start=start, end=end),
                                 suffix.rstrip("。") if suffix in OUTPUTS[1:3] else None),
                                 "intent": "date_boundary", "family": f"v3-dates-{family}",
                                 "split": split, "pair_group": f"v3-dates-{family}-{asset}"})
        for scope in ["中证500成分股", "证券板块", "科创板"]:
            for t in [None, time_range("近40个交易日", "trading_day", 40),
                      time_range("2025-03-05至2025-11-14", "date_range", start="2025-03-05", end="2025-11-14")]:
                for suffix in OUTPUTS:
                    query = SCOPE_PATTERNS[family].format(scope=scope, time=f"时间限定{t['label']}。" if t else "") + suffix
                    rows.append({"query": query, "gold": gold([], "comparison", t,
                                 suffix.rstrip("。") if suffix in OUTPUTS[1:3] else None, scope),
                                 "intent": "constituent_selection", "family": f"v3-scopes-{family}",
                                 "split": split, "pair_group": f"v3-scopes-{family}-{scope}"})
    return rows + new_holdout()
