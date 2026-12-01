"""Counterfactual training families and separately authored parser holdout.

Holdout is authored independently of the template expansion, not by a separate
annotator. Do not tune on its predictions after reporting final performance.
"""

PREFIXES = ["帮我研究一下：", "这次我关注的是", "麻烦处理这个研究需求：",
            "准备一项研究，内容是", "我现在要看的内容是", "研究任务如下："]
TOPICS = {
    "comprehensive": "{asset}的整体经营和市场表现",
    "technical": "{asset}的K线形态、量能和技术趋势",
    "fundamental": "{asset}的财务报表、营收以及净利润变化",
    "events": "{asset}的公告与分红事件",
    "comparison": "{pair}的横向表现对比",
    "strategy": "适用于{asset}的双均线信号规则设计",
    "backtest": "{asset}双均线交易规则的历史回测",
    "portfolio_risk": "持仓为{pair}的组合相关性与集中度风险",
}
SUFFIXES = ["", "不用生成看板。", "不做可视化。", "需要生成可视化看板。"]


def time_range(text, unit, value=None, start=None, end=None):
    return {"label": text, "value": value, "unit": unit, "evidence": text,
            "startDate": start, "endDate": end, "asOf": None}


def gold(targets, focus, time=None, answer=None, scope=None):
    return {"targetCandidates": targets, "timeRange": time, "analysisFocusId": focus,
            "outputIntent": "answer" if answer else "dashboard", "answerOnlyEvidence": answer,
            "broadUniverse": scope is not None, "broadUniverseEvidence": scope, "confidence": 0.9}


def heldout():
    # Explicit expectations, no template/slot expansion. These queries never feed seeds' training loop.
    cases = [
        ("别扩成整个市场，我只看沪深300这个指数的量价走势。", gold(["沪深300"], "technical")),
        ("沪深300成分股里挑近10个交易日成交额最高的五家，横着比一比。", gold([], "comparison", time_range("近10个交易日", "trading_day", 10), scope="沪深300成分股")),
        ("中证500指数本身的波动情况，给我看板。", gold(["中证500"], "technical")),
        ("在中证500成分股中选成交最活跃的三只作比较，不用生成看板。", gold([], "comparison", answer="不用生成看板", scope="中证500成分股")),
        ("招商银行的盈利能力怎样？不做可视化。", gold(["招商银行"], "fundamental", answer="不做可视化")),
        ("银行板块按净利润排序，挑前三只对比。", gold([], "comparison", scope="银行板块")),
        ("回测510300的均线交叉策略，区间限定2024-03-01到2024-09-30。", gold(["510300"], "backtest", time_range("2024-03-01到2024-09-30", "date_range", start="2024-03-01", end="2024-09-30"))),
        ("回测510300的均线交叉策略。", gold(["510300"], "backtest")),
        ("600036和601166放一张图里，比较近45个交易日的趋势。", gold(["600036", "601166"], "comparison", time_range("近45个交易日", "trading_day", 45))),
        ("600036的净利润变化，并不需要和别家比。", gold(["600036"], "fundamental")),
        ("中国神华2023-01-01到2023-12-31的分红公告梳理一下。", gold(["中国神华"], "events", time_range("2023-01-01到2023-12-31", "date_range", start="2023-01-01", end="2023-12-31"))),
        ("中国神华的分红公告梳理一下。", gold(["中国神华"], "events")),
        ("我想制定中证红利的动量信号规则，先不做历史检验。", gold(["中证红利"], "strategy")),
        ("中证红利的动量信号已经定义好了，请回测过去3年的结果。", gold(["中证红利"], "backtest", time_range("过去3年", "year", 3))),
        ("我的仓位是伊利股份和海天味业，看看近90天的组合相关性风险。", gold(["伊利股份", "海天味业"], "portfolio_risk", time_range("近90天", "day", 90))),
        ("伊利股份和海天味业各自表现如何，做个横向比较。", gold(["伊利股份", "海天味业"], "comparison")),
        ("顺丰控股最近三个报告期营收有没有变化？不用生成看板。", gold(["顺丰控股"], "fundamental", time_range("最近三个报告期", "reporting_period", 3), answer="不用生成看板")),
        ("顺丰控股营收有没有变化？需要看板。", gold(["顺丰控股"], "fundamental")),
        ("A股范围里把近2个月换手最高的五只股票列出来对比。", gold([], "comparison", time_range("近2个月", "month", 2), scope="A股")),
        ("这次只分析创业板指的K线，不是筛选个股。", gold(["创业板指"], "technical")),
        ("创业板里找成交额前五的股票作比较。", gold([], "comparison", scope="创业板")),
        ("把三一重工的整体情况给我讲清楚，不做可视化。", gold(["三一重工"], "comprehensive", answer="不做可视化")),
        ("帮我看一下上证50ETF近8周的量价走势。", gold(["上证50ETF"], "technical", time_range("近8周", "week", 8))),
        ("上证50ETF的量价走势，做成看板。", gold(["上证50ETF"], "technical")),
    ]
    return [{"query": q, "gold": g, "intent": "universe" if g["broadUniverse"] else g["analysisFocusId"],
             "family": f"authored-holdout-{i // 2}", "pair_group": f"authored-holdout-{i // 2}",
             "split": "holdout", "annotation_method": "separately_authored_expected_fields"}
            for i, (q, g) in enumerate(cases)]


def seeds():
    rows = []
    market_times = [None, time_range("近20个交易日", "trading_day", 20),
                    time_range("近6个月", "month", 6),
                    time_range("2024-01-01到2024-12-31", "date_range", start="2024-01-01", end="2024-12-31")]
    financial_times = [None, time_range("最近三个报告期", "reporting_period", 3),
                       time_range("过去两年", "year", 2), market_times[-1]]
    for family, prefix in enumerate(PREFIXES):
        split = "train" if family < 4 else "valid" if family == 4 else "test"
        for intent, topic in TOPICS.items():
            instruments = ["美的集团", "招商银行"]
            if intent in {"technical", "strategy", "backtest"}:
                instruments = ["沪深300", "沪深300ETF"]
            for index, asset in enumerate(instruments):
                pairs = [["美的集团", "格力电器"], ["招商银行", "兴业银行"]][index]
                targets = pairs if intent in {"comparison", "portfolio_risk"} else [asset]
                times = financial_times if intent == "fundamental" else market_times
                for ti, t in enumerate(times):
                    for suffix in SUFFIXES:
                        answer = suffix.rstrip("。") if suffix in SUFFIXES[1:3] else None
                        query = prefix + topic.format(asset=asset, pair="和".join(pairs))
                        query += (f"，研究范围限定为{t['label']}。" if t else "。") + suffix
                        rows.append({"query": query, "gold": gold(targets, intent, t, answer),
                                     "intent": intent, "family": f"{intent}-v2-{family}", "split": split,
                                     "pair_group": f"{intent}-{family}-{index}"})
        # The universe/instrument distinction shares family and stays in one split.
        for index, (scope, target) in enumerate([("银行板块", "招商银行"), ("沪深300成分股", "沪深300")]):
            for t in market_times:
                for suffix in SUFFIXES:
                    answer = suffix.rstrip("。") if suffix in SUFFIXES[1:3] else None
                    for is_scope in [False, True]:
                        topic = f"{scope}中成交额排名前五的股票之间的对比" if is_scope else f"{target}自身的量价趋势"
                        query = prefix + topic + (f"，研究范围限定为{t['label']}。" if t else "。") + suffix
                        rows.append({"query": query, "gold": gold([] if is_scope else [target],
                                     "comparison" if is_scope else "technical", t, answer,
                                     scope if is_scope else None), "intent": "scope_contrast",
                                     "family": f"scope-v2-{family}", "split": split,
                                     "pair_group": f"scope-{family}-{index}"})
    return rows + heldout()
