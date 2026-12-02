"""Author review candidates with API provenance. Never emit train/valid/test splits."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import jsonschema
from quantpilot_business_v2 import gold, time_range

ROOT = Path(__file__).resolve().parents[2]


def candidates():
    rows = []

    def add(group, q, targets=None, focus="comprehensive", t=None, answer=None, scope=None,
            note="", sources=(), disposition="parser_candidate"):
        rows.append({"id": f"QP-R{len(rows)+1:03d}", "group": group, "query": q,
                     "reference_time": "2026-12-02T10:00:00+08:00",
                     "proposed_semantics": gold(targets or [], focus, t, answer, scope)
                     if disposition != "context_required" else None,
                     "disposition": disposition, "rationale": note or {
                         "证券身份": "按原文保留证券名/代码；API仅验证候选身份，不能让模型猜代码。",
                         "范围与标的": "区分具体研究对象、比较对象与股票池范围。",
                         "时间": "核对显式时间、单位和日期边界；无明确时间时不补造。",
                         "输出与否定": "核对任务方向与否定作用范围；界面布局要求不等于拒绝看板。",
                     }.get(group, "需要人工确认业务含义。"),
                     "source_queries": list(sources), "review": {"decision": "pending", "notes": ""},
                     "origin": "Authored synthetic request; APIs supply identity/ambiguity evidence, not user logs"})

    add("证券身份", "茅台最近的经营和市场表现帮我综合看看。", ["茅台"],
        note="保留原文简称；接口支持600519，模型不自行改写代码。", sources=["茅台"])
    add("证券身份", "600519的净利润和现金流怎么样？", ["600519"], "fundamental", sources=["600519"])
    add("证券身份", "600519茅台是一只股票，别当成两只，研究它的基本面。", ["600519", "茅台"], "fundamental",
        note="解析器保留两个原文候选；下游resolver负责合并，不能按候选数判成双标的。", sources=["600519", "茅台"])
    add("证券身份", "平安最近怎么样？", ["平安"], note="API至少返回平安银行、平安电工、中国平安；下游应检查歧义，不能默认某一只。", sources=["平安"], disposition="ambiguity_review")
    add("证券身份", "平安银行的盈利情况，别混成中国平安。", ["平安银行"], "fundamental",
        note="否定提及的证券不应成为研究对象；需要人工确认这一困难标签。", sources=["平安银行", "中国平安"], disposition="semantic_review")
    add("证券身份", "比亚迪的基本面，限定A股。", ["比亚迪"], "fundamental",
        note="API有A/H/ADR；当前语义Schema无market字段，A股条件由原文和下游保留。", sources=["比亚迪"])
    add("证券身份", "中国平安A股和港股的走势放一起比较。", ["中国平安"], "comparison",
        note="一个原文名称意图指向两个市场；当前Schema不能明确表达两个市场，先审核合同能力，不直接训练。", sources=["中国平安"], disposition="contract_gap")
    add("证券身份", "510300和沪深300ETF说的是同一个产品，看看它的K线。", ["510300", "沪深300ETF"], "technical",
        note="接口名称有供应商差异，代码相同；下游合并。", sources=["510300", "沪深300ETF"])
    add("证券身份", "上证50ETF最近走势如何？", ["上证50ETF"], "technical",
        note="接口返回多个发行人产品；不能把这个简称固定映射为510050或其他单一代码。", sources=["上证50ETF"], disposition="ambiguity_review")
    add("证券身份", "我看的是中证500指数本身，不是增强基金，分析技术趋势。", ["中证500指数"], "technical",
        note="该搜索词实际返回指数增强基金；要审核原文span和resolver规范化。现有离线别名表并不证明线上可解析。", sources=["中证500指数", "中证500"], disposition="resolver_review")

    add("范围与标的", "沪深300本身的量价趋势，给我看板。", ["沪深300"], "technical", sources=["沪深300"])
    add("范围与标的", "沪深300成分股里面选成交额前五的股票，做个横向比较。", [], "comparison", scope="沪深300成分股",
        note="范围不是父指数标的；API股票池目录不可用，成员可执行性待确认；排序和数量不在当前语义Schema。", sources=["沪深300"])
    add("范围与标的", "比较沪深300指数和沪深300ETF的走势。", ["沪深300", "沪深300ETF"], "comparison", sources=["沪深300", "沪深300ETF"])
    add("范围与标的", "中证500成分股按换手率挑前三只比较，不用生成看板。", [], "comparison", answer="不用生成看板", scope="中证500成分股",
        note="不能提取父指数；股票池成员与排序执行能力待检查。", sources=["中证500"])
    add("范围与标的", "宁德时代和比亚迪的财务质量有什么区别？", ["宁德时代", "比亚迪"], "comparison", sources=["宁德时代", "比亚迪"])
    add("范围与标的", "宁德时代的利润率变化，和它自己以前比。", ["宁德时代"], "fundamental",
        note="单公司指标变化仍是基本面；以前没有给出可执行日期。", sources=["宁德时代"])
    add("范围与标的", "银行板块里筛选现金流较好的五只股票进行比较。", [], "comparison", scope="银行板块",
        note="银行现金流的业务意义和筛选能力需要人工审查；不是现成可执行标签。", sources=["招商银行", "兴业银行"], disposition="business_review")
    add("范围与标的", "创业板指的K线，不是创业板个股排名。", ["创业板指"], "technical", sources=["创业板指"])
    add("范围与标的", "科创50成分股成交额前五的股票对比。", [], "comparison", scope="科创50成分股",
        note="指数身份API可查，但股票池成员API本次不可用。", sources=["科创50"])
    add("范围与标的", "有哪些股票值得关注？", [], "comparison",
        note="无明确范围、数量或筛选条件，broadUniverse=false，下游应澄清，不能擅自全市场选股。", disposition="clarification_review")

    add("时间", "回测510300，从2024-03-01到2024-09-30。", ["510300"], "backtest",
        time_range("2024-03-01到2024-09-30", "date_range", start="2024-03-01", end="2024-09-30"), sources=["510300"])
    add("时间", "回测510300的历史表现。", ["510300"], "backtest",
        note="历史不是明确时间范围，timeRange=null；下游默认窗口另行处理。", sources=["510300"])
    add("时间", "中国神华2025年7月1日至2025年9月30日有哪些分红公告？", ["中国神华"], "events",
        time_range("2025年7月1日至2025年9月30日", "date_range", start="2025-07-01", end="2025-09-30"), sources=["中国神华"])
    add("时间", "中国神华的分红公告帮我整理下。", ["中国神华"], "events", sources=["中国神华"])
    add("时间", "顺丰控股去年下半年的营收和净利润情况。", ["顺丰控股"], "fundamental",
        time_range("去年下半年", "date_range", start="2025-07-01", end="2025-12-31"),
        note="相对固定参考时间2026-12-02解释；不要使用模型训练年份。", sources=["顺丰控股"])
    add("时间", "顺丰控股最近两个报告期的营收变化。", ["顺丰控股"], "fundamental",
        time_range("最近两个报告期", "reporting_period", 2), sources=["顺丰控股"])
    add("时间", "对比招商银行和兴业银行过去30天的走势。", ["招商银行", "兴业银行"], "comparison",
        time_range("过去30天", "day", 30), note="自然日，不得变成30个交易日。", sources=["招商银行", "兴业银行"])
    add("时间", "对比招商银行和兴业银行过去30个交易日的走势。", ["招商银行", "兴业银行"], "comparison",
        time_range("过去30个交易日", "trading_day", 30), note="交易日历本次API503，不构造虚假的交易日起点。", sources=["招商银行", "兴业银行"])
    add("时间", "回测510300从2020-01-01到2025-12-31的表现。", ["510300"], "backtest",
        time_range("2020-01-01到2025-12-31", "date_range", start="2020-01-01", end="2025-12-31"),
        note="字面解析明确，但超过当前历史日线1000自然日上限；不能声称业务可执行。", sources=["510300"], disposition="execution_limit")
    add("时间", "以2025-06-03上午10点为截止时点研究沪深300。", ["沪深300"],
        note="必须补带时区asOf，并检查不能使用当天完整收盘数据。当前提议未填写时间，需人工补标，不可训练。", sources=["沪深300"], disposition="needs_annotation")
    add("时间", "看看茅台最近的技术走势。", ["茅台"], "technical", time_range("最近", "trading_day"),
        note="依当前提示示例保留最近，不擅自编造30/60日；窗口默认值属于平台。", sources=["茅台"])
    add("时间", "沪深300明年6月的实际收盘走势。", ["沪深300"], "technical",
        note="未来真实数据不存在；不是预测标签。时间应显式表达后由平台拒绝，提议未填全，不可训练。", sources=["沪深300"], disposition="needs_annotation")

    add("输出与否定", "茅台基本面怎么样，不要卡片式界面。", ["茅台"], "fundamental",
        note="不要卡片是布局定制，不是不要看板；保持dashboard。", sources=["茅台"])
    add("输出与否定", "茅台基本面怎么样，不要生成看板。", ["茅台"], "fundamental", answer="不要生成看板", sources=["茅台"])
    add("输出与否定", "招商银行的技术走势，取消卡片圆角，但保留看板。", ["招商银行"], "technical", sources=["招商银行"])
    add("输出与否定", "招商银行的技术走势，不做可视化。", ["招商银行"], "technical", answer="不做可视化", sources=["招商银行"])
    add("输出与否定", "研究中证红利的动量规则，先不做历史检验。", ["中证红利"], "strategy", sources=["中证红利"])
    add("输出与否定", "研究中证红利的动量规则，并做回测。", ["中证红利"], "backtest", sources=["中证红利"])
    add("输出与否定", "回测510300的20/60日均线规则，取最近一年数据。", ["510300"], "backtest",
        time_range("最近一年", "year", 1), note="20/60是策略参数，不是研究窗口；当前Schema不单列均线参数。", sources=["510300"])
    add("输出与否定", "我的持仓是平安银行和宁德时代，看看集中度风险。", ["平安银行", "宁德时代"], "portfolio_risk", sources=["平安银行", "宁德时代"])
    add("输出与否定", "平安银行和宁德时代谁表现更好？做横向比较。", ["平安银行", "宁德时代"], "comparison", sources=["平安银行", "宁德时代"])
    add("输出与否定", "中国海油整体怎么样？只回答，不生成看板。", ["中国海油"], answer="不生成看板", sources=["中国海油"])

    for q, note in [
        ("换成平安银行，时间不变。", "缺少前一轮标的、任务和时间；当前解析器输入没有完整对话历史。"),
        ("这两只再加一个宁德时代。", "这两只没有指代对象；不能按空上下文标三个证券。"),
        ("把起始日往前挪一个月。", "没有原日期，不能生成绝对起点。"),
        ("还是刚才的策略，这次不要看板。", "策略和标的依赖上文；可抽取局部意图，但不足以构成完整监督样本。"),
        ("按截图里的持仓做风险分析。", "没有图像或已提取事实，文本解析模型无法知道持仓。"),
        ("沿用昨天的研究，只把截止时间改成今天。", "缺少旧计划且日历/当前时点语义需明确；不制造上下文。"),
    ]:
        add("上下文边界", q, note=note, disposition="context_required")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.sources.read_text())
    source_by_query = {r["params"]["query"]: r for r in manifest["requests"] if "query" in r["params"]}
    schema = json.loads((ROOT / "datasets/contracts/quantpilot-query-rewrite-v2.json").read_text())["tool"]["inputSchema"]
    rows = candidates()
    assert len({r["query"] for r in rows}) == len(rows)
    for r in rows:
        r["source_refs"] = [{"id": source_by_query[q]["id"], "status": source_by_query[q]["status"],
                             "results": source_by_query[q].get("results", [])} for q in r.pop("source_queries")]
        if r["proposed_semantics"]:
            g = r["proposed_semantics"]
            jsonschema.validate(g, schema)
            assert all(t in r["query"] for t in g["targetCandidates"])
            for evidence in [g["answerOnlyEvidence"], g["broadUniverseEvidence"], (g["timeRange"] or {}).get("evidence")]:
                assert evidence is None or evidence in r["query"]
        if r["disposition"] in {"needs_annotation", "contract_gap", "context_required"}:
            r["training_eligible_after_review"] = False
        else:
            r["training_eligible_after_review"] = "requires explicit approval and business validation"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    public_manifest = {"reference_time": "2026-12-02T10:00:00+08:00", "source_manifest_sha256": hashlib.sha256(args.sources.read_bytes()).hexdigest(),
                       "requests": manifest["requests"]}
    (args.output / "sources.json").write_text(json.dumps(public_manifest, ensure_ascii=False, indent=2))
    lines = ["# QuantPilot 业务候选数据审核", "", "全部为待审核候选，不是训练集。接口验证的是身份/歧义素材；问题和提议标签由人工规则编写。", "",
             "先检查证券对象、时间、任务方向，再检查边界场景。只批准你确认合理的样本；部分明确标为不可直接训练。", "",
             "在candidates.jsonl中将review.decision从pending改为approved、needs_changes或rejected，填写review.notes。这里不自动导出训练文件。", "",
             "来源：26次本地GET请求，24次成功。股票池目录与交易日历返回503，不据此声称成员/交易日已验证。注册表available是能力声明，不是每个上游可用性证明。", "",
             "confidence统一0.9只是占位约定，不代表校准概率；不作为本次审核或效果指标。", "",
             "| ID | 类别 | 问题 | 提议标的 / 方向 / 时间 / 输出 / 范围 | 审核重点 | 来源ID |", "|---|---|---|---|---|---|"]
    for r in rows:
        g = r["proposed_semantics"]
        brief = "缺上下文，不提供完整标签" if g is None else f"{','.join(g['targetCandidates']) or '无具体标的'} / {g['analysisFocusId']} / {(g['timeRange'] or {}).get('label','无明确时间')} / {g['outputIntent']} / {g['broadUniverseEvidence'] or '非股票池'}"
        refs = ", ".join(s["id"] for s in r["source_refs"]) or "仅业务合同"
        lines.append(f"| {r['id']} | {r['group']} | {r['query']} | {brief} | {r['disposition']}：{r['rationale']} | {refs} |")
    (args.output / "审核清单.md").write_text("\n".join(lines) + "\n")
    report = {"n": len(rows), "groups": dict(Counter(r["group"] for r in rows)),
              "decisions": dict(Counter(r["review"]["decision"] for r in rows)),
              "dispositions": dict(Counter(r["disposition"] for r in rows)),
              "no_training_export": True}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
