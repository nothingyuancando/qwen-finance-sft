/** Authored fixture curriculum. Holdout task combinations are never exported to SFT. */
export const families = ['scoped_style','multi_file','selector_ambiguity','export_identity','stale_read','selector_missing'];
export function makeTasks() {
  const tasks:any[]=[];
  const splits=[['train',4],['valid',1],['dev',1],['holdout',2]] as const;
  for(const [split,n] of splits)for(let variant=0;variant<n;variant++)for(const family of families){
    const offset={train:0,valid:10,dev:20,holdout:30}[split]+variant;
    const selector=['.valuation-card','.earnings-panel','.research-summary','.ranking-card'][offset%4];
    const symbol=['DashboardPage','ResearchPage','SelectionPage','OverviewPage'][offset%4];
    const label=['估值对比','盈利质量','股票池筛选','风险概览'][offset%4];
    const title=`${label} · ${split==='holdout'?'复核视图':'研究面板'} ${offset+1}`;
    const gap=12+offset%7*2, radius=6+offset%5*2;
    const initialTitle='冻结研究摘要';
    const css=`body { margin: 0; }\n${selector} { display: grid; gap: 8px; border-radius: 4px; }\n.risk-notice { font-size: 13px; padding: 8px; }\n@media (max-width: 600px) {\n  ${selector} { gap: 4px; }\n}\n`;
    const render=(heading:string)=>`export default async function ${symbol}() {\n  return <main><h1>${heading}</h1><p className="risk-notice">{riskNotice}</p><section className="${selector.slice(1)}"><span>样本甲：12.34</span><span>样本乙：56.78</span></section></main>;\n}`;
    const page=`const riskNotice = "合成示例，数据不代表真实行情";\n\n${render(initialTitle)}\n`;
    const styleOnly=['scoped_style','selector_ambiguity','selector_missing','stale_read'].includes(family);
    const cssReplacement=`@media (min-width: 601px) { ${selector} { gap: ${gap}px; border-radius: ${radius}px; } }`;
    const edits:any[]=[];
    if(!styleOnly)edits.push({path:'app/page.tsx',kind:'typescript_symbol',symbol,replacement:render(title)});
    if(family!=='export_identity')edits.push({path:'app/globals.css',kind:'css_append',replacement:cssReplacement});
    const styleRequest=`仅调整桌面端（宽度至少601px）的${selector}研究卡片：内部子项间距（CSS gap）${gap}px、圆角（border-radius）${radius}px。在样式末尾追加局部覆盖，原有规则、移动端实际样式和风险提示样式保持不变。`;
    const wording=split==='holdout'
      ? `请完成研究页面的复核修改：${!styleOnly?`主标题替换为“${title}”，异步默认导出及财务展示保持原样。`:''}${family!=='export_identity'?styleRequest:''}`
      : `修改现有研究页面。${!styleOnly?`把主标题改成“${title}”，保留函数${symbol}的async与export default签名。`:''}${family!=='export_identity'?styleRequest:''}`;
    const user=wording+'\n已有文件是app/page.tsx和app/globals.css。只允许改变上述要求，金融数值、风险文案、数据文件、其余源码必须保留。使用可用工具完成修改并提交候选，禁止宣称平台验收完成。';
    tasks.push({id:`v2-${split}-${family}-${variant}`,split,family,variant,selector,symbol,title,gap,radius,
      user,files:{'app/page.tsx':page,'app/globals.css':css},edits,
      fault:['selector_ambiguity','export_identity','stale_read','selector_missing'].includes(family)?family:null,
      description:'Synthetic business UI task, not user telemetry or live market research'});
  }
  return tasks;
}
