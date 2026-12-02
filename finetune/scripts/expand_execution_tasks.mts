/** Reproducible authored training expansion. Does not modify frozen evaluation tasks. */
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {makeTasks,families} from './execution_tasks_v2.mts';
const [output,countArg='16']=process.argv.slice(2);
const count=Number(countArg);
if(!output||!Number.isInteger(count)||count<1||count>64)throw new Error('OUTPUT VARIANTS_PER_FAMILY (1..64)');
let draw=0;
const pick=(values:any[])=>{const n=createHash('sha256').update(`20261203:${draw++}`).digest().readUInt32BE(0);return values[n%values.length];};
const tasks:any[]=[];
for(let variant=0;variant<count;variant++)for(const family of families){
  const index=tasks.length;
  const selector=pick(['.valuation-grid','.earnings-cards','.screening-results','.risk-overview','.factor-panel','.allocation-list','.comparison-grid','.liquidity-panel']);
  const symbol=pick(['ResearchDashboard','ScreeningOverview','FactorReport','RiskDashboard','ComparisonPage','AllocationView','LiquidityReport']);
  const label=pick(['盈利与估值','股票池观察','风险分布','流动性比较','因子表现','资产配置','财务质量','行业比较']);
  const title=`${label} · ${pick(['复核摘要','研究详情','筛选结果','观察报告','指标概览'])}`;
  const gap=pick([10,14,18,22,26,30]),radius=pick([3,5,7,9,11,13]);
  const breakpoint=pick([601,641,769,901,1025]);
  const baseGap=pick([4,6,8]),baseRadius=pick([2,4]),mobileGap=pick([2,3,4]);
  const layout=pick(['grid','flex']);
  const css=`body { margin: 0; }\n${selector} { display: ${layout}; gap: ${baseGap}px; border-radius: ${baseRadius}px; }\n.risk-notice { font-size: 13px; padding: 8px; }\n.summary-note { line-height: 1.6; }\n@media (max-width: ${breakpoint-1}px) {\n  ${selector} { gap: ${mobileGap}px; }\n}\n`;
  const financialBodies=[
    `<section className="${selector.slice(1)}"><article><strong>样本甲</strong><span>12.34</span></article><article><strong>样本乙</strong><span>56.78</span></article></section>`,
    `<div className="${selector.slice(1)}"><table><thead><tr><th>标的</th><th>指标</th></tr></thead><tbody><tr><td>样本甲</td><td>12.34</td></tr><tr><td>样本乙</td><td>56.78</td></tr></tbody></table></div>`,
    `<section className="${selector.slice(1)}"><dl><dt>样本甲</dt><dd>12.34</dd></dl><dl><dt>样本乙</dt><dd>56.78</dd></dl></section>`,
    `<section className="${selector.slice(1)}"><ul><li>样本甲：12.34</li><li>样本乙：56.78</li></ul><aside className="summary-note">冻结排序，不调整研究结论</aside></section>`];
  const body=pick(financialBodies);
  const render=(heading:string)=>`export default async function ${symbol}() {\n  return <main><header><h1>${heading}</h1></header>${body}<footer><p className="risk-notice">{riskNotice}</p></footer></main>;\n}`;
  const page=`const riskNotice = "合成示例，数据不代表真实行情";\nconst reportVersion = "fixture-v2-expanded";\n\n${render('冻结研究摘要')}\n`;
  const styleOnly=!['multi_file','export_identity'].includes(family);
  const edits:any[]=[];
  if(!styleOnly)edits.push({path:'app/page.tsx',kind:'typescript_symbol',symbol,replacement:render(title)});
  if(family!=='export_identity')edits.push({path:'app/globals.css',kind:'css_append',replacement:`@media (min-width: ${breakpoint}px) { ${selector} { gap: ${gap}px; border-radius: ${radius}px; } }`});
  const style=pick([
    `仅在视口宽度至少${breakpoint}px时，将${selector}内部子项间距（gap）设为${gap}px，圆角（border-radius）设为${radius}px。窄于${breakpoint}px时保持原有效果。`,
    `调整${selector}：桌面阈值为${breakpoint}px，达到该宽度才应用gap:${gap}px和border-radius:${radius}px；小屏不受影响。`,
    `请为${selector}追加一个限定宽度的覆盖：${breakpoint}px及以上使用${gap}px的gap与${radius}px的border-radius；其他宽度沿用原样式。`,
    `卡片${selector}的大屏布局需更新，宽度>=${breakpoint}px时内部gap改成${gap}px、border-radius改成${radius}px，原移动端布局不能改变。`
  ]);
  const heading=pick([`主标题改为“${title}”。`,`请把主标题替换成“${title}”。`,`标题使用“${title}”，保留原展示结构。`]);
  const user=pick(['请维护这个金融研究页面。','对现有研究报告做以下定制。','帮我更新研究面板的展示。'])+
    (!styleOnly?heading:'')+(family!=='export_identity'?style:'')+
    '\n现有文件为app/page.tsx与app/globals.css。样式只在末尾追加，原有规则、风险提示及其余选择器保持不变。保留默认导出、async、财务数值、冻结排序和其余源码。使用工具完成后提交候选，不宣称平台已验收。';
  tasks.push({id:`v2x-train-${family}-${variant}`,split:'train',family,variant,selector,symbol,title,gap,radius,
    breakpoint,user,files:{'app/page.tsx':page,'app/globals.css':css},edits,
    fault:['selector_ambiguity','export_identity','stale_read','selector_missing'].includes(family)?family:null,
    description:'Authored synthetic training expansion; not production user telemetry',
    annotation:{labeler:'deterministic_expert',reason:family==='export_identity'?'Preserve declaration identity and frozen financial content.':'Use a bounded desktop media override without changing narrow-screen or unrelated styles.',
      dimensions:{pageStructure:financialBodies.indexOf(body),breakpoint,layout,initialGap:baseGap,initialRadius:baseRadius,mobileGap},index}});
}
const originals=makeTasks();
const evaluation=originals.filter(t=>t.split!=='train');
const exactInput=(t:any)=>JSON.stringify([t.user,t.files]);
const evalInputs=new Set(evaluation.map(exactInput));
if(tasks.some(t=>evalInputs.has(exactInput(t))))throw new Error('Evaluation input overlap');
await fs.writeFile(output,JSON.stringify(tasks,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({newTrainingTasks:tasks.length,perFamily:count,
  distinctInputs:new Set(tasks.map(exactInput)).size,
  frozenEvaluationManifestSha256:createHash('sha256').update(JSON.stringify(evaluation)).digest('hex'),seed:20261203}));
