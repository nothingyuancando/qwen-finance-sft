/** Training/validation instances derived from failure classes, never copied benchmark requests. */
import fs from 'node:fs/promises';
import {transferTasks} from './transfer_tasks.mts';
const [output]=process.argv.slice(2);if(!output)throw new Error('OUTPUT');
const originals=transferTasks(),tasks:any[]=[];
const families=[...new Set(originals.map(t=>t.family))];
function transform(value:any,replace:(s:string)=>string):any{
 if(typeof value==='string')return replace(value);
 if(Array.isArray(value))return value.map(v=>transform(v,replace));
 if(value&&typeof value==='object')return Object.fromEntries(Object.entries(value).map(([k,v])=>[k,transform(v,replace)]));
 return value;
}
for(let i=0;i<14;i++)for(const family of families){
 const template=originals.find(t=>t.family===family&&t.variant===i%2);
 const split=i<12?'train':'valid';
 const title=['现金流核对','偿债能力观察','营收质量摘要','经营效率概览'][i%4]+`（批次${i+3}）`;
 const subtitle=['保持原财务口径','先核对全部要求再交付','保留冻结来源及风险信息'][i%3];
 const a=(31.17+i*1.23).toFixed(2),b=(72.38+i*0.91).toFixed(2),cutoff=[640,720,800,960][i%4];
 const table=[['QualityReport',`CashflowReport${i}`],['HoldingsReport',`SolvencyReport${i}`],
 ['QualityHeader',`CashflowHeading${i}`],['HoldingsHeader',`SolvencyHeading${i}`],
 ['.quality-grid',`.cashflow-block-${i}`],['quality-grid',`cashflow-block-${i}`],
 ['.holdings-list',`.solvency-block-${i}`],['holdings-list',`solvency-block-${i}`],
 ['17.25',a],['41.60',b],['23.45',a],['67.89',b],['680',String(cutoff)],['760',String(cutoff)],
 ['财务质量观察',title],['持仓复核摘要',title],['保留数据来源与风险说明',subtitle],['按冻结结果展示持仓',subtitle],
 ['原研究标题',`待核对财务标题${i}`],['原研究副标题',`待核对指标口径${i}`],['原组件标题',`待核对组件标题${i}`],
 ['原组件说明',`待核对来源说明${i}`],['原页面备注',`待核对报告备注${i}`],['复核口径已记录',`财务口径已核对${i}`],
 ['原绑定标题',`待核对常量标题${i}`],['冻结标题',`冻结财务标题${i}`],['transfer-v1','finance-train-v3']];
 const replace=(s:string)=>{
  for(const [from,to]of table)s=s.split(from).join(to);
  s=s.replace(/\bcaption\b/g,`headingText${i}`);
  if(i%3===0)s=s.replaceAll('<ol>','<ul>').replaceAll('</ol>','</ul>');
  if(i%3===1)s=s.replaceAll('<table>','<table className="statement-table">');
  s=s.replaceAll('</header>',`<aside className="source-note">冻结财务来源批次${i+3}</aside></header>`);
  return s;
 };
 const task=transform(template,replace);
 task.id=`exec-v3-${split}-${family}-${i}`;task.split=split;task.variant=i;
 task.financial.source='synthetic-finance-training-v3';task.financial.items[0].value=Number(a);task.financial.items[1].value=Number(b);
 task.user=['请处理现有财务研究页面。','这次需要核对并更新金融报告。','请按以下要求完成页面维护。'][i%3]+task.user;
 if(i%3===2)task.user=task.user.replaceAll('把','将').replaceAll('只优化小屏','仅调整窄屏布局');
 if(i%3===1&&!task.allowReadOnly)task.referencePlan.reverse();
 if(i%3===2&&!task.allowReadOnly)task.requiredReads=[...new Set(task.referencePlan.map((e:any)=>e.path))];
 task.fault=family==='typed_signature'&&i%2===0?'declaration_identity':null;
 task.annotation={source:'authored synthetic finance training',planOrder:['interleaved','reverse','read_all_then_write'][i%3],
  scope:'Independent train/validation instances; old transfer16 is now development regression, not new acceptance.',declarationFault:!!task.fault};
 tasks.push(task);
}
for(let i=0;i<10;i++){
 const variant=i<8?i:i+4;
 const parent=tasks.find(t=>t.family==='already_satisfied'&&t.variant===variant);
 const task=structuredClone(parent);task.family='conditional_repair';task.id=`exec-v3-${task.split}-conditional_repair-${variant}`;
 const expected=task.expectedFiles['app/page.tsx'];
 const currentHeading=expected.match(/<h1>(.*?)<\/h1>/)?.[1];if(!currentHeading)throw new Error('Heading binding changed');
 task.files['app/page.tsx']=expected.replace(currentHeading,`待核对条件标题${variant}`);
 const replacement=expected.slice(expected.indexOf('export default async function')).trim();
 const symbol=replacement.match(/function\s+(\w+)/)?.[1];
 task.referencePlan=[{path:'app/page.tsx',kind:'typescript_symbol',symbol,replacement}];
 task.allowReadOnly=false;task.readAnchors={'app/page.tsx':'export','app/globals.css':'.'};
 task.annotation={...task.annotation,pairedDecision:'Same request as an already-satisfied instance, but observed source needs repair. First read action must agree.'};
 tasks.push(task);
}
for(const task of tasks)if(['already_satisfied','conditional_repair'].includes(task.family)){
 task.user+='\n补充规则：先读文件判断；若当前内容未达到上述目标，就只修复未满足的项目；若已经全部满足，就不编辑。两种情况都需要提交候选。';
}
const forbidden=new Set(originals.map(t=>JSON.stringify([t.user,t.files])));
if(tasks.some(t=>forbidden.has(JSON.stringify([t.user,t.files]))))throw new Error('Benchmark instance copied');
await fs.writeFile(output,JSON.stringify(tasks,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({train:tasks.filter(t=>t.split==='train').length,valid:tasks.filter(t=>t.split==='valid').length,exactBenchmarkOverlap:0}));
