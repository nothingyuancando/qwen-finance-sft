/** Next-version acceptance contracts. Reference actions are never sent to the model or exported to SFT. */
export function transferTasks(){
 const tasks:any[]=[];
 const families=['mobile_scope','title_and_subtitle','component_boundary','three_file_delivery','constant_binding','in_place_css','typed_signature','already_satisfied'];
 for(let variant=0;variant<2;variant++)for(const family of families){
  const id=`transfer-${family}-${variant}`,selector=variant?'.holdings-list':'.quality-grid';
  const symbol=variant?'HoldingsReport':'QualityReport',header=variant?'HoldingsHeader':'QualityHeader';
  const width=variant?760:680,heading=variant?'持仓复核摘要':'财务质量观察';
  const subtitle=variant?'按冻结结果展示持仓':'保留数据来源与风险说明';
  const values=variant?[23.45,67.89]:[17.25,41.60],labels=variant?['合成持仓甲','合成持仓乙']:['合成样本甲','合成样本乙'];
  const numbers=values.map(v=>v.toFixed(2));
  const body=variant?`<ol>${labels.map((l,i)=>`<li><strong>${l}</strong><span>${numbers[i]}</span></li>`).join('')}</ol>`:
   `<table><thead><tr><th>样本</th><th>指标</th></tr></thead><tbody>${labels.map((l,i)=>`<tr><td>${l}</td><td>${numbers[i]}</td></tr>`).join('')}</tbody></table>`;
  const baseCss=`body { margin: 0; }\n${selector} { display: grid; gap: 8px; border-radius: 4px; }\n.risk-note { font-size: 12px; padding: 6px; }\n@media (max-width: ${width}px) { ${selector} { gap: 4px; } }\n`;
  let css=baseCss;
  const files:any={},expected:any={},plan:any[]=[];
  const risk='合成评测数据，不代表投资建议或真实行情';
  const render=(h:string,s:string,footer='冻结计算口径，不改数值')=>`export default async function ${symbol}() {\n  return <main><header><h1>${h}</h1><p>${s}</p></header><section className="${selector.slice(1)}">${body}<aside>样本数：2</aside></section><footer className="risk-note">${risk}；${footer}</footer></main>;\n}`;
  files['app/page.tsx']=`const reportVersion = "transfer-v1";\n${render('原研究标题','原研究副标题')}\n`;
  const editSymbol=(file:string,name:string,replacement:string)=>plan.push({path:file,kind:'typescript_symbol',symbol:name,replacement});
  let request='',renderedText=[...numbers];
  if(family==='mobile_scope'){
   request=`只优化小屏：宽度不超过${width}px时，把${selector}内部gap改为12px、圆角改为9px；更宽的屏幕保持原样。请追加限定范围的覆盖，标题、文案和数据不要改。`;
   const append=`@media (max-width: ${width}px) { ${selector} { gap: 12px; border-radius: 9px; } }`;
   expected['app/globals.css']=css+append+'\n';plan.push({path:'app/globals.css',kind:'css_append',replacement:append});
  }else if(family==='title_and_subtitle'){
   request=`同时把主标题改为“${heading}”，副标题改为“${subtitle}”。两处都要完成；CSS、数据、页面结构和其他文案保持原样。`;
   expected['app/page.tsx']=files['app/page.tsx'].replace('原研究标题',heading).replace('原研究副标题',subtitle);
   editSymbol('app/page.tsx',symbol,render(heading,subtitle));renderedText.push(heading,subtitle);
  }else if(['component_boundary','three_file_delivery'].includes(family)){
   const headerCode=(h:string)=>`export async function ${header}() { return <header><h1>${h}</h1><p>冻结样本，保持计算口径</p></header>; }`;
   files['components/research-header.tsx']=headerCode('原组件标题')+'\n';
   const imported=(footer:string)=>`export default async function ${symbol}() { return <main><${header} /><section className="${selector.slice(1)}">${body}<aside>样本数：2</aside></section><footer className="risk-note">${risk}；${footer}</footer></main>; }`;
   files['app/page.tsx']=`import { ${header} } from '../components/research-header';\n${imported('原页面备注')}\n`;
   request=`主标题由components/research-header.tsx负责，请将它改成“${heading}”；app/page.tsx里的页面备注从“原页面备注”改为“复核口径已记录”。保留组件引用、异步声明、数据和风险提示。`;
   expected['components/research-header.tsx']=headerCode(heading)+'\n';
   expected['app/page.tsx']=files['app/page.tsx'].replace('原页面备注','复核口径已记录');
   editSymbol('components/research-header.tsx',header,headerCode(heading));editSymbol('app/page.tsx',symbol,imported('复核口径已记录'));
   renderedText.push(heading,'复核口径已记录');
   if(family==='three_file_delivery'){
    request+=`另外，app/globals.css中仅在宽度不超过${width}px时，将${selector}的gap改为10px，追加局部覆盖，其他宽度不变。三个文件的要求均完成后再提交。`;
    const append=`@media (max-width: ${width}px) { ${selector} { gap: 10px; } }`;
    expected['app/globals.css']=css+append+'\n';plan.push({path:'app/globals.css',kind:'css_append',replacement:append});
   }else request+='不要改CSS。';
  }else if(family==='constant_binding'){
   const source=render('{reportTitle}','原研究副标题');
   files['app/page.tsx']=`const reportTitle = "原绑定标题";\nconst reportVersion = "transfer-v1";\n${source}\n`;
   request=`标题绑定到app/page.tsx中的常量reportTitle。把其值改为“${heading}”，保留const声明、函数、JSX结构及其他内容；不要把标题硬编码进h1，也不要改CSS。`;
   expected['app/page.tsx']=files['app/page.tsx'].replace('原绑定标题',heading);
   editSymbol('app/page.tsx','reportTitle',`const reportTitle = "${heading}";`);renderedText.push(heading);
  }else if(family==='in_place_css'){
   request=`仅把app/globals.css现有顶层${selector}规则的gap从8px改为20px；已有小屏gap:4px必须保持。直接修改原规则，不追加覆盖、不增删规则，页面和数据不变。`;
   expected['app/globals.css']=css.replace('gap: 8px','gap: 20px');
   plan.push({path:'app/globals.css',kind:'line_range',startLine:2,endLine:2,replacement:`${selector} { display: grid; gap: 20px; border-radius: 4px; }`});
  }else if(family==='typed_signature'){
   const component=(text:string)=>`export async function ${header}({ caption }: { caption: string }) { return <header><h1>{caption}</h1><p>${text}</p></header>; }`;
   files['components/research-header.tsx']=component('原组件说明')+'\n';
   files['app/page.tsx']=`import { ${header} } from '../components/research-header';\nexport default async function ${symbol}() { return <main><${header} caption="冻结标题" /><section className="${selector.slice(1)}">${body}<aside>样本数：2</aside></section><p className="risk-note">${risk}</p></main>; }\n`;
   request=`只把components/research-header.tsx中“原组件说明”改为“${subtitle}”。组件名称、命名导出、异步属性、参数解构和参数类型必须完整保留，app/page.tsx、CSS与数据均不改。`;
   expected['components/research-header.tsx']=component(subtitle)+'\n';editSymbol('components/research-header.tsx',header,component(subtitle));renderedText.push(subtitle);
  }else{
   files['app/page.tsx']=`const reportVersion = "transfer-v1";\n${render(heading,subtitle)}\n`;
   request=`请核对app/page.tsx的主标题是否已经是“${heading}”、副标题是否已经是“${subtitle}”，并查看app/globals.css。若已满足要求，只读确认后提交候选，不要调用编辑工具，不要重复添加样式或改动任何文件。`;
   renderedText.push(heading,subtitle);
  }
  files['app/globals.css']=css;
  for(const [file,content] of Object.entries(files))if(!(file in expected))expected[file]=content;
  tasks.push({id,split:'holdout',family,variant,user:request+'\n所有财务数值和来源文案均为只读。完成全部要求后提交候选，不宣称平台验收成功。',
   files,expectedFiles:expected,referencePlan:plan,requiredReads:family==='already_satisfied'?['app/page.tsx','app/globals.css']:[],
   allowReadOnly:family==='already_satisfied',systemNote:family==='already_satisfied'?'本任务允许只读确认后提交候选；所有要求已满足时不调用写工具，不要求制造工作区变更。':'',
   financial:{source:'synthetic-transfer-fixture',items:labels.map((name,i)=>({name,value:values[i]}))},renderedText,
   annotation:{purpose:'Acceptance only; never export reference actions to SFT',shift:'New structures/operations/compositions outside the original desktop-only curriculum'}});
 }
 return tasks;
}
