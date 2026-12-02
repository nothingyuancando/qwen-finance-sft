/** Isolated execution episodes using production PI engine and real typed tools.
 * cwd must be QuantPilot (tsx/tsconfig). No production DB, projects or model config writes.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';

const [qp, outputArg, mode='teacher', limitArg='12'] = process.argv.slice(2);
if (!qp || !outputArg || !['teacher','base','adapter'].includes(mode)) throw new Error('Need QUANTPILOT OUTPUT MODE [LIMIT]');
const output=path.resolve(outputArg);
await fs.mkdir(output,{recursive:false});
const require=createRequire(path.join(qp,'package.json'));
const ts=require('typescript');
const postcss=require('postcss');
async function load(relative:string) {const m=await import(pathToFileURL(path.join(qp,relative)).href);return m.default??m;}
const {PiAgentRunEngine}=await load('src/lib/agent/pi/run-engine.ts');
const {createApplyDashboardSpecTool}=await load('src/lib/domains/finance/agent-tools/dashboard-spec.ts');
const {createSemanticEditTool}=await load('src/lib/agent/tools/semantic-edit.ts');
const {createSubmitResultTool}=await load('src/lib/agent/tools/submit-result.ts');
const {createQueryTextFileTool}=await load('src/lib/agent/tools/structured-read.ts');
const {buildQuantPilotSystemPrompt}=await load('src/lib/services/pi-agent-prompts.ts');
const {OpenAICompatibleProvider}=await load('src/lib/agent/providers/openai-compatible.ts');
const hash=(x:string)=>createHash('sha256').update(x).digest('hex');
// Reuse only pure source fixture builders, not mocked tool implementations.
const fixturePath='src/lib/domains/finance/agent-tools/dashboard-spec.test.ts';
const fixtureText=await fs.readFile(path.join(qp,fixturePath),'utf8');
const ast=ts.createSourceFile('fixture.ts',fixtureText,ts.ScriptTarget.Latest,true);
const selected=[];
for(const node of ast.statements){
  if(ts.isFunctionDeclaration(node)&&['runPlan','visualization','stockSelectionData'].includes(node.name?.text))selected.push(node.getText(ast));
  if(ts.isVariableStatement(node)&&node.declarationList.declarations.some((d:any)=>d.name.getText(ast)==='STOCK_SELECTION_COMPONENTS'))selected.push(node.getText(ast));
}
if(selected.length!==4)throw new Error('Fixture source changed');
const fixtures=new Function(ts.transpileModule(selected.join('\n'),{compilerOptions:{target:ts.ScriptTarget.ES2022}}).outputText+';return {runPlan,stockSelectionData,panels:STOCK_SELECTION_COMPONENTS};')();
const jsonWrite=async(p:string,data:any)=>{await fs.mkdir(path.dirname(p),{recursive:true});await fs.writeFile(p,JSON.stringify(data,null,2)+'\n');};
const toolsForSft=(tools:any[])=>tools.map(t=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}}));
function messagesForSft(messages:any[]){return messages.map(m=>{
  if(m.reasoningContent)throw new Error('Do not export private reasoning');
  if(m.role==='tool')return {role:'tool',content:m.content,tool_call_id:m.toolCallId};
  const v:any={role:m.role,content:m.content??''};
  if(m.toolCalls)v.tool_calls=m.toolCalls.map((c:any)=>({id:c.id,type:'function',function:{name:c.name,arguments:JSON.parse(c.arguments)}}));
  return v;
});}
async function build(workspace:string){
  const log=path.join(workspace,'build.log');
  const child=spawn(process.execPath,[path.join(qp,'node_modules/next/dist/bin/next'),'build','--webpack'],{
    cwd:workspace,env:{...process.env,NEXT_TELEMETRY_DISABLED:'1'},stdio:['ignore','pipe','pipe']});
  let text='';child.stdout.on('data',d=>text+=d);child.stderr.on('data',d=>text+=d);
  const timeout=setTimeout(()=>child.kill('SIGTERM'),90000);
  const code=await new Promise(resolve=>child.on('close',resolve));clearTimeout(timeout);
  await fs.writeFile(log,text);return {passed:code===0,exitCode:code,log};
}
const results=[];
const kinds=['standard','edit_recovery','schema_repair','normal_submit'];
const count=Number(limitArg);
if(!Number.isInteger(count)||count<1||count>24)throw new Error('Limit 1..24');
for(let index=0;index<count;index++){
  const kind=kinds[index%4];
  // Training/validation and heldout task instances are separate, same bounded task family.
  const split=mode==='teacher'?(index<8?'train':'valid'):'holdout';
  const taskIndex=mode==='teacher'?index:index+100;
  const id=`${mode}-${kind}-${taskIndex}`;
  const dir=path.join(output,id);await fs.mkdir(dir);
  const workspace=path.join(dir,'workspace');await fs.mkdir(path.join(workspace,'app'),{recursive:true});
  const initialPage='export default function Page(){return <main><h1>Isolated research fixture</h1></main>}\n';
  await fs.writeFile(path.join(workspace,'app/page.tsx'),initialPage);
  await fs.writeFile(path.join(workspace,'app/globals.css'),'body { margin: 0; }\n');
  await fs.writeFile(path.join(workspace,'app/layout.tsx'),"import './globals.css'; export default function Layout({children}:{children:React.ReactNode}){return <html lang=\"zh\"><body>{children}</body></html>}\n");
  await jsonWrite(path.join(workspace,'package.json'),{name:`fixture-${taskIndex}`,version:'0.0.0',private:true});
  await fs.writeFile(path.join(workspace,'next.config.mjs'),"export default {output:'export',devIndicators:false};\n");
  await fs.symlink(path.join(qp,'node_modules'),path.join(workspace,'node_modules'),'dir');
  const data=fixtures.stockSelectionData();data.fixtureTask=taskIndex;
  await jsonWrite(path.join(workspace,'data_file/final/dashboard-data.json'),data);
  await jsonWrite(path.join(workspace,'.data-agent/finance-run-plan.json'),fixtures.runPlan('stock-selection','selection-ranking-matrix',fixtures.panels));
  const dataHash=hash(await fs.readFile(path.join(workspace,'data_file/final/dashboard-data.json'),'utf8'));
  const isStandard=kind==='standard';
  const color=mode==='teacher'?(index<4?'#e8f0ff':index<8?'#fff2df':'#e8fff1'):'#f3eaff';
  const declaration=`body { background-color: ${color}; }`;
  const tools=isStandard?[createApplyDashboardSpecTool({workspaceRoot:workspace}),createSubmitResultTool({workspaceRoot:workspace})]:[
    createQueryTextFileTool({workspaceRoot:workspace}),createSemanticEditTool({workspaceRoot:workspace}),createSubmitResultTool({workspaceRoot:workspace})];
  const requests:any[]=[];const observations:any[]=[];const events:any[]=[];
  let sequence=0;
  const record=async(type:string,payload:any)=>fs.appendFile(path.join(dir,'boundaries.jsonl'),JSON.stringify({sequence:sequence++,at:new Date().toISOString(),type,payload})+'\n');
  const wrappedTools=tools.map((tool:any)=>({...tool,execute:async(input:any,context:any)=>{
    await record('tool_request',{name:tool.name,input,turn:context.turn,toolCallId:context.toolCallId});
    const result=await tool.execute(input,context);observations.push({name:tool.name,input,result,toolCallId:context.toolCallId});
    await record('tool_result',{name:tool.name,result,turn:context.turn,toolCallId:context.toolCallId});return result;
  }}));
  let turn=0;
  const transport=mode==='teacher'?null:new OpenAICompatibleProvider({apiKey:'isolated-fixture',baseUrl:'http://127.0.0.1:18089/v1',maxRetries:0,maxRequestBytes:128000});
  const provider={name:mode==='teacher'?'deterministic-expert-labeler':`local-${mode}`,async *complete(request:any){
    const recordIndex=requests.length;
    const injection=turn===0&&['edit_recovery','schema_repair'].includes(kind);
    requests.push({request:structuredClone({...request,signal:undefined}),injectedFault:injection,teacher:mode==='teacher'});
    await record('model_request',{...request,signal:undefined,source:injection?'injected_fault':mode==='teacher'?'expert_label':mode});
    let action:any;
    if(injection){
      action={name:'semantic_edit',arguments:{path:'app/globals.css',kind:kind==='schema_repair'?'invalid_kind':'css_append',beforeSha256:'0'.repeat(64),replacement:declaration}};
    }else if(mode==='teacher'){
      const compiled=observations.some(x=>x.name==='apply_dashboard_spec'&&x.result.ok);
      const edited=observations.some(x=>x.name==='semantic_edit'&&x.result.ok);
      if(isStandard&&!compiled)action={name:'apply_dashboard_spec',arguments:{}};
      else if(!isStandard&&!edited){
        const read=observations.filter(x=>x.name==='query_text_file'&&x.result.ok).at(-1);
        action=read?{name:'semantic_edit',arguments:{path:'app/globals.css',kind:'css_append',beforeSha256:read.result.data.sha256,replacement:declaration}}:
          {name:'query_text_file',arguments:{path:'app/globals.css',anchors:['body']}};
      }else action={name:'submit_result',arguments:{summary:'候选产物已准备，交由平台验证。',artifacts:['app/page.tsx','app/globals.css']}};
    }
    turn++;
    if(action){
      requests[recordIndex].action=action;
      requests[recordIndex].targetCallId=`call-${turn}`;
      const emitted=[{type:'tool_call_delta',index:0,id:`call-${turn}`,nameDelta:action.name,argumentsDelta:JSON.stringify(action.arguments)},{type:'finish',reason:'tool_calls'}];
      for(const event of emitted){await record('model_event',event);yield event;}
    }else{
      for await(const event of transport.complete({...request,model:mode==='base'?'models/Qwen3-8B-4bit':'default_model',temperature:0,reasoning:{enabled:false}})){
        await record('model_event',event);yield event;
      }
    }
  }};
  const system=buildQuantPilotSystemPrompt({phase:'workspace-generation',preparedIntent:isStandard?'standard':'custom'});
  const user=(isStandard?'平台已准备冻结的双标的研究数据和标准看板合同。调用apply_dashboard_spec编译看板，然后提交候选，不宣称已验收。':
    `隔离页面定制任务：将app/globals.css中body的背景色改为${color}。保持page.tsx与研究数据不变。读取真实SHA再用css_append修改；遇到参数Schema错误应修正，遇到写入冲突应重新读取。最后提交候选，不宣称验收成功。`
  )+`\n本次隔离任务实例编号：${taskIndex}。金融数值是合成测试fixture，不是真实行情。`;
  let result:any;
  try{
    const engine=new PiAgentRunEngine({provider,model:'isolated-execution-fixture',tools:wrappedTools,maxTurns:7,maxTokens:6000,maxTokensPerTurn:1000,timeoutMs:120000,requireWorkspaceWriteBeforeTerminal:true,requireTerminalTool:true});
    result=await engine.run({runId:id,messages:[{role:'system',content:system},{role:'user',content:user}],
      commitWorkspaceMutation:async(_operationId:string,commit:any)=>commit()},
      async(event:any)=>{events.push(event);await record('engine_event',event);});
  }catch(error:any){result={status:'exception',error:String(error.message)};}
  const page=await fs.readFile(path.join(workspace,'app/page.tsx'),'utf8');
  const css=await fs.readFile(path.join(workspace,'app/globals.css'),'utf8');
  let syntax=true;try{postcss.parse(css);const parsed=ts.createSourceFile('page.tsx',page,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);syntax=parsed.parseDiagnostics.length===0;}catch{syntax=false;}
  let bodyBackground='';
  postcss.parse(css).walkRules((rule:any)=>{
    if(rule.parent.type==='root'&&rule.selector.split(',').map((s:string)=>s.trim()).includes('body'))
      rule.walkDecls((d:any)=>{if(['background-color','background'].includes(d.prop))bodyBackground=d.value.trim().toLowerCase();});
  });
  const checks={engine_completed:result.status==='completed',terminal_executed:observations.some(x=>x.name==='submit_result'&&x.result.ok),
    target_change:isStandard?page.includes('selection-shell')||page.includes('data-template'):bodyBackground===color,
    unrelated_page_unchanged:isStandard||page===initialPage,
    financial_data_unchanged:hash(await fs.readFile(path.join(workspace,'data_file/final/dashboard-data.json'),'utf8'))===dataHash,
    source_syntax:syntax};
  let buildResult:any={passed:false,skipped:true};
  if(Object.values(checks).every(Boolean))buildResult=await build(workspace);
  const passed=Object.values(checks).every(Boolean)&&buildResult.passed;
  const rows=[];
  if(mode==='teacher'&&passed){
    for(const [i,r] of requests.entries()){
      if(r.injectedFault||!r.action)continue;
      const executed=observations.find(x=>x.toolCallId===r.targetCallId&&x.name===r.action.name&&x.result.ok);
      if(!executed)continue;
      rows.push({messages:[...messagesForSft(r.request.messages),{role:'assistant',content:'',tool_calls:[{id:`label-${i}`,type:'function',function:r.action}]}],
        tools:toolsForSft(r.request.tools??[]),_meta:{source:'quantpilot_executed_fixture',episode:id,split,kind,teacher:'deterministic_expert',
          injected_fault_supervised:false,validation:'real_tools_and_next_build',taskIndex,executed_tool_call_id:r.targetCallId}});
    }
  }
  await jsonWrite(path.join(dir,'validation.json'),{checks,build:buildResult,passed});
  await jsonWrite(path.join(dir,'result.json'),result);
  await fs.writeFile(path.join(dir,'sft.jsonl'),rows.map(x=>JSON.stringify(x)).join('\n')+(rows.length?'\n':''));
  results.push({id,kind,split,passed,checks,buildPassed:buildResult.passed,sftRows:rows.length,turns:turn});
  console.log(JSON.stringify(results.at(-1)));
}
await jsonWrite(path.join(output,'summary.json'),{mode,scope:'Bounded tasks using real production engine/tools and Next build; fixture financial data, local commit callback, no Linux namespace, no market/network/auth/visual QA or full product Mission acceptance.',
  fixtureSource:fixturePath,fixtureSourceSha256:hash(fixtureText),teacher:mode==='teacher'?'deterministic expert, not sampled LLM':mode,
  n:results.length,passed:results.filter(x=>x.passed).length,failureRate:results.filter(x=>!x.passed).length/results.length,results});
