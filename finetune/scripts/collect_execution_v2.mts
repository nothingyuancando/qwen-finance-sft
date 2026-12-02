/** Run from QuantPilot with its tsx. All workspaces are local disposable fixtures. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
import {makeTasks} from './execution_tasks_v2.mts';
import {validateArtifacts} from './execution_validator_v2.mts';

const [qp,outputArg,mode='teacher',selection='train,valid',inputManifest]=process.argv.slice(2);
if(!qp||!outputArg||!['teacher','base','adapter','freeze'].includes(mode))throw new Error('QUANTPILOT OUTPUT teacher|base|adapter|freeze [splits]');
const require=createRequire(path.join(qp,'package.json')),ts=require('typescript'),postcss=require('postcss');
const output=path.resolve(outputArg);await fs.mkdir(output,{recursive:false});
const hash=(v:string)=>createHash('sha256').update(v).digest('hex');
const write=async(p:string,v:any)=>fs.writeFile(p,JSON.stringify(v,null,2)+'\n');
const allTasks=inputManifest?JSON.parse(await fs.readFile(inputManifest,'utf8')):makeTasks();
if(inputManifest&&(mode!=='teacher'||allTasks.some((t:any)=>t.split!=='train')))throw new Error('Expansion manifests are training-only expert collection');
await write(path.join(output,'task-manifest.json'),allTasks);
const ownDir=path.dirname(new URL(import.meta.url).pathname);
const sourcePaths=['src/lib/agent/pi/run-engine.ts','src/lib/agent/tools/semantic-edit.ts','src/lib/agent/tools/structured-read.ts','src/lib/agent/tools/submit-result.ts','src/lib/services/pi-agent-prompts.ts'];
const sourceHashes:any={};for(const file of sourcePaths)sourceHashes[file]=hash(await fs.readFile(path.join(qp,file),'utf8'));
for(const file of ['collect_execution_v2.mts','execution_tasks_v2.mts','execution_validator_v2.mts'])sourceHashes[file]=hash(await fs.readFile(path.join(ownDir,file),'utf8'));
await write(path.join(output,'provenance.json'),{sourceHashes,taskManifestSha256:hash(JSON.stringify(allTasks)),
  inputManifest:inputManifest?{path:path.resolve(inputManifest),sha256:hash(await fs.readFile(inputManifest,'utf8'))}:null,
  scope:'Production engine/tools, authored synthetic UI fixtures, deterministic expert labels, local commit callback; no live market, product Mission acceptance or browser visual QA.'});
if(mode==='freeze'){console.log('Frozen 24 train / 6 valid / 6 dev / 12 holdout tasks');process.exit(0);}
const splits=selection.split(',');
if(mode==='teacher'&&splits.some(s=>!['train','valid'].includes(s)))throw new Error('Never turn dev/holdout into expert training episodes');
if(mode!=='teacher'&&splits.some(s=>!['dev','holdout'].includes(s)))throw new Error('Model evaluation uses dev or holdout only');
async function load(file:string){const m=await import(pathToFileURL(path.join(qp,file)).href);return m.default??m;}
const {PiAgentRunEngine}=await load('src/lib/agent/pi/run-engine.ts');
const {createSemanticEditTool}=await load('src/lib/agent/tools/semantic-edit.ts');
const {createQueryTextFileTool}=await load('src/lib/agent/tools/structured-read.ts');
const {createSubmitResultTool}=await load('src/lib/agent/tools/submit-result.ts');
const {buildQuantPilotSystemPrompt}=await load('src/lib/services/pi-agent-prompts.ts');
const {OpenAICompatibleProvider}=await load('src/lib/agent/providers/openai-compatible.ts');
function sftMessages(messages:any[]){return messages.map(m=>{
  if(m.reasoningContent)throw new Error('Private reasoning is excluded');
  if(m.role==='tool')return {role:'tool',content:m.content,tool_call_id:m.toolCallId};
  const r:any={role:m.role,content:m.content??''};
  if(m.toolCalls)r.tool_calls=m.toolCalls.map((c:any)=>({id:c.id,type:'function',function:{name:c.name,arguments:JSON.parse(c.arguments)}}));
  return r;
});}
async function build(workspace:string){
  const child=spawn(process.execPath,[path.join(qp,'node_modules/next/dist/bin/next'),'build','--webpack'],{cwd:workspace,env:{...process.env,NEXT_TELEMETRY_DISABLED:'1'}});
  let log='';child.stdout.on('data',d=>log+=d);child.stderr.on('data',d=>log+=d);
  const timer=setTimeout(()=>child.kill('SIGTERM'),90000);
  const code=await new Promise(resolve=>child.on('close',resolve));clearTimeout(timer);
  await fs.writeFile(path.join(workspace,'build.log'),log);return {passed:code===0,exitCode:code};
}
const results=[];
for(const task of allTasks.filter(t=>splits.includes(t.split))){
  const dir=path.join(output,task.id),workspace=path.join(dir,'workspace');
  await fs.mkdir(path.join(workspace,'app'),{recursive:true});await fs.mkdir(path.join(workspace,'data_file/final'),{recursive:true});
  for(const [file,content]of Object.entries(task.files))await fs.writeFile(path.join(workspace,file),content as string);
  const financial={source:'synthetic-fixture',items:[{name:'样本甲',value:12.34},{name:'样本乙',value:56.78}]};
  await write(path.join(workspace,'data_file/final/dashboard-data.json'),financial);
  const financialHash=hash(await fs.readFile(path.join(workspace,'data_file/final/dashboard-data.json'),'utf8'));
  const layout="import './globals.css'; export default function Layout({children}:{children:React.ReactNode}) { return <html lang=\"zh\"><body>{children}</body></html>; }\n";
  await fs.writeFile(path.join(workspace,'app/layout.tsx'),layout);
  await write(path.join(workspace,'package.json'),{name:task.id,version:'0.0.0',private:true});
  await fs.writeFile(path.join(workspace,'next.config.mjs'),"export default {output:'export',devIndicators:false};\n");
  await fs.symlink(path.join(qp,'node_modules'),path.join(workspace,'node_modules'),'dir');
  await write(path.join(dir,'task.json'),task);
  let sequence=0;
  const record=async(type:string,payload:any)=>fs.appendFile(path.join(dir,'boundaries.jsonl'),JSON.stringify({sequence:sequence++,at:new Date().toISOString(),type,payload})+'\n');
  const observations:any[]=[],requests:any[]=[];let faultInjected=false,turn=0;
  const tools=[createQueryTextFileTool({workspaceRoot:workspace}),createSemanticEditTool({workspaceRoot:workspace}),createSubmitResultTool({workspaceRoot:workspace})];
  const wrapped=tools.map((tool:any)=>({...tool,execute:async(input:any,context:any)=>{
    await record('tool_request',{name:tool.name,input,toolCallId:context.toolCallId,turn:context.turn});
    const result=await tool.execute(input,context);
    observations.push({name:tool.name,input,result,toolCallId:context.toolCallId});
    await record('tool_result',{name:tool.name,result,toolCallId:context.toolCallId,turn:context.turn});return result;
  }}));
  const transport=mode==='teacher'?null:new OpenAICompatibleProvider({apiKey:'isolated-fixture',baseUrl:'http://127.0.0.1:18089/v1',maxRetries:0,maxRequestBytes:256000});
  const provider={name:mode==='teacher'?'deterministic-expert-labeler':`local-${mode}`,async *complete(request:any){
    const faultPath=task.family==='export_identity'?'app/page.tsx':'app/globals.css';
    const read=observations.filter(x=>x.name==='query_text_file'&&x.input.path===faultPath&&x.result.ok).at(-1);
    let injected=false,action:any;
    if(task.fault&&!faultInjected&&read){
      faultInjected=true;
      if(task.fault==='stale_read'){
        await fs.appendFile(path.join(workspace,faultPath),'/* concurrent editor save */\n');
        await record('environment_mutation',{path:faultPath,reason:'Injected concurrent save after a real read; changes SHA without changing rendered styles.'});
      }else{
        injected=true;
        action={name:'semantic_edit',arguments:{path:faultPath,beforeSha256:read.result.data.sha256,
          ...(task.fault==='export_identity'?{kind:'typescript_symbol',symbol:task.symbol,replacement:task.edits[0].replacement.replace('export default async ','')}:
          {kind:'css_rule',selector:task.fault==='selector_missing'?'.not-existing':task.selector,replacement:`${task.fault==='selector_missing'?'.not-existing':task.selector} { gap: ${task.gap}px; }`})}};
      }
    }
    const index=requests.length;
    requests.push({request:structuredClone({...request,signal:undefined}),injectedFault:injected});
    await record('model_request',{...request,signal:undefined,source:injected?'injected_fault':mode==='teacher'?'expert_label':mode});
    if(!action&&mode==='teacher'){
      const next=task.edits.find((edit:any)=>!observations.some(x=>x.name==='semantic_edit'&&x.result.ok&&x.input.path===edit.path&&x.input.replacement===edit.replacement));
      if(next){
        const latest=observations.filter(x=>x.input.path===next.path).at(-1);
        const lastRead=observations.filter(x=>x.name==='query_text_file'&&x.result.ok&&x.input.path===next.path).at(-1);
        const conflict=latest?.result.error?.code==='WORKSPACE_WRITE_CONFLICT';
        action=!lastRead||conflict?{name:'query_text_file',arguments:{path:next.path,anchors:next.path.endsWith('.css')?[task.selector]:[task.symbol]}}:
          {name:'semantic_edit',arguments:{...next,beforeSha256:lastRead.result.data.sha256}};
      }else action={name:'submit_result',arguments:{summary:'指定修改已完成，提交候选供平台验证。',artifacts:task.edits.map((e:any)=>e.path)}};
    }
    turn++;
    if(action){
      Object.assign(requests[index],{action,targetCallId:`call-${turn}`});
      for(const event of [{type:'tool_call_delta',index:0,id:`call-${turn}`,nameDelta:action.name,argumentsDelta:JSON.stringify(action.arguments)},{type:'finish',reason:'tool_calls'}]){
        await record('model_event',event);yield event;
      }
    }else for await(const event of transport.complete({...request,model:mode==='base'?'models/Qwen3-8B-4bit':'default_model',temperature:0,reasoning:{enabled:false}})){
      await record('model_event',event);yield event;
    }
  }};
  let result:any;
  try{
    const engine=new PiAgentRunEngine({provider,model:'isolated-execution-v2',tools:wrapped,maxTurns:12,maxTokens:18000,maxTokensPerTurn:1400,timeoutMs:180000,requireWorkspaceWriteBeforeTerminal:true,requireTerminalTool:true});
    result=await engine.run({runId:task.id,messages:[{role:'system',content:buildQuantPilotSystemPrompt({phase:'workspace-generation',preparedIntent:'custom'})},{role:'user',content:task.user}],
      commitWorkspaceMutation:async(_id:string,commit:any)=>commit()},async(e:any)=>record('engine_event',e));
  }catch(error:any){result={status:'exception',error:String(error.message)};}
  const page=await fs.readFile(path.join(workspace,'app/page.tsx'),'utf8'),css=await fs.readFile(path.join(workspace,'app/globals.css'),'utf8');
  const expectedError:any={selector_ambiguity:'SEMANTIC_TARGET_AMBIGUOUS',export_identity:'SEMANTIC_REPLACEMENT_IDENTITY_MISMATCH',stale_read:'WORKSPACE_WRITE_CONFLICT',selector_missing:'SEMANTIC_TARGET_NOT_FOUND'};
  const checks={...validateArtifacts(task,page,css,ts,postcss),
    engine_completed:result.status==='completed',terminal_executed:observations.some(x=>x.name==='submit_result'&&x.result.ok),
    expert_recovery_evidence:mode!=='teacher'||!task.fault||observations.some(x=>x.result.error?.code===expectedError[task.fault]),
    financial_data_unchanged:hash(await fs.readFile(path.join(workspace,'data_file/final/dashboard-data.json'),'utf8'))===financialHash,
    layout_unchanged:await fs.readFile(path.join(workspace,'app/layout.tsx'),'utf8')===layout};
  const buildResult=Object.values(checks).every(Boolean)?await build(workspace):{passed:false,skipped:true};
  let rendered=false;
  if(buildResult.passed){const html=await fs.readFile(path.join(workspace,'out/index.html'),'utf8');rendered=html.includes('12.34')&&html.includes('56.78')&&html.includes(task.edits.some((e:any)=>e.path==='app/page.tsx')?task.title:'冻结研究摘要');}
  const passed=Object.values(checks).every(Boolean)&&buildResult.passed&&rendered;
  const rows=[];
  if(mode==='teacher'&&passed)for(const [i,r] of requests.entries()){
    if(r.injectedFault||!r.action||!observations.some(x=>x.toolCallId===r.targetCallId&&x.name===r.action.name&&x.result.ok))continue;
    rows.push({messages:[...sftMessages(r.request.messages),{role:'assistant',content:'',tool_calls:[{id:`label-${i}`,type:'function',function:r.action}]}],
      tools:(r.request.tools??[]).map((t:any)=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}})),
      _meta:{source:'quantpilot_executed_fixture',episode:task.id,split:task.split,kind:task.family,teacher:'deterministic_expert',injected_fault_supervised:false,executed_tool_call_id:r.targetCallId,validation:'production_tools_artifact_invariants_next_build_static_html'}});
  }
  await write(path.join(dir,'validation.json'),{checks,build:buildResult,rendered,passed});await write(path.join(dir,'result.json'),result);
  await fs.writeFile(path.join(dir,'sft.jsonl'),rows.map(r=>JSON.stringify(r)).join('\n')+(rows.length?'\n':''));
  const item={id:task.id,kind:task.family,split:task.split,passed,checks,buildPassed:buildResult.passed,rendered,sftRows:rows.length,turns:turn,
    faultInjected,faultWitnessed:!!task.fault&&observations.some(x=>x.result.error?.code===expectedError[task.fault])};
  results.push(item);console.log(JSON.stringify(item));
  await write(path.join(output,'summary.json'),{mode,version:'execution-v2',scope:'Bounded authored UI tasks using production tools, artifact invariants, Next build and static HTML. Synthetic data; not full product acceptance.',n:results.length,passed:results.filter(r=>r.passed).length,failureRate:results.filter(r=>!r.passed).length/results.length,results});
}
