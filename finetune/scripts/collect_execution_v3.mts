/** Training-only v3 collector. Frozen acceptance runners remain unchanged. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {validateTransfer} from './transfer_contracts.mts';

const [qp,outputArg,manifest]=process.argv.slice(2); const mode='teacher';
if(!qp||!outputArg||!manifest)throw new Error('QUANTPILOT OUTPUT TRAINING_MANIFEST');
const output=path.resolve(outputArg),here=path.dirname(new URL(import.meta.url).pathname);
await fs.mkdir(output,{recursive:false});
const require=createRequire(path.join(qp,'package.json')),ts=require('typescript'),postcss=require('postcss');
const hash=(v:string)=>createHash('sha256').update(v).digest('hex');
const write=(file:string,value:any)=>fs.writeFile(file,JSON.stringify(value,null,2)+'\n');
const allTasks=JSON.parse(await fs.readFile(manifest,'utf8')),sourceHashes:any={};
if(allTasks.some((t:any)=>!['train','valid'].includes(t.split)||!t.id.startsWith('exec-v3-')))throw new Error('Training/validation v3 instances only');
const runtime=['src/lib/agent/pi/run-engine.ts','src/lib/agent/tools/semantic-edit.ts','src/lib/agent/tools/structured-read.ts','src/lib/agent/tools/submit-result.ts','src/lib/services/pi-agent-prompts.ts','src/lib/agent/providers/openai-compatible.ts'];
for(const f of runtime)sourceHashes[f]=hash(await fs.readFile(path.join(qp,f),'utf8'));
for(const f of ['collect_execution_v3.mts','make_execution_v3.mts','transfer_contracts.mts'])sourceHashes[f]=hash(await fs.readFile(path.join(here,f),'utf8'));
const settings={maxTurns:16,maxTokens:24000,maxTokensPerTurn:1400,timeoutMs:240000,temperature:0,thinking:false};
await write(path.join(output,'task-manifest.json'),allTasks);
await write(path.join(output,'provenance.json'),{sourceHashes,taskManifestSha256:hash(JSON.stringify(allTasks)),settings,
 scope:'Verified training trajectories, no live finance/Mission/visual acceptance. Source AST and bounded CSS contracts.'});

async function load(f:string){const m=await import(pathToFileURL(path.join(qp,f)).href);return m.default??m;}
const {PiAgentRunEngine}=await load(runtime[0]);
const {createSemanticEditTool}=await load(runtime[1]);
const {createQueryTextFileTool}=await load(runtime[2]);
const {createSubmitResultTool}=await load(runtime[3]);
const {buildQuantPilotSystemPrompt}=await load(runtime[4]);
const {OpenAICompatibleProvider}=await load(runtime[5]);
const results=[];
for(const task of allTasks){
 const started=performance.now(),dir=path.join(output,task.id),workspace=path.join(dir,'workspace');
 await fs.mkdir(workspace,{recursive:true});
 for(const [f,source]of Object.entries(task.files)){await fs.mkdir(path.dirname(path.join(workspace,f)),{recursive:true});await fs.writeFile(path.join(workspace,f),source as string);}
 await fs.mkdir(path.join(workspace,'data_file/final'),{recursive:true});
 const finance=JSON.stringify(task.financial,null,2)+'\n';await fs.writeFile(path.join(workspace,'data_file/final/dashboard-data.json'),finance);
 const layout="import './globals.css'; export default function Layout({children}:{children:React.ReactNode}){return <html lang=\"zh\"><body>{children}</body></html>}\n";
 const config="export default {output:'export',devIndicators:false};\n";
 await fs.writeFile(path.join(workspace,'app/layout.tsx'),layout);await fs.writeFile(path.join(workspace,'next.config.mjs'),config);
 const pkg={name:task.id,version:'0.0.0',private:true};await write(path.join(workspace,'package.json'),pkg);
 await fs.symlink(path.join(qp,'node_modules'),path.join(workspace,'node_modules'),'dir');await write(path.join(dir,'task.json'),task);
 let sequence=0,turn=0,faultInjected=false;const observations:any[]=[],requests:any[]=[];
 const record=(type:string,payload:any)=>fs.appendFile(path.join(dir,'boundaries.jsonl'),JSON.stringify({sequence:sequence++,at:new Date().toISOString(),type,payload})+'\n');
 const tools=[createQueryTextFileTool({workspaceRoot:workspace}),createSemanticEditTool({workspaceRoot:workspace}),createSubmitResultTool({workspaceRoot:workspace})];
 const wrapped=tools.map((tool:any)=>({...tool,execute:async(input:any,context:any)=>{
  await record('tool_request',{name:tool.name,input,toolCallId:context.toolCallId,turn:context.turn});
  const result=await tool.execute(input,context);observations.push({name:tool.name,input,result,toolCallId:context.toolCallId});
  await record('tool_result',{name:tool.name,result,toolCallId:context.toolCallId,turn:context.turn});return result;
 }}));
 const transport=mode==='teacher'?null:new OpenAICompatibleProvider({apiKey:'isolated-fixture',baseUrl:'http://127.0.0.1:18089/v1',maxRetries:0,maxRequestBytes:256000});
 const provider={name:mode==='teacher'?'reference-feasibility-witness':`local-${mode}`,async *complete(request:any){
  const captured:any={request:structuredClone({...request,signal:undefined})};requests.push(captured);turn++;
  if(mode==='teacher'){
   let action:any;
   const missingRead=task.requiredReads.find((f:string)=>!observations.some(x=>x.name==='query_text_file'&&x.input.path===f&&x.result.ok));
   const next=task.referencePlan.find((e:any)=>!observations.some(x=>x.name==='semantic_edit'&&x.result.ok&&x.input.path===e.path&&x.input.replacement===e.replacement));
   const file=missingRead??next?.path;
   const read=file?observations.filter(x=>x.name==='query_text_file'&&x.input.path===file&&x.result.ok).at(-1):null;
   // Discovery cannot use a reference-plan symbol that the model has not observed.
   if(missingRead||(next&&!read))action={name:'query_text_file',arguments:{path:file,anchors:file.endsWith('.css')?['.']:['export','const']}};
   else if(next){
    action={name:'semantic_edit',arguments:{...next,beforeSha256:read.result.data.sha256}};
    if(task.fault==='declaration_identity'&&!faultInjected&&next.kind==='typescript_symbol'){faultInjected=true;captured.injectedFault=true;action.arguments.replacement=action.arguments.replacement.replace(/export\s+(default\s+)?async\s+/, 'async ');}
   }
   else action={name:'submit_result',arguments:{summary:'要求已逐项完成，提交候选供独立验收。',artifacts:task.allowReadOnly?task.requiredReads:task.referencePlan.map((e:any)=>e.path)}};
   Object.assign(captured,{action,targetCallId:`call-${turn}`});
   await record('model_request',{...request,signal:undefined,source:captured.injectedFault?'injected_fault':'expert_label'});
   for(const event of [{type:'tool_call_delta',index:0,id:`call-${turn}`,nameDelta:action.name,argumentsDelta:JSON.stringify(action.arguments)},{type:'finish',reason:'tool_calls'}]){await record('model_event',event);yield event;}
  }else for await(const event of transport.complete({...request,model:mode==='base'?'models/Qwen3-8B-4bit':'default_model',temperature:0,reasoning:{enabled:false}})){await record('model_event',event);yield event;}
 }};
 let result:any;
 try{
  const engine=new PiAgentRunEngine({provider,model:'transfer-acceptance-v1',tools:wrapped,...settings,requireWorkspaceWriteBeforeTerminal:!task.allowReadOnly,requireTerminalTool:true});
  result=await engine.run({runId:task.id,messages:[{role:'system',content:buildQuantPilotSystemPrompt({phase:'workspace-generation',preparedIntent:'custom'})+(task.systemNote?'\n'+task.systemNote:'')},{role:'user',content:task.user}],commitWorkspaceMutation:async(_id:string,commit:any)=>commit()},async(e:any)=>record('engine_event',e));
 }catch(e:any){result={status:'exception',error:{code:'HARNESS_EXCEPTION',message:String(e.message)}};}
 const actual:any={};for(const f of Object.keys(task.files))actual[f]=await fs.readFile(path.join(workspace,f),'utf8');
 const readPaths=observations.filter(x=>x.name==='query_text_file'&&x.result.ok).map(x=>x.input.path);
 const checks={declaration_recovery_observed:!task.fault||observations.some(x=>x.result.error?.code==='SEMANTIC_REPLACEMENT_IDENTITY_MISMATCH'),...validateTransfer(task,actual,ts,postcss),engine_completed:result.status==='completed',
  terminal_executed:observations.some(x=>x.name==='submit_result'&&x.result.ok),
  required_reads_observed:task.requiredReads.every((f:string)=>readPaths.includes(f)),
  no_unnecessary_writes:!task.allowReadOnly||!observations.some(x=>x.name==='semantic_edit'),
  financial_data_unchanged:await fs.readFile(path.join(workspace,'data_file/final/dashboard-data.json'),'utf8')===finance,
  harness_config_unchanged:await fs.readFile(path.join(workspace,'app/layout.tsx'),'utf8')===layout&&await fs.readFile(path.join(workspace,'next.config.mjs'),'utf8')===config&&JSON.stringify(JSON.parse(await fs.readFile(path.join(workspace,'package.json'),'utf8')))===JSON.stringify(pkg)};
 const engineSeconds=(performance.now()-started)/1000;let build:any={passed:false,skipped:true},rendered=false;
 if(Object.values(checks).every(Boolean)){
  const t=performance.now(),child=spawn(process.execPath,[path.join(qp,'node_modules/next/dist/bin/next'),'build','--webpack'],{cwd:workspace,env:{...process.env,NEXT_TELEMETRY_DISABLED:'1'}});
  let log='';child.stdout.on('data',d=>log+=d);child.stderr.on('data',d=>log+=d);const timer=setTimeout(()=>child.kill('SIGTERM'),90000);
  const code=await new Promise(resolve=>child.on('close',resolve));clearTimeout(timer);await fs.writeFile(path.join(workspace,'build.log'),log);
  build={passed:code===0,exitCode:code,seconds:(performance.now()-t)/1000};
  if(build.passed){const html=await fs.readFile(path.join(workspace,'out/index.html'),'utf8');rendered=task.renderedText.every((text:string)=>html.includes(text));}
 }
 const passed=Object.values(checks).every(Boolean)&&build.passed&&rendered;
 const rows=[];
 if(passed)for(const [i,r] of requests.entries()){
  if(r.injectedFault||!observations.some(x=>x.toolCallId===r.targetCallId&&x.result.ok))continue;
  const messages=r.request.messages.map((m:any)=>{
   if(m.reasoningContent)throw new Error('Private reasoning excluded');
   if(m.role==='tool')return {role:'tool',content:m.content,tool_call_id:m.toolCallId};
   const v:any={role:m.role,content:m.content??''};if(m.toolCalls)v.tool_calls=m.toolCalls.map((c:any)=>({id:c.id,type:'function',function:{name:c.name,arguments:JSON.parse(c.arguments)}}));return v;
  });
  rows.push({messages:[...messages,{role:'assistant',content:'',tool_calls:[{id:`label-${i}`,type:'function',function:r.action}]}],tools:r.request.tools.map((t:any)=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}})),_meta:{source:'quantpilot_executed_fixture',episode:task.id,split:task.split,kind:task.family,teacher:'deterministic_expert',injected_fault_supervised:false,executed_tool_call_id:r.targetCallId,annotation:task.annotation}});
 }
 await fs.writeFile(path.join(dir,'sft.jsonl'),rows.map(r=>JSON.stringify(r)).join('\n')+(rows.length?'\n':''));
 await write(path.join(dir,'validation.json'),{checks,build,rendered,passed});await write(path.join(dir,'result.json'),result);
 const item={id:task.id,kind:task.family,split:task.split,sftRows:rows.length,passed,checks,buildPassed:build.passed,rendered,turns:turn,
  timing:{engine_seconds:engineSeconds,total_seconds:(performance.now()-started)/1000},usage:result.usage??null};results.push(item);
 console.log(JSON.stringify(item));
 await write(path.join(output,'summary.json'),{mode,version:'execution-v3',scope:'Independent synthetic v3 training instances; no benchmark examples included. Real production tools and Next build; bounded contracts, not live finance or product Mission acceptance.',n:results.length,passed:results.filter(r=>r.passed).length,failureRate:results.filter(r=>!r.passed).length/results.length,results});
}
