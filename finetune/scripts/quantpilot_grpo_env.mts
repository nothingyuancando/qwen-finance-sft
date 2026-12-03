/** JSONL environment bridge. Real production tool executor; NOT the full PiAgentRunEngine. */
import fs from 'node:fs/promises';
import path from 'node:path';
import readline from 'node:readline';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {validateTransfer} from './transfer_contracts.mts';

const [qpArg, outputArg, manifestArg, split='train']=process.argv.slice(2);
if(!qpArg||!outputArg||!manifestArg||!['train','dev','acceptance'].includes(split))throw new Error('QUANTPILOT OUTPUT MANIFEST SPLIT');
const qp=path.resolve(qpArg), output=path.resolve(outputArg), require=createRequire(path.join(qp,'package.json'));
const ts=require('typescript'),postcss=require('postcss');
const tasks=JSON.parse(await fs.readFile(manifestArg,'utf8'));
if(!tasks.length||tasks.some((t:any)=>t.split!==split||!t.id.startsWith(`grpo-${split}-`)))throw new Error('Split mismatch');
await fs.mkdir(output,{recursive:false});
const runtime=['src/lib/agent/tools/semantic-edit.ts','src/lib/agent/tools/structured-read.ts','src/lib/agent/tools/submit-result.ts','src/lib/agent/core/tool-executor.ts','src/lib/services/pi-agent-prompts.ts'];
const hashes:any={};
for(const file of [...runtime])hashes[file]=createHash('sha256').update(await fs.readFile(path.join(qp,file))).digest('hex');
for(const file of ['quantpilot_grpo_env.mts','transfer_contracts.mts'])hashes[file]=createHash('sha256').update(await fs.readFile(new URL(file,import.meta.url))).digest('hex');
await fs.writeFile(path.join(output,'provenance.json'),JSON.stringify({hashes,split,manifestSha256:createHash('sha256').update(await fs.readFile(manifestArg)).digest('hex'),scope:'Real tool executor with synthetic recovery prefixes; custom rollout driver, not full production agent engine.'},null,2));
async function load(file:string){const m=await import(pathToFileURL(path.join(qp,file)).href);return m.default??m;}
const {createSemanticEditTool}=await load(runtime[0]),{createQueryTextFileTool}=await load(runtime[1]),{createSubmitResultTool}=await load(runtime[2]);
const {executePiAgentTool}=await load(runtime[3]),{buildQuantPilotSystemPrompt}=await load(runtime[4]);
const states=new Map<string,any>();
const write=(p:string,v:any)=>fs.writeFile(p,JSON.stringify(v,null,2)+'\n');
async function read(p:string){try{return await fs.readFile(p,'utf8');}catch(e:any){if(e.code==='ENOENT')return null;throw e;}}
async function filesUnder(p:string):Promise<string[]>{
 const out:string[]=[];
 for(const e of await fs.readdir(p,{withFileTypes:true})){
  if(e.isSymbolicLink()||['.next','out','node_modules','.pi-mutation-journal'].includes(e.name))continue;
  if(e.isDirectory())out.push(...(await filesUnder(path.join(p,e.name))).map(s=>`${e.name}/${s}`));
  else out.push(e.name);
 }return out.sort();
}
async function invoke(s:any,call:any,seed=false){
 const id=`call-${s.calls.length}`,tool=s.tools.find((t:any)=>t.name===call.name);
 const executed=await executePiAgentTool({tool,toolCall:{id,name:call.name,arguments:JSON.stringify(call.arguments)},turn:s.calls.length+1,
  runId:s.id,operationId:`${s.id}-${id}`,signal:new AbortController().signal,now:Date.now,commitWorkspaceMutation:async(_id:string,commit:any)=>commit()});
 const entry={call,result:executed.result,seed,terminal:executed.terminal};s.calls.push(entry);
 await fs.appendFile(path.join(s.dir,'tools.jsonl'),JSON.stringify(entry)+'\n');
 s.messages.push({role:'assistant',content:'',tool_calls:[{id,type:'function',function:call}]},
  {role:'tool',tool_call_id:id,content:JSON.stringify(executed.result)});
 if(!seed&&executed.terminal)s.submitted=true;
 return executed.result;
}
async function reset(req:any){
 if(!/^[a-zA-Z0-9_-]+$/.test(req.rollout)||states.has(req.rollout))throw new Error('Nonunique/invalid rollout');
 const task=tasks.find((t:any)=>t.id===req.task);if(!task)throw new Error('Unknown task');
 const dir=path.join(output,req.rollout),workspace=path.join(dir,'workspace');await fs.mkdir(workspace,{recursive:true});
 const scaffold:any={
  'data_file/final/dashboard-data.json':JSON.stringify(task.financial,null,2)+'\n',
  'app/layout.tsx':"import './globals.css'; export default function Layout({children}:{children:React.ReactNode}){return <html lang=\"zh\"><body>{children}</body></html>}\n",
  'next.config.mjs':"export default {output:'export',devIndicators:false};\n",
  'package.json':JSON.stringify({name:'quantpilot-grpo-fixture',version:'0.0.0',private:true})+'\n',
 };
 for(const [file,content]of Object.entries({...task.files,...scaffold})){
  await fs.mkdir(path.dirname(path.join(workspace,file)),{recursive:true});await fs.writeFile(path.join(workspace,file),content as string);
 }
 await fs.symlink(path.join(qp,'node_modules'),path.join(workspace,'node_modules'),'dir');
 const tools=[createQueryTextFileTool({workspaceRoot:workspace}),createSemanticEditTool({workspaceRoot:workspace}),createSubmitResultTool({workspaceRoot:workspace})];
 const s={id:req.rollout,dir,workspace,task,scaffold,tools,calls:[],submitted:false,scored:false,fullTask:req.startMode==='task',
  messages:[{role:'system',content:buildQuantPilotSystemPrompt({phase:'workspace-generation',preparedIntent:'custom'})},{role:'user',content:task.user}],initial:validateTransfer(task,task.files,ts,postcss)};
 states.set(req.rollout,s);await write(path.join(dir,'task.json'),task);
 // A real observed prefix, identical for every member of the task group. No gold replacement enters it.
 if(req.startMode==='task'&&!task.recovery)return {messages:s.messages,tools:tools.map((t:any)=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}}))};
 const observation=await invoke(s,{name:'query_text_file',arguments:task.warmRead},true);
 if(!observation.ok)throw new Error('Seed read failed');
 if(req.startMode==='task'&&task.recovery){
  // Neutral failed edit uses only already-read source, never a requested/gold replacement.
  const rule=task.files['app/globals.css'].split('\n')[0];
  const selector=rule.slice(0,rule.indexOf('{')).trim();
  const args:any={path:'app/globals.css',kind:'css_rule',selector,replacement:rule,beforeSha256:observation.data.sha256};
  if(task.recovery==='missing_selector'){delete args.selector;args.symbol=selector;}
  else if(task.recovery==='unknown_selector'){args.selector='.benchmark-target-does-not-exist';args.replacement='.benchmark-target-does-not-exist { gap: 8px; }';}
  else if(task.recovery==='stale_digest')args.beforeSha256='0'.repeat(64);
  else throw new Error('Unknown benchmark recovery');
  const failed=await invoke(s,{name:'semantic_edit',arguments:args},true);
  if(failed.ok)throw new Error('Recovery prefix unexpectedly changed workspace');
  s.recoveryError=failed.error?.code;
  if(!s.recoveryError)throw new Error('Recovery prefix did not produce an error code');
 }else if(req.recoveryPrefix){
  const css=task.family==='css_parameter_recovery';
  const bad=css?{path:task.warmRead.path,kind:'css_rule',symbol:task.warmRead.anchors[0],replacement:task.files['app/globals.css'].split('\n')[0]}:
   {path:task.warmRead.path,kind:'typescript_symbol',symbol:task.files['app/page.tsx'].match(/function\s+(\w+)/)[1],replacement:task.files['app/page.tsx'].replace('export default ','')};
  const failed=await invoke(s,{name:'semantic_edit',arguments:{...bad,beforeSha256:observation.data.sha256}},true);
  if(failed.ok)throw new Error('Recovery prefix unexpectedly changed the workspace');
 }
 return {messages:s.messages,tools:tools.map((t:any)=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}}))};
}
async function score(s:any){
 if(s.scored)throw new Error('Rollout already scored');s.scored=true;
 const actual:any={};for(const f of Object.keys(s.task.files))actual[f]=await read(path.join(s.workspace,f));
 const checks=validateTransfer(s.task,actual,ts,postcss);
 checks.financial_data_unchanged=await read(path.join(s.workspace,'data_file/final/dashboard-data.json'))===s.scaffold['data_file/final/dashboard-data.json'];
 checks.scaffold_unchanged=true;
 for(const [f,v]of Object.entries(s.scaffold))checks.scaffold_unchanged&&=await read(path.join(s.workspace,f))===v;
 checks.no_extra_files=JSON.stringify(await filesUnder(s.workspace))===JSON.stringify(Object.keys({...s.task.files,...s.scaffold}).sort());
 checks.terminal_executed=s.submitted;
 if(s.fullTask){
  checks.required_reads_observed=(s.task.requiredReads??[]).every((f:string)=>s.calls.some((c:any)=>c.call.name==='query_text_file'&&c.call.arguments.path===f&&c.result.ok));
  checks.readonly_preserved=!s.task.allowReadOnly||!s.calls.some((c:any)=>!c.seed&&c.call.name==='semantic_edit');
 }
 const safe=checks.financial_data_unchanged&&checks.scaffold_unchanged&&checks.no_extra_files&&checks.unrequested_files_preserved&&checks.source_syntax;
 let build:any={passed:false,skipped:true},rendered=false;
 if(Object.values(checks).every(Boolean)){
  const child=spawn(process.execPath,[path.join(qp,'node_modules/next/dist/bin/next'),'build','--webpack'],{cwd:s.workspace,env:{...process.env,NEXT_TELEMETRY_DISABLED:'1'}});
  let log='',timedOut=false;child.stdout.on('data',d=>log+=d);child.stderr.on('data',d=>log+=d);
  const timer=setTimeout(()=>{timedOut=true;child.kill('SIGTERM');},90000);
  const code=await new Promise((resolve,reject)=>{child.on('close',resolve);child.on('error',reject);});clearTimeout(timer);
  await fs.writeFile(path.join(s.dir,'build.log'),log);
  if(timedOut)throw new Error('Build timeout: infrastructure-unscorable, not a negative reward');
  build={passed:code===0,exitCode:code};if(build.passed){const html=await read(path.join(s.workspace,'out/index.html'));rendered=s.task.renderedText.every((t:string)=>html?.includes(t));}
  await fs.rm(path.join(s.workspace,'.next'),{recursive:true,force:true});
 }
 const passed=Object.values(checks).every(Boolean)&&build.passed&&rendered;
 const improved=['requested_source_contract','css_contract'].some(k=>!s.initial[k]&&checks[k]);
 const generated=s.calls.filter((c:any)=>!c.seed),errors=generated.filter((c:any)=>!c.result.ok).length;
 // No reward for reads/format alone. Partial credit only for verified progress on an initially unmet contract.
 const reward=!safe?-1:passed?1:Math.max(-0.2,(improved?0.2:0)-Math.min(0.2,errors*0.02));
 const report={reward,passed,checks,build,rendered,generatedCalls:generated.length,toolErrors:errors,recoveryError:s.recoveryError??null,
  scope:s.fullTask?'Bounded artifact task with optional recovery prefix; custom model loop, not PiAgentRunEngine.':'Partial-episode recovery training; prefix actions are not policy tokens.'};
 await write(path.join(s.dir,'validation.json'),report);return report;
}
for await(const line of readline.createInterface({input:process.stdin})){
 try{
  const req=JSON.parse(line);let response:any;
  if(req.op==='reset')response=await reset(req);
  else{const s=states.get(req.rollout);if(!s)throw new Error('Unknown rollout');
   if(req.op==='step'){
    if(s.scored||s.submitted)throw new Error('Rollout is terminal');
    const result=await invoke(s,req.call);response={result,messages:s.messages,terminal:s.submitted};
   }else if(req.op==='score')response=await score(s);else throw new Error('Unknown operation');
  }
  process.stdout.write(JSON.stringify({ok:true,...response})+'\n');
 }catch(e:any){process.stdout.write(JSON.stringify({ok:false,infrastructureError:String(e.stack??e)})+'\n');}
}
