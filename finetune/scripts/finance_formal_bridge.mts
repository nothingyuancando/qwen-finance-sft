/** Fixed-response transport through the production QuantPilot quant API validator. */
import path from 'node:path';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';
const [qp]=process.argv.slice(2);
async function load(f:string){const m=await import(pathToFileURL(path.join(qp,f)).href);return m.default??m;}
const {createQuantApiGetTool}=await load('src/lib/domains/finance/agent-tools/quant-api.ts');
const {executePiAgentTool}=await load('src/lib/agent/core/tool-executor.ts');
const base=createQuantApiGetTool();
for await(const line of readline.createInterface({input:process.stdin})){
 try{
  const req=JSON.parse(line);
  if(req.op==='contract'){
   console.log(JSON.stringify({ok:true,tool:{type:'function',function:{name:base.name,
    description:base.description,parameters:base.inputSchema}}}));continue;
  }
  const tool=createQuantApiGetTool({maxOutputChars:4096,fetchImpl:async(raw:any)=>{
    const u=new URL(String(raw));
    const query=Object.fromEntries(u.searchParams);
    const match=req.snapshots.find((s:any)=>s.path===u.pathname&&
      Object.keys(query).length===Object.keys(s.query).length&&
      Object.entries(s.query).every(([k,v])=>query[k]===String(v)));
    return new Response(JSON.stringify(match?match.payload:{error:'Request not recorded in this task. Follow task symbols, data kinds and query contract; do not guess paths.'}),
      {status:match?200:422,headers:{'Content-Type':'application/json'}});
   }});
  const executed=await executePiAgentTool({tool,toolCall:{id:'api',name:'quant_api_get',arguments:JSON.stringify(req.arguments)},
    turn:1,runId:'formal-finance',operationId:'read-snapshot',signal:new AbortController().signal,
    now:Date.now,commitWorkspaceMutation:async(_id:string,commit:any)=>commit()});
  console.log(JSON.stringify({ok:true,result:executed.result}));
 }catch(e:any){console.log(JSON.stringify({ok:false,error:String(e.stack??e)}));}
}
