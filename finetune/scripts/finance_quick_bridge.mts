/** Replays frozen responses through QuantPilot's actual quant_api_get + executor. */
import path from 'node:path';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';
const [qp]=process.argv.slice(2);
if(!qp)throw new Error('QuantPilot source path required');
async function load(file:string){const m=await import(pathToFileURL(path.join(qp,file)).href);return m.default??m;}
const {createQuantApiGetTool}=await load('src/lib/domains/finance/agent-tools/quant-api.ts');
const {executePiAgentTool}=await load('src/lib/agent/core/tool-executor.ts');
const base=createQuantApiGetTool();
for await(const line of readline.createInterface({input:process.stdin})){
 try{
  const req=JSON.parse(line);
  if(req.op==='contract'){
   console.log(JSON.stringify({ok:true,tool:{type:'function',function:{name:base.name,description:base.description,parameters:base.inputSchema}}}));continue;
  }
  const snapshot=req.snapshot;
  const expectedPath='/api/v1/quotes/history/'+snapshot.symbol;
  const time={schemaVersion:1,startDate:snapshot.start,endDate:snapshot.end,
    asOf:snapshot.end+'T23:59:59.999+08:00',timezone:'Asia/Shanghai'};
  const tool=createQuantApiGetTool({researchTime:time,maxOutputChars:12000,
   fetchImpl:async(url:any)=>{
    const u=new URL(String(url));
    const allowed=new Set(['period','adjustment','start','end','limit']);
    const good=u.pathname===expectedPath && [...u.searchParams.keys()].every(k=>allowed.has(k))
      && u.searchParams.get('period')==='daily'&&u.searchParams.get('adjustment')==='none'
      && u.searchParams.get('start')===snapshot.start.replaceAll('-','')
      && u.searchParams.get('end')===snapshot.end.replaceAll('-','')
      && u.searchParams.get('limit')==='6';
    return new Response(good?JSON.stringify(snapshot.payload):JSON.stringify({error:'Request outside frozen quick-task contract; use task symbol and limit=6.'}),
      {status:good?200:422,headers:{'Content-Type':'application/json'}});
   }});
  const executed=await executePiAgentTool({tool,toolCall:{id:'call',name:'quant_api_get',arguments:JSON.stringify(req.arguments)},
   turn:1,runId:'finance-quick',operationId:'finance-quick',signal:new AbortController().signal,
   now:Date.now,commitWorkspaceMutation:async(_id:string,commit:any)=>commit()});
  console.log(JSON.stringify({ok:true,result:executed.result}));
 }catch(e:any){console.log(JSON.stringify({ok:false,error:String(e.stack??e)}));}
}
