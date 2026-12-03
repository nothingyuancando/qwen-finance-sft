// Persistent JSONL bridge to the current pure production parser. No DB, API key or application import.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const crypto = require('node:crypto');
const [root] = process.argv.slice(2);
if (!root) throw new Error('QUANTPILOT_ROOT required');
const ts = require(path.join(root, 'node_modules/typescript'));
const z = require(path.join(root, 'node_modules/zod')).z;
const source = fs.readFileSync(path.join(root, 'src/lib/domains/finance/query-rewrite-llm.ts'), 'utf8');
const sourceSha256 = crypto.createHash('sha256').update(source).digest('hex');
const ast = ts.createSourceFile('contract.ts', source, ts.ScriptTarget.Latest, true);
const variables = new Set(['queryTimeRangeSchema', 'nullableLiteralEvidenceSchema', 'querySemanticsSchema', 'QUERY_REWRITE_TOOL_NAME', 'QUERY_REWRITE_TOOL']);
const functions = new Set(['normalizeNullableLiteral', 'semanticPrompt', 'rewriteQuantQuerySemanticsWithProvider']);
const chunks = [];
for (const node of ast.statements) {
  if (ts.isVariableStatement(node) && node.declarationList.declarations.some(d => variables.has(d.name.getText(ast)))) chunks.push(node.getText(ast));
  if (ts.isFunctionDeclaration(node) && functions.has(node.name?.text)) chunks.push(node.getText(ast).replace(/^export /, ''));
}
if (chunks.length !== 8) throw new Error('Production parser structure changed; review bridge');
const js = ts.transpileModule(chunks.join('\n'), {compilerOptions: {target: ts.ScriptTarget.ES2022}}).outputText;
const api = new Function('z', 'normalizePiAgentModelId', js + '\nreturn {run:rewriteQuantQuerySemanticsWithProvider,tool:QUERY_REWRITE_TOOL};')(z, x => x);
(async () => {
  for await (const line of readline.createInterface({input: process.stdin})) {
    try {
      const req = JSON.parse(line);
      if (req.op === 'contract') { console.log(JSON.stringify({ok:true,sourceSha256,tool:api.tool})); continue; }
      let modelText = '', usage = null;
      const provider = {name:req.op==='live'?'local-compact-model':'generated-model-output', async *complete(request) {
        if (req.op !== 'live') {
          yield {type:'tool_call_delta',index:0,nameDelta:'emit_query_rewrite_semantics',argumentsDelta:JSON.stringify(req.payload)};
          return;
        }
        const response = await fetch('http://127.0.0.1:18089/v1/chat/completions', {
          method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(60000),
          body:JSON.stringify({model:req.wireModel||'default_model',temperature:0,max_tokens:384,stream:false,
            messages:req.messages??[{role:'system',content:req.system},{role:'user',content:JSON.stringify({
              normalizedQuery:req.query,referenceTime:req.referenceTime,timezone:'Asia/Shanghai'})}],
            tools:request.tools.map(t=>({type:'function',function:{name:t.name,description:t.description,parameters:t.inputSchema}})),
            tool_choice:{type:'function',function:{name:request.toolChoice.name}}})});
        if (!response.ok) throw new Error(`Local model HTTP ${response.status}`);
        const body=await response.json();
        const message=body.choices?.[0]?.message;
        if (!message) throw new Error('Malformed local model response');
        usage=body.usage??null;
        const calls=message.tool_calls??[];
        modelText=calls.length?calls.map(c=>{
          let args=c.function.arguments;
          try { args=JSON.parse(args); } catch { /* preserve invalid arguments for grading */ }
          return '<tool_call>\n'+JSON.stringify({name:c.function.name,arguments:args})+'\n</tool_call>';
        }).join('\n'):(message.content??'');
        if(body.choices[0].finish_reason==='length')return;
        for(const [i,call] of calls.entries())yield {type:'tool_call_delta',index:i,id:call.id,
          nameDelta:call.function.name,argumentsDelta:typeof call.function.arguments==='string'?call.function.arguments:JSON.stringify(call.function.arguments)};
      }};
      const result = await api.run({input:{originalQuery:req.query,normalizedQuery:req.query,
        referenceTime:req.referenceTime,timezone:'Asia/Shanghai',trigger:'primary',signal:new AbortController().signal},
        provider,model:'isolated-parser-lab'});
      console.log(JSON.stringify({ok:true,sourceSha256,result,modelText,usage}));
    } catch (e) { console.log(JSON.stringify({ok:false,error:String(e.message)})); }
  }
})().catch(e => {console.error(e);process.exitCode=1;});
