// Run the current production adapter function with fixture provider events.
// No application import, HTTP requests, credentials, resolver, or database.
const fs = require('fs');
const path = require('path');
const [root, data, output] = process.argv.slice(2);
if (!root || !data || !output) throw new Error('Usage: node script QUANTPILOT DATA_JSONL OUTPUT_JSON');
if (fs.existsSync(output)) throw new Error('Output exists');
const ts = require(path.join(root, 'node_modules/typescript'));
const z = require(path.join(root, 'node_modules/zod')).z;
const source = fs.readFileSync(path.join(root, 'src/lib/domains/finance/query-rewrite-llm.ts'), 'utf8');
const ast = ts.createSourceFile('contract.ts', source, ts.ScriptTarget.Latest, true);
const variables = new Set(['queryTimeRangeSchema', 'nullableLiteralEvidenceSchema', 'querySemanticsSchema', 'QUERY_REWRITE_TOOL_NAME', 'QUERY_REWRITE_TOOL']);
const functions = new Set(['normalizeNullableLiteral', 'semanticPrompt', 'rewriteQuantQuerySemanticsWithProvider']);
const chunks = [];
for (const node of ast.statements) {
  if (ts.isVariableStatement(node) && node.declarationList.declarations.some(d => variables.has(d.name.getText(ast)))) chunks.push(node.getText(ast));
  if (ts.isFunctionDeclaration(node) && functions.has(node.name?.text)) chunks.push(node.getText(ast).replace(/^export /, ''));
}
if (chunks.length !== 8) throw new Error('Contract structure changed; review extractor');
const js = ts.transpileModule(chunks.join('\n'), {compilerOptions: {target: ts.ScriptTarget.ES2022}}).outputText;
const run = new Function('z', 'normalizePiAgentModelId', js + '\nreturn rewriteQuantQuerySemanticsWithProvider;')(z, x => x);
const rows = fs.readFileSync(data, 'utf8').trim().split('\n').map(JSON.parse);
(async () => {
  let accepted = 0, invalidRejected = 0;
  for (const row of rows) {
    const input = {...JSON.parse(row.messages[1].content), originalQuery:row._meta.query,
      normalizedQuery:row._meta.query, trigger:'primary', signal:new AbortController().signal};
    const args = row.messages.at(-1).tool_calls[0].function.arguments;
    for (const invalid of [false, true]) {
      const payload = structuredClone(args);
      if (invalid) delete payload.targetCandidates;
      const provider = {name:'fixture-provider', async *complete(request) {
        if (request.toolChoice.name !== 'emit_query_rewrite_semantics') throw new Error('Wrong forced tool');
        yield {type:'tool_call_delta', index:0, nameDelta:'emit_query_rewrite_semantics', argumentsDelta:JSON.stringify(payload)};
      }};
      const result = await run({input, provider, model:'fixture-model'});
      if (invalid) invalidRejected += result.ok === false;
      else accepted += result.ok === true;
    }
  }
  const report = {scope:'Current production adapter source, fixture events; not live HTTP/model/resolver E2E',
    samples:rows.length, accepted, invalidRejected};
  fs.mkdirSync(path.dirname(output), {recursive:true});
  fs.writeFileSync(output, JSON.stringify(report, null, 2), {flag:'wx'});
  console.log(report);
  if (accepted !== rows.length || invalidRejected !== rows.length) process.exitCode = 1;
})().catch(e => {console.error(e); process.exitCode=1;});
