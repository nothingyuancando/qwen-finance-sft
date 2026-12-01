/** Real local inference through QuantPilot production parser; no project creation.
 * Run from QuantPilot with its tsx loader. Symbol resolver is an explicit fixture.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const [quantpilot, regression, output] = process.argv.slice(2);
if (!quantpilot || !regression || !output) throw new Error('Need QUANTPILOT REGRESSION_JSONL OUTPUT');
try { await fs.access(output); throw new Error('Output exists'); }
catch (error: any) { if (error.code !== 'ENOENT') throw error; }
async function source(relative: string) {
  const m = await import(pathToFileURL(path.join(quantpilot, relative)).href);
  return m.default ?? m;
}
const { rewriteQuantQuery } = await source('src/lib/domains/finance/query-rewrite.ts');
const { rewriteQuantQuerySemanticsWithProvider } = await source('src/lib/domains/finance/query-rewrite-llm.ts');
const { OpenAICompatibleProvider } = await source('src/lib/agent/providers/openai-compatible.ts');
const baseUrl = 'http://127.0.0.1:18089/v1';
// MLX binds the CLI adapter only to default_model. A raw filesystem model ID
// would reload the bare base model without the CLI adapter.
const wireModel = 'default_model';
const transport = new OpenAICompatibleProvider({apiKey:'local-shadow-fixture', baseUrl,
  maxRetries:0, maxToolCalls:1, maxToolArgumentChars:8000, maxRequestBytes:64000});
// Production's model registry does not yet contain this candidate ID. Keep the
// injection confined to this script and record logical/wire identities separately.
const provider = {name:'isolated-local-8b', complete(request: any) {
  return transport.complete({...request, model:wireModel});
}};
const fixtures: Record<string, [string, string, string, string]> = {
  '600036':['600036','招商银行','SH','stock'], '招商银行':['600036','招商银行','SH','stock'],
  '601166':['601166','兴业银行','SH','stock'], '顺丰控股':['002352','顺丰控股','SZ','stock'],
  '沪深300':['000300','沪深300','SH','index'], '510300':['510300','沪深300ETF','SH','etf'],
  '中证500':['000905','中证500','SH','index'], '中证500指数':['000905','中证500','SH','index'],
};
const resolver = async (query: string) => {
  const entry = fixtures[query];
  return {results:entry ? [{query, symbol:entry[0], name:entry[1], market:entry[2],
    asset_type:entry[3], secid:`${entry[2] === 'SH' ? '1':'0'}.${entry[0]}`, source:'isolated-fixture'}] : []};
};
const data = (await fs.readFile(regression,'utf8')).trim().split('\n').map(x => JSON.parse(x));
const results = [];
for (const index of [8, 16, 20, 1, 6, 4]) {
  const row = data[index];
  let semantic: any;
  const start = performance.now();
  try {
    const result = await rewriteQuantQuery(row._meta.query, {
      now:new Date('2026-12-01T10:00:00+08:00'), llmTimeoutMs:15000, resolver,
      semanticRewriter:async (input: any) => {
        semantic = await rewriteQuantQuerySemanticsWithProvider({input, provider});
        return semantic;
      },
    });
    const record = {index, query:row._meta.query, semanticAccepted:semantic?.ok === true,
      status:result.status, applied:result.execution.llm.applied,
      expected:row.messages.at(-1).tool_calls[0].function.arguments,
      semantic, result, elapsedSeconds:(performance.now()-start)/1000};
    results.push(record);
    console.log(JSON.stringify({index, semanticAccepted:record.semanticAccepted, status:record.status, applied:record.applied}));
  } catch (error: any) {
    results.push({index, query:row._meta.query, error:String(error.message), elapsedSeconds:(performance.now()-start)/1000});
  }
}
const report = {
  scope:'Actual MLX HTTP inference + production provider/parser/guardrails; fixture symbol resolver. No app HTTP auth, gateway, market fetch, project creation or full research.',
  wireModel, adapter:'qwen3-8b-quantpilot-v2-short64', baseUrl,
  logicalIdentityCaveat:'Candidate absent from production model registry; per-request wire model override only in this script.',
  sourceSha256:createHash('sha256').update(await fs.readFile(path.join(quantpilot,'src/lib/domains/finance/query-rewrite-llm.ts'))).digest('hex'),
  samples:results.length, semanticAccepted:results.filter((x:any)=>x.semanticAccepted).length,
  applied:results.filter((x:any)=>x.applied).length, results,
};
await fs.mkdir(path.dirname(output), {recursive:true});
await fs.writeFile(output,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({samples:report.samples,semanticAccepted:report.semanticAccepted,applied:report.applied}));
if (report.semanticAccepted !== report.samples) process.exitCode = 1;
