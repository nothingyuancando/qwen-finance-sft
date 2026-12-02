/** Lock reachable runtime sources; ignore unrelated dirty work in the host project. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
const [root,output]=process.argv.slice(2);
const require=createRequire(path.join(root,'package.json')),ts=require('typescript');
const config=ts.readConfigFile(path.join(root,'tsconfig.json'),ts.sys.readFile);
const parsed=ts.parseJsonConfigFileContent(config.config,ts.sys,root);
const entries=['src/lib/agent/pi/run-engine.ts','src/lib/agent/tools/semantic-edit.ts','src/lib/agent/tools/structured-read.ts','src/lib/agent/tools/submit-result.ts','src/lib/services/pi-agent-prompts.ts','src/lib/agent/providers/openai-compatible.ts'];
const seen=new Set<string>(),queue=entries.map(p=>path.join(root,p));
while(queue.length){
 const file=queue.pop()!;if(seen.has(file)||file.includes('/node_modules/'))continue;seen.add(file);
 const source=ts.createSourceFile(file,await fs.readFile(file,'utf8'),ts.ScriptTarget.Latest,true);
 for(const node of source.statements){
  if(!(ts.isImportDeclaration(node)||ts.isExportDeclaration(node))||!node.moduleSpecifier||!ts.isStringLiteral(node.moduleSpecifier)||node.isTypeOnly)continue;
  if(ts.isImportDeclaration(node)&&node.importClause?.isTypeOnly)continue;
  const clause=node.importClause;
  if(clause&&!clause.name&&clause.namedBindings&&ts.isNamedImports(clause.namedBindings)&&clause.namedBindings.elements.every((e:any)=>e.isTypeOnly))continue;
  const resolved=ts.resolveModuleName(node.moduleSpecifier.text,file,parsed.options,ts.sys).resolvedModule?.resolvedFileName;
  if(resolved&&resolved.startsWith(root)&&!resolved.includes('/node_modules/')&&!resolved.endsWith('.d.ts'))queue.push(resolved);
 }
}
seen.add(path.join(root,'src/lib/domains/finance/agent-tools/dashboard-spec.test.ts'));
const hashes:any={},dirtyRuntime=[];
for(const file of [...seen].sort()){
 const rel=path.relative(root,file),bytes=await fs.readFile(file);hashes[rel]=createHash('sha256').update(bytes).digest('hex');
 try{const head=execFileSync('git',['show',`HEAD:${rel}`],{cwd:root,stdio:['ignore','pipe','ignore']});if(!bytes.equals(head))dirtyRuntime.push(rel);}catch{dirtyRuntime.push(rel);}
}
const manifest={repository:'https://github.com/nothingyuancando/QuantPilot.git',revision:execFileSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8'}).trim(),
 package_lock_sha256:createHash('sha256').update(await fs.readFile(path.join(root,'package-lock.json'))).digest('hex'),
 node:process.version,runtime_source_files:hashes,dirty_runtime_sources:dirtyRuntime,
 coverage:'Static runtime import/export closure plus fixture source; npm dependency identity is package-lock.json. Dynamic external services are outside this fixture harness.'};
await fs.writeFile(output,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({runtimeFiles:seen.size,dirtyRuntime,revision:manifest.revision}));
