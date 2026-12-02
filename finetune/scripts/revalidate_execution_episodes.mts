/** Fix the initial whitespace-sensitive CSS assertion, preserving old reports. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
const [qp, output]=process.argv.slice(2);
const require=createRequire(path.join(qp,'package.json'));const postcss=require('postcss');
const p=path.join(output,'summary.json');const summary=JSON.parse(await fs.readFile(p,'utf8'));
await fs.copyFile(p,path.join(output,'summary-before-css-diagnostic.json'),fs.constants.COPYFILE_EXCL);
for(const r of summary.results){
  const dir=path.join(output,r.id);const vpath=path.join(dir,'validation.json');
  const validation=JSON.parse(await fs.readFile(vpath,'utf8'));
  await fs.copyFile(vpath,path.join(dir,'validation-before-css-diagnostic.json'),fs.constants.COPYFILE_EXCL);
  if(r.kind!=='standard'){
    const raw=(await fs.readFile(path.join(dir,'boundaries.jsonl'),'utf8')).trim().split('\n').map(x=>JSON.parse(x));
    const request=raw.find(x=>x.type==='model_request').payload;
    const user=request.messages.find((x:any)=>x.role==='user').content;
    const target=user.match(/背景色改为(#[0-9a-f]+)/i)?.[1].toLowerCase();
    if(!target)throw new Error('Missing user target');
    let value='';
    postcss.parse(await fs.readFile(path.join(dir,'workspace/app/globals.css'),'utf8')).walkRules((rule:any)=>{
      if(rule.parent.type==='root'&&rule.selector.split(',').map((x:string)=>x.trim()).includes('body'))
        rule.walkDecls((d:any)=>{if(['background','background-color'].includes(d.prop))value=d.value.trim().toLowerCase();});
    });
    validation.checks.target_change=value===target;
  }
  if(Object.values(validation.checks).every(Boolean)&&!validation.build.passed){
    const child=spawn(process.execPath,[path.join(qp,'node_modules/next/dist/bin/next'),'build','--webpack'],{cwd:path.join(dir,'workspace'),env:{...process.env,NEXT_TELEMETRY_DISABLED:'1'}});
    let log='';child.stdout.on('data',d=>log+=d);child.stderr.on('data',d=>log+=d);
    const timer=setTimeout(()=>child.kill('SIGTERM'),90000);
    const code=await new Promise(resolve=>child.on('close',resolve));clearTimeout(timer);
    await fs.writeFile(path.join(dir,'workspace/build-revalidated.log'),log);
    validation.build={passed:code===0,exitCode:code};
  }
  validation.passed=Object.values(validation.checks).every(Boolean)&&validation.build.passed;
  validation.validatorVersion='css-ast-v2';
  await fs.writeFile(vpath,JSON.stringify(validation,null,2));
  Object.assign(r,{passed:validation.passed,checks:validation.checks,buildPassed:validation.build.passed});
  console.log(r.id,r.passed);
}
summary.passed=summary.results.filter((r:any)=>r.passed).length;
summary.failureRate=1-summary.passed/summary.n;summary.validatorVersion='css-ast-v2';
await fs.writeFile(p,JSON.stringify(summary,null,2));
