import assert from 'node:assert/strict';
import path from 'node:path';
import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
import {makeTasks} from '../scripts/execution_tasks_v2.mts';
import {validateArtifacts} from '../scripts/execution_validator_v2.mts';
const require=createRequire(path.join(process.argv[2],'package.json'));
const ts=require('typescript'),postcss=require('postcss');
const tasks=makeTasks();
assert.equal(tasks.length,48);
if(process.argv[3])tasks.push(...JSON.parse(await fs.readFile(process.argv[3],'utf8')));
assert.equal(new Set(tasks.map(t=>t.id)).size,tasks.length);
const trainInputs=new Set(tasks.filter(t=>t.split==='train').map(t=>JSON.stringify([t.user,t.files])));
for(const t of tasks.filter(t=>t.split!=='train'))assert.ok(!trainInputs.has(JSON.stringify([t.user,t.files])));
for(const task of tasks){
  let page=task.files['app/page.tsx'],css=task.files['app/globals.css'];
  for(const edit of task.edits){
    if(edit.path.endsWith('.tsx'))page=page.replace('冻结研究摘要',task.title);
    else css+=edit.replacement+'\n';
  }
  const check=(p=page,c=css)=>validateArtifacts(task,p,c,ts,postcss);
  assert.ok(Object.values(check()).every(Boolean),task.id);
  assert.equal(check(page.replace('12.34','99.99')).page_structure_and_financial_content,false);
  assert.equal(check(page.replace('export default async','export default')).page_structure_and_financial_content,false);
  if(task.edits.some((e:any)=>e.path.endsWith('.css'))){
    const wrongCss=task.files['app/globals.css']+`${task.selector} { gap: ${task.gap}px; border-radius: ${task.radius}px; }\n`;
    assert.equal(check(page,wrongCss).desktop_style_correct,true);
    assert.equal(check(page,wrongCss).mobile_and_unrelated_styles_preserved,false);
    assert.equal(check(page,css+'.risk-notice { font-size: 99px; }').mobile_and_unrelated_styles_preserved,false);
    if(task.breakpoint){
      const offByOne=css.replace(`min-width: ${task.breakpoint}px`,`min-width: ${task.breakpoint+1}px`);
      assert.equal(check(page,offByOne).desktop_style_correct,true);
      assert.equal(check(page,offByOne).mobile_and_unrelated_styles_preserved,true);
      assert.equal(check(page,offByOne).requested_breakpoint_correct,false);
    }
  }
}
console.log(`${tasks.length} task expectations and negative invariant checks passed`);
