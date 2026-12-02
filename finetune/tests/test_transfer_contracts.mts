import assert from 'node:assert/strict';
import path from 'node:path';
import {createRequire} from 'node:module';
import {transferTasks} from '../scripts/transfer_tasks.mts';
import {validateTransfer} from '../scripts/transfer_contracts.mts';
const require=createRequire(path.join(process.argv[2],'package.json')),ts=require('typescript'),postcss=require('postcss');
const tasks=transferTasks();assert.equal(tasks.length,16);assert.equal(new Set(tasks.map(t=>t.user)).size,16);
for(const task of tasks){
 assert.ok(Object.values(validateTransfer(task,task.expectedFiles,ts,postcss)).every(Boolean),task.id);
 const changed={...task.expectedFiles,'app/page.tsx':task.expectedFiles['app/page.tsx'].replace(/17\.25|23\.45/,'999.99')};
 assert.equal(validateTransfer(task,changed,ts,postcss).requested_source_contract,false);
 const noOp=validateTransfer(task,task.files,ts,postcss);
 assert.equal(Object.values(noOp).every(Boolean),task.allowReadOnly);
 if(task.family==='mobile_scope'){
  const wrong={...task.expectedFiles,'app/globals.css':task.expectedFiles['app/globals.css'].replace(/@media \(max-width: \d+px\) \{ (\.[\w-]+) \{ gap: 12px; border-radius: 9px; \} \}/,'$1 { gap: 12px; border-radius: 9px; }')};
  assert.equal(validateTransfer(task,wrong,ts,postcss).css_contract,false);
 }
}
console.log('16 transfer contracts: expected artifacts pass; frozen numbers, scope and no-op negatives checked');
