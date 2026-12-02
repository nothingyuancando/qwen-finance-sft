/** Pure CSS/evidence check, not browser automation or screenshot QA. */
import assert from 'node:assert/strict';
import path from 'node:path';
import fs from 'node:fs/promises';
import {createRequire} from 'node:module';
const require=createRequire(path.join(process.argv[2],'package.json')),postcss=require('postcss');
const root=path.resolve(path.dirname(new URL(import.meta.url).pathname),'../..');
const bundle=JSON.parse(await fs.readFile(path.join(root,'demo/execution/evidence.json'),'utf8'));
const c=bundle.cases[0];
function gap(css:string,width:number){let value='';postcss.parse(css).walkRules((r:any)=>{
 if(r.selector!==c.base.selector)return;
 let active=true;for(let p=r.parent;p&&p.type!=='root';p=p.parent)if(p.type==='atrule'){
  for(const m of p.params.matchAll(/(min|max)-width\s*:\s*(\d+)px/g))active&&=m[1]==='min'?width>=Number(m[2]):width<=Number(m[2]);
 }
 if(active)r.walkDecls('gap',(d:any)=>{value=d.value;});
});return value;}
assert.notEqual(gap(c.base.preview.css,480),gap(c.adapter.preview.css,480));
assert.equal(gap(c.base.preview.css,1280),gap(c.adapter.preview.css,1280));
assert.equal(c.base.passed,false);assert.equal(c.adapter.passed,true);
console.log('Real snapshot CSS: mobile differs, desktop target matches; this is not a visual browser check.');
