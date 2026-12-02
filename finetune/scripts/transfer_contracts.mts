/** Bounded contract validation. Formatting differences are ignored; source/financial structure is protected. */
export function sourceTree(source:string,ts:any){
 const root=ts.createSourceFile('fixture.tsx',source,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
 function visit(node:any):any {
  if(ts.isParenthesizedExpression(node))return visit(node.expression);
  const children:any[]=[];ts.forEachChild(node,(child:any)=>{children.push(visit(child));});
  return [node.kind,ts.isIdentifier(node)||ts.isStringLiteral(node)||ts.isNumericLiteral(node)||ts.isJsxText(node)?String(node.text).trim().replace(/\s+/g,' '):null,children];
 }
 return {syntax:root.parseDiagnostics.length===0,tree:JSON.stringify(visit(root))};
}
export function cssTree(source:string,postcss:any){
 function visit(node:any):any {
  if(node.type==='comment')return null;
  if(node.type==='decl')return [node.prop.toLowerCase(),node.value.trim().replace(/\s+/g,' '),!!node.important];
  const children=(node.nodes??[]).map(visit).filter((n:any)=>n!==null);
  if(node.type==='rule')children.sort((a:any,b:any)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
  return [node.type,node.selector?.trim(),node.name,node.params?.toLowerCase().replace(/\bscreen\s+and\s*/g,'').replace(/\s+/g,''),children];
 }
 return JSON.stringify(visit(postcss.parse(source)));
}
export function validateTransfer(task:any,actual:any,ts:any,postcss:any){
 const checks:any={source_syntax:true,requested_source_contract:true,css_contract:true,unrequested_files_preserved:true};
 for(const [file,expected] of Object.entries(task.expectedFiles)){
  const value=actual[file];if(typeof value!=='string'){checks.requested_source_contract=false;continue;}
  if(file.endsWith('.tsx')){
   const got=sourceTree(value,ts),want=sourceTree(expected as string,ts);checks.source_syntax&&=got.syntax;
   if(got.tree!==want.tree)checks.requested_source_contract=false;
  }else if(file.endsWith('.css')){
   try{if(cssTree(value,postcss)!==cssTree(expected as string,postcss))checks.css_contract=false;}catch{checks.source_syntax=false;checks.css_contract=false;}
  }
  if(task.files[file]===expected){
   if(file.endsWith('.tsx'))checks.unrequested_files_preserved&&=sourceTree(value,ts).tree===sourceTree(expected as string,ts).tree;
   else if(file.endsWith('.css')){try{checks.unrequested_files_preserved&&=cssTree(value,postcss)===cssTree(expected as string,postcss);}catch{checks.unrequested_files_preserved=false;}}
  }
 }
 return checks;
}
