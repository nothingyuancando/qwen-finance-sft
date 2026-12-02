/** Artifact checks fixed before model sampling; no string matching on whitespace. */
export function validateArtifacts(task:any,page:string,css:string,ts:any,postcss:any) {
  const ast=(source:string)=>ts.createSourceFile('page.tsx',source,ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
  function tree(n:any):any {
    if(ts.isParenthesizedExpression(n))return tree(n.expression);
    const children:any[]=[];ts.forEachChild(n,(c:any)=>{children.push(tree(c));});
    const text=ts.isIdentifier(n)||ts.isStringLiteral(n)||ts.isNumericLiteral(n)||ts.isJsxText(n)?String(n.text).trim().replace(/\s+/g,' '):undefined;
    return [n.kind,text,children];
  }
  const hasPageEdit=task.edits.some((e:any)=>e.path==='app/page.tsx');
  const expectedPage=hasPageEdit?task.files['app/page.tsx'].replace('冻结研究摘要',task.title):task.files['app/page.tsx'];
  const source=ast(page);
  const pagePreserved=JSON.stringify(tree(source))===JSON.stringify(tree(ast(expectedPage)));
  function canonical(n:any):any {
    if(n.type==='comment')return null;
    return [n.type,n.selector?.trim(),n.name,n.params?.replace(/\s+/g,''),n.prop?.toLowerCase(),n.value?.trim().replace(/\s+/g,' '),n.important??false,
      n.nodes?.map(canonical).filter((n:any)=>n!==null)];
  }
  let cssPrefix=false,styleCorrect=false,protectedStyle=false,cssSyntax=true,boundaryCorrect=true;
  try{
    const root=postcss.parse(css),before=postcss.parse(task.files['app/globals.css']);
    const nodes=root.nodes.filter((n:any)=>n.type!=='comment');
    const originals=before.nodes.filter((n:any)=>n.type!=='comment');
    cssPrefix=JSON.stringify(nodes.slice(0,originals.length).map(canonical))===JSON.stringify(originals.map(canonical));
    function styles(sheet:any,width:number,selector:string){
      const result:any={},priorities:any={};
      function visit(parent:any,active=true){for(const n of parent.nodes??[]){
        if(n.type==='atrule'){
          const conditions=[...n.params.matchAll(/(min|max)-width\s*:\s*(\d+)px/g)];
          if(n.name!=='media'||!conditions.length)throw new Error('Unsupported appended CSS construct');
          const enabled=conditions.every((m:any)=>m[1]==='min'?width>=Number(m[2]):width<=Number(m[2]));
          visit(n,active&&enabled);
        }else if(n.type==='rule'&&active&&n.selector.split(',').map((s:string)=>s.trim()).includes(selector)){
          for(const d of n.nodes??[])if(d.type==='decl'){
            const key=d.prop.toLowerCase(),priority=d.important?1:0;
            if(priority>=(priorities[key]??0)){result[key]=d.value.trim().replace(/\s+/g,' ');priorities[key]=priority;}
          }
        }
      }}visit(sheet);return result;
    }
    const desktop=styles(root,1280,task.selector),expected=styles(before,1280,task.selector);
    if(task.edits.some((e:any)=>e.path==='app/globals.css'))Object.assign(expected,{gap:`${task.gap}px`,'border-radius':`${task.radius}px`});
    styleCorrect=JSON.stringify(desktop)===JSON.stringify(expected);
    protectedStyle=JSON.stringify(styles(root,480,task.selector))===JSON.stringify(styles(before,480,task.selector))
      &&['body','.risk-notice'].every(s=>[480,1280].every(w=>JSON.stringify(styles(root,w,s))===JSON.stringify(styles(before,w,s))));
    if(task.breakpoint)for(const width of [task.breakpoint-1,task.breakpoint]){
      const expectedAtWidth=styles(before,width,task.selector);
      if(width>=task.breakpoint&&task.edits.some((e:any)=>e.path==='app/globals.css'))Object.assign(expectedAtWidth,{gap:`${task.gap}px`,'border-radius':`${task.radius}px`});
      if(JSON.stringify(styles(root,width,task.selector))!==JSON.stringify(expectedAtWidth))boundaryCorrect=false;
    }
    // Appended rules may affect only the requested selector and properties.
    for(const n of nodes.slice(originals.length)){
      if(!task.edits.some((e:any)=>e.path==='app/globals.css'))protectedStyle=false;
      const inspect=(rule:any)=>{
        if(rule.selector?.trim()!==task.selector)protectedStyle=false;
        for(const d of rule.nodes??[])if(d.type!=='decl'||!['gap','border-radius'].includes(d.prop))protectedStyle=false;
      };
      if(n.type==='rule')inspect(n);
      else if(n.type==='atrule')n.walkRules(inspect);
      else protectedStyle=false;
    }
  }catch{cssSyntax=false;}
  return {page_structure_and_financial_content:pagePreserved,original_css_preserved:cssPrefix,
    desktop_style_correct:styleCorrect,mobile_and_unrelated_styles_preserved:protectedStyle,
    source_syntax:source.parseDiagnostics.length===0&&cssSyntax,
    ...(task.breakpoint?{requested_breakpoint_correct:boundaryCorrect}:{})};
}
