R.compiler=(host,p)=>{
 if(p.compile===null){R.empty(host,'This point is not associated with an executed compilation.');return;}
 const options=R.el('div',undefined,'compiler-options'),version=R.el('select'),stage=R.el('select');
 version.setAttribute('aria-label','Compilation version');stage.setAttribute('aria-label','Compilation stage');
 R.option(version,'baseline','Baseline · Uninstrumented');R.option(version,'instrumented','Instrumented · Instrumented');
 for(const [k,l] of [['provenance','Layered tile provenance'],['frontend','Frontend IR'],['device','Final device IR'],...(R.model.run.backend==='maca'?[['inferred','After LayoutInference'],['expanded','After LowerTileOp'],['code','MACA device code']]:[['cuda','CUDA']]),['settings','Compilation settings']])R.option(stage,k,l);
 if(R.model.run.backend==='maca')stage.value='frontend';
 options.append(version,stage);host.append(options);const view=R.el('div');host.append(view);
 const draw=()=>{
  view.replaceChildren();
  const entry=R.model.compiler.find(c=>c.compile===p.compile && c.mode===version.value);
  if(R.model.run.backend==='maca' && entry?.source_links){
   const all=entry.source_links.stages;
   const stages=stage.value==='provenance'?Object.entries(all):[[stage.value,all[stage.value]||[]]];
   for(const [name,rows] of stages){
    const hits=rows.filter(row=>row.line<=p.line && p.line<=(row.end_line||row.line));
    if(hits.length){
     view.append(R.el('h3',name+' · native source span · L'+p.line));
     for(const hit of hits){
      if(hit.ir_lines?.length)R.note(view,'IR lines: '+hit.ir_lines.join(', '));
      view.append(R.el('pre',hit.ir));
     }
    }
   }
   if(stage.value==='provenance'){
    if(!view.childElementCount)R.note(view,'No native IR span recorded for this source line.');
    return;
   }
  }
  if(stage.value==='provenance'){R.provenance(view,p,entry?.provenance);return;}
  let content=entry?.[stage.value];
  if(content===undefined && stage.value==='code')content=entry?.cuda;
  if(content===undefined && (stage.value==='inferred'||stage.value==='expanded') && entry?.provenance?.snapshots){
   const needle=stage.value==='inferred'?'tile':'expanded';
   const hit=Object.entries(entry.provenance.snapshots).find(([k])=>k.includes(needle));
   if(hit)content=hit[1];
  }
  view.append(R.el('pre',content===undefined?'Not exported':typeof content==='string'?content:JSON.stringify(content,null,2)));
 };
 version.onchange=stage.onchange=draw;draw();R.note(host,`Compile ${p.compile} · Baseline and instrumented provenance are saved separately.`);
};
R.init();
