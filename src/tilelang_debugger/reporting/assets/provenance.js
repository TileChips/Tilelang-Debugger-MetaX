R.provenance=(view,p,data)=>{
 if(!data||data.status!=='captured'){R.note(view,'Layered provenance was not captured. Add --ir-provenance to save three IR checkpoints.');return;}
 const explicit=R.irSelection?.key===p.key,selected=new Set(explicit?R.irSelection.ids:(data.point_links[p.id]?.source_ids||[])),selector=R.el('select'),layer=R.el('select');
 selector.setAttribute('aria-label','Source tile operation');layer.setAttribute('aria-label','Provenance level');
 for(const op of data.operations)R.option(selector,op.id,`L${op.line} · ${op.kind} · ${op.source}`);
 for(const [key,label] of [['tile','1 · Before tile expansion'],['expanded','2 · Immediately after LowerTileOp'],['device','3 · Final device IR']])R.option(layer,key,label);
 const preferred=data.operations.find(o=>selected.has(o.id));if(preferred)selector.value=preferred.id;else if(explicit){R.option(selector,'','No confirmed operation link for this writeback');selector.value='';}
 const controls=R.el('div',undefined,'ir-controls');controls.append(selector,layer);view.append(controls);
 const details=R.el('div');view.append(details);
 const show=()=>{
  details.replaceChildren();const op=data.operations.find(o=>o.id===selector.value);if(!op){R.empty(details,'No associated operation is selected. Browse other operations above without assuming they belong to this writeback.');return;}
  const stage=op.stages[layer.value];
  details.append(R.el('p',`${op.id} · ${op.function} · L${op.line} · ${{related:'Relationship evidence',unmapped:'Unmapped'}[stage.status]||R.status(stage.status)}`,'note'));
  const files=R.el('select');files.setAttribute('aria-label','IR checkpoint');
  for(const v of stage.views)R.option(files,v.file,v.file);
  if(stage.views.length>1)details.append(files);
  const content=R.el('div');details.append(content);
  const showFile=()=>{
   content.replaceChildren();const v=stage.views.find(v=>v.file===files.value),doc=data.documents[v?.file];
   if(!doc){R.empty(content,'Full IR was not saved at this checkpoint.');return;}
   const marks=new Map(v.highlights.map(h=>[h.line,h.kind])),meta=new Set(doc.metadata_lines),lines=doc.text.split('\n');
   const bar=R.el('div',undefined,'ir-legend');
   bar.append(R.el('span','Blue: direct source association','ir-key-linked'),R.el('span','Amber: final-stage relationship evidence','ir-key-related'));
   const jump=R.el('button','Jump to highlight');jump.disabled=!marks.size;bar.append(jump);content.append(bar);
   R.note(content,`${v.file} · Full kernel · ${marks.size} highlighted lines (original IR line numbers)`);
   if(!marks.size)R.note(content,stage.status==='unmapped'?'No confirmed associated lines; the full kernel is shown below.':'Existing evidence cannot uniquely locate lines in the full IR; no highlights are shown at this level.');
   if(doc.location_error)R.note(content,'Line matching is not supported for this IR text format; the full text remains available.');
   const code=R.el('div',undefined,'ir-code');code.setAttribute('role','region');code.setAttribute('aria-label','Full kernel IR');code.tabIndex=0;
   lines.forEach((text,i)=>{
    const n=i+1;if(meta.has(n))return;
    const row=R.el('div',undefined,`ir-line${marks.has(n)?' ir-line-'+marks.get(n):''}`);row.dataset.line=n;
    row.append(R.el('span',String(n),'ir-number'),R.el('span',text||' ','ir-text'));code.append(row);
   });content.append(code);
   jump.onclick=()=>{const first=code.querySelector('.ir-line-linked,.ir-line-related');if(first){code.scrollTop=first.offsetTop-80;code.focus({preventScroll:true});}};
   if(meta.size){const fold=R.el('details');fold.append(R.el('summary',`Attached metadata (${meta.size} lines, collapsed by default)`),R.el('pre',lines.filter((_,i)=>meta.has(i+1)).join('\n')));content.append(fold);}
  };
  files.onchange=showFile;showFile();
  R.note(details,'Final-stage highlights show partial provenance or relationship evidence, not all instructions of an operation. Shared synchronization and fused nodes can involve multiple operations.');
 };
 selector.onchange=show;layer.onchange=show;show();
 const observations=data.observations.filter(o=>o.point===p.id);
 if(observations.length){const d=R.el('details');d.append(R.el('summary','Observation and preceding-write evidence'));R.note(d,'Lexical read/write relationships traced by storage identity retain branch and loop conditions. They do not prove an execution path or assign a before-statement observation to a later operation.');d.append(R.el('pre',JSON.stringify(observations,undefined,2)));view.append(d);}
 for(const reason of data.limitations)R.note(view,reason);
};
