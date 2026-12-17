// Saved output diagnosis is independent of intermediate point filters.
R.resultLabel=s=>({matched:'Matches reference',mismatch:'Reference differences found',nonfinite_found:'NaN/Inf found',no_nonfinite_found:'No NaN/Inf found (does not establish numeric correctness)',empty:'Empty tensor',unique_cta:'Unique CTA',multiple_ctas:'Multiple CTAs',atomic_contributors:'Atomic contributors',incomplete:'Incomplete',no_observed_writer:'No observed writer',not_collected:'Not collected',not_analyzed:'Not analyzed'})[s]||R.status(s);
R.jumpWriteback=(candidate,tab)=>{
 const p=R.model.points.find(p=>p.key===candidate.point_key);if(!p)return;
 document.getElementById('launch-filter').value=String(p.launch);
 document.getElementById('point-search').value='';
 R.select(p);R.filters={block:R.show(candidate.block)};
 R.irSelection={key:p.key,ids:candidate.ir_source_ids};
 R.tab=tab;R.renderDetail();
 document.getElementById('workspace').scrollIntoView({behavior:'smooth',block:'start'});
};
R.results=()=>{
 const host=document.getElementById('results'),entries=R.model.locations||[];host.replaceChildren();
 host.append(R.el('h2','Output tensor diagnostics'));
 if(!entries.length){
  const output=R.model.analysis.result?.output;
  if(R.model.run.backend==='maca' && output){
   host.append(R.badge(R.resultLabel(output.outcome),output.anomalies?'warn':'good'));
   R.note(host,`${output.anomalies} / ${output.elements} anomalous elements · atol=${output.atol}, rtol=${output.rtol} · Maximum absolute error: ${R.show(output.max_abs_error)}`);
   if(output.anomalies)R.table(host,[['Coordinates',e=>e.coordinates],['Actual',e=>e.actual],['Reference',e=>e.expected],['Reason',e=>e.reason]],output.preview);
  }else{
   R.note(host,'No output diagnosis attached. Run locate, then use report --location <directory>; repeat the option for multiple diagnoses.');
  }
  return;
 }
 const label=R.el('label','Tensor / Launch '),select=R.el('select');select.id='result-selector';
 entries.forEach(e=>{const r=e.result,t=r.target;R.option(select,e.id,`#${Number(e.id)+1} · Launch ${t.launch} · ${t.name} (${t.id}) · ${R.resultLabel(r.outcome)}`);});label.append(select);host.append(label);
 const detail=R.el('div');host.append(detail);
 const draw=()=>{
  detail.replaceChildren();const entry=entries.find(e=>e.id===select.value),r=entry.result,t=r.target;
  const anomalyClass=r.anomalies>0?'result-anomaly':'';
  const stats=R.el('div',undefined,'stats');for(const [text,cls] of [
   [R.resultLabel(r.outcome),anomalyClass],
   [`Shape ${R.show(t.shape)} · ${t.dtype}`,''],
   [`${r.anomalies} / ${r.elements} anomalous elements`,anomalyClass],
   [`Writeback coverage: ${r.writeback_coverage?R.status(r.writeback_coverage.coverage):'Not collected'}`,r.writeback_coverage&&r.writeback_coverage.coverage!=='complete'?'result-warning':'']
  ])stats.append(R.el('span',text,`stat ${cls}`));detail.append(stats);
  const fold=R.el('details');fold.id='result-comparison';
  fold.append(R.el('summary',`${r.mode==='reference'?'Reference comparison details':'Numeric check details'} and CTA attribution · ${r.anomalies} anomalies`,anomalyClass));
  R.resultExpanded??={};fold.open=R.resultExpanded[entry.id]||false;
  fold.ontoggle=()=>{R.resultExpanded[entry.id]=fold.open;};detail.append(fold);
  R.note(fold,`Full output snapshot check; ${r.mode==='reference'?`Compared with saved reference, atol=${r.atol}, rtol=${r.rtol}`:'No reference provided; checking NaN/Inf only'}. Capture status: ${R.status(r.capture_integrity)}. Source writeback associations do not establish the numeric root cause; log order does not identify the last writer. ${(r.writeback_coverage?.reasons||[]).join('; ')}`);
  const downloads=R.el('div',undefined,'result-links');for(const [file,title] of [['errors.jsonl','All anomalies and attribution (JSONL)'],['location.json','Diagnosis summary'],['report.html','Standalone diagnosis']]){const a=R.el('a',title);a.href=`${entry.evidence}/${file}`;downloads.append(a);}fold.append(downloads);
  if(!r.preview.length){R.empty(fold,r.outcome==='empty'?'The output tensor is empty.':'No anomalous elements were detected.');return;}
  R.note(fold,`Showing ${r.preview.length} of ${r.anomalies} anomalous elements; see JSONL for the full list. Select a row to inspect candidate writes.`);
  const wrap=R.table(fold,[['Tensor coordinates',e=>e.coordinates],['Actual value',e=>e.actual],['Reference',e=>e.expected],['Absolute error',e=>e.abs_error],['Reason',e=>e.reason],['Writeback attribution',e=>R.resultLabel(e.attribution?.status||'not_analyzed')],['CTA',e=>e.attribution?.ctas]],r.preview);
  wrap.classList.add('result-errors');const writes=R.el('div');writes.id='result-writebacks';fold.append(writes);
  const choose=(error,index)=>{
   wrap.querySelectorAll('tbody tr').forEach((row,i)=>row.classList.toggle('selected-result',i===index));
   writes.replaceChildren();writes.append(R.el('h3',`Candidate writes for element ${R.show(error.coordinates)}`));
   const a=error.attribution;
   if(!a){R.note(writes,'CTA attribution was not performed. Configure writebacks at capture time to record target writes.');return;}
   R.note(writes,`${R.resultLabel(a.status)} · Coverage: ${R.status(a.coverage)}. ${(a.reasons||[]).join('; ')} ${a.candidates.length} frontend-thread requests; multiple requests for one region do not imply repeated physical copies.`);
   if(!a.candidates.length){R.empty(writes,'No candidate writes are available; this does not establish a root cause.');return;}
   let page=0;const rows=R.el('div');writes.append(rows);
   const show=()=>{
    rows.replaceChildren();const slice=a.candidates.slice(page*50,(page+1)*50);
    const table=R.table(rows,[['CTA',c=>c.block],['Source',c=>`L${c.line} · ${c.point}`],['Thread',c=>c.thread],['Visit',c=>c.visit],['Loop coordinates',c=>c.coordinates],['Iteration ordinals',c=>c.ordinals],['Write origin',c=>c.origin],['Region extent',c=>c.extent]],slice);
    table.querySelector('thead tr').append(R.el('th','Related views'));
    table.querySelectorAll('tbody tr').forEach((tr,i)=>{const c=slice[i],td=R.el('td');for(const [tab,title] of [['accesses','Source / Access'],['compiler',R.model.run.backend==='maca'?'IR / MACA':'IR / CUDA']]){const b=R.el('button',title);b.disabled=!c.point_key;b.onclick=()=>R.jumpWriteback(c,tab);td.append(b);}tr.append(td);});
    const bar=R.el('div',undefined,'pager');for(const [title,step] of [['Previous',-1],['Next',1]]){const b=R.el('button',title);b.disabled=page+step<0||(page+step)*50>=a.candidates.length;b.onclick=()=>{page+=step;show();};bar.append(b);}bar.append(R.el('span',`Page ${page+1} / ${Math.ceil(a.candidates.length/50)}`));rows.append(bar);
   };show();
  };
  wrap.querySelectorAll('tbody tr').forEach((row,i)=>{row.tabIndex=0;row.onclick=()=>choose(r.preview[i],i);row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(r.preview[i],i);}};});
  choose(r.preview[0],0);
 };select.onchange=draw;draw();
};
