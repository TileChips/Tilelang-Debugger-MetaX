R.layouts=(host,p)=>{
 const options=R.el('div',undefined,'compiler-options'),version=R.el('select'),select=R.el('select');
 version.setAttribute('aria-label','Layout compilation version');select.setAttribute('aria-label','Layout object');
 R.option(version,'instrumented','Instrumented · Instrumented');R.option(version,'baseline','Baseline · Uninstrumented');
 options.append(version,select);host.append(options);const body=R.el('div');host.append(body);
 const compiled=()=>R.model.compiler.find(c=>c.compile===p.compile&&c.mode===version.value)?.layouts;
 const draw=()=>{body.replaceChildren();const data=compiled(),entry=data?.layouts.find(e=>e.id===select.value);
  const native=R.model.compiler.find(c=>c.compile===p.compile&&c.mode===version.value)?.maca_layouts;
  if(native){body.append(R.el('h3','MACA layout inference'),R.el('pre',JSON.stringify(native,null,2),'context-json'));return;}
  if(!entry){R.empty(body,'No layout was captured. Add --layout to a new capture.');return;}
  const linked=version.value==='instrumented'&&p.layout_link?.status==='linked'&&p.layout_link.layout_ids[0]===entry.id;
  R.note(body,linked?'Linked to this observation by buffer identity.':'Showing a layout from this compilation; linkage to the selected source observation is unconfirmed.');
  R.table(body,[['Object',r=>r.buffer],['Type',r=>r.kind],['Memory',r=>r.scope],['Input shape',r=>r.input_shape],['Output shape',r=>r.output_shape],['Origin',r=>r.source]],[entry]);
  body.append(R.el('pre',JSON.stringify({mapping:entry.forward,thread:entry.thread,replicate:entry.replicate,declared_strides:entry.declared_strides,labels:entry.labels,occupancy:entry.occupancy,reason:entry.reason},null,2),'context-json'));
  if(entry.occupancy?.unused_output_coordinates>0)R.note(body,`Layout output coordinate space contains ${entry.occupancy.unused_output_coordinates} unused positions, useful for inspecting padding; these are not extra bytes in the final shared allocation.`);
  if(entry.image){const image=R.el('img');image.src=entry.image;image.alt=`${entry.buffer} native layout plot`;image.className='layout-image';body.append(image);}else R.note(body,`Layout plot: ${entry.plot_status} · ${entry.plot_reason||'Mapping expressions remain available'}`);
  if(linked&&p.accesses.length&&entry.kind==='shared'){
   const request=R.el('select');request.setAttribute('aria-label','Layout access record');
   p.accesses.forEach((r,i)=>R.option(request,String(i),`#${i} · thread ${r.thread} · visit ${r.visit} · ${JSON.stringify(r.origin)} + ${JSON.stringify(r.extent)}`));body.append(request);
   const detail=R.el('div');body.append(detail);
   const update=()=>{detail.replaceChildren();const i=Number(request.value),r=p.accesses[i],mapped=p.layout_requests?.[i];
    R.note(detail,`Request ${r.operation} · Active ${r.active} · ${r.status} · Loop coordinates ${JSON.stringify(r.coordinates)}`);
    if(!mapped){R.empty(detail,'No layout mapping is available for this access.');return;}
    R.note(detail,`Mapping status ${mapped.status} · Shown ${mapped.cells.length} / In bounds ${mapped.in_bounds_elements??'Unknown'} elements · Excluded out of bounds ${mapped.excluded_elements??'Unknown'} · Omitted ${mapped.omitted_elements??0}`);
    if(mapped.reason)R.note(detail,mapped.reason);
    if(entry.grid){const wrap=R.el('div',undefined,'table-wrap'),table=R.el('table',undefined,'layout-grid');let row;
     for(const cell of entry.grid){if(cell.logical[1]===0){row=R.el('tr');table.append(row);}const td=R.el('td',cell.storage.join(','));
      td.title=`Logical ${cell.logical.join(',')} → Storage ${cell.storage.join(',')}`;
      if(r.active&&cell.logical.every((n,a)=>n>=r.origin[a]&&n<r.stop[a]))td.className='layout-selected';row.append(td);}
     wrap.append(table);detail.append(wrap);R.note(detail,'The grid uses logical coordinates; cells show storage coordinates. Blue marks in-bounds elements of this request.');}
    R.table(detail,[['Logical coordinates',c=>c.logical],['Storage coordinates',c=>c.storage]],mapped.cells);
   };request.onchange=update;update();
  }
  R.note(body,'This is a storage mapping after LayoutInference, not GPU addresses, completed-access evidence or a bank-conflict diagnosis. Thread-local positions are not final physical register numbers.');
 };
 const populate=()=>{select.replaceChildren();const data=compiled();for(const entry of data?.layouts||[])R.option(select,entry.id,`${entry.buffer} · ${entry.kind} · ${entry.id}`);
  if(version.value==='instrumented'&&p.layout_link?.status==='linked')select.value=p.layout_link.layout_ids[0];draw();};
 version.onchange=populate;select.onchange=draw;populate();
};
