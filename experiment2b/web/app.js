"use strict";
const $ = id => document.getElementById(id);
const num = n => n.toLocaleString("en-US");
const pct = n => n.toFixed(2)+"%";
const latest = list => list[list.length-1];
const label = n => n===1 ? "X" : "O";
let data, version, config, moves="", position, pinned, request=0, timer;
async function get(path){
  const res=await fetch(path,{cache:"no-store"});
  const body=await res.json();
  if(!res.ok) throw Error(body.error || "Read failed");
  return body;
}
function options(id,values,title){
  const old=$(id).value;
  $(id).innerHTML='<option value="">'+title+'</option>'+values.slice().reverse().map(n=>'<option value="'+n+'">'+num(n)+'</option>').join("");
  if(values.includes(Number(old))) $(id).value=old;
}
async function refresh(){
  try{
    const next=await get("/summary");
    const hash=JSON.stringify(next);
    if(hash!==version){
      data=next;
      const steps=[...new Set(data.rows.map(r=>r.game))];
      $("run").textContent=data.run+" / seed "+data.settings.seed;
      $("bar").max=data.settings.games;
      $("bar").value=latest(steps)||0;
      $("count").textContent=num($("bar").value)+" / "+num(data.settings.games)+" evaluated per model";
      $("saved").textContent="Latest checkpoint  "+(data.checkpoints.length?num(latest(data.checkpoints)):"pending");
      options("step",data.checkpoints,"Latest on new round");
      options("at",steps,"Latest measurement");
      if(!config) config=data.initial;
      if(steps.length) render();
      if(!pinned && pinned!==0 && !$("play").hidden) reset();
      version=hash;
    }
    $("sync").textContent="●  Checked "+new Date().toLocaleTimeString();
    $("notice").textContent="";
  }catch(e){
    $("sync").textContent="Reconnecting…";
    $("notice").textContent=e.message+" · Retrying in 3 seconds.";
  }
  setTimeout(refresh,3000);
}
function chart(key,series,field,low,high,limit){
  const color=key==="A"?"#4358cb":"#087b6a";
  const f=v=>field==="training_loss"?v.toFixed(4):field==="training_seconds"?v.toFixed(1)+"s":pct(v);
  const x=g=>54+430*g/limit, y=v=>12+170*(high-v)/(high-low);
  let html='<article><div class="flex"><h2 class="'+key+'">Model '+key+'</h2><span class="pill">'+data.settings.architectures[key].join(" → ")+'</span></div>';
  if(!series[0].length) return html+"<p>Waiting for updates</p></article>";
  html+='<p id="value'+key+'"></p><svg viewBox="0 0 500 214" role="img" aria-label="Model '+key+' learning curve">';
  for(let i=0;i<=4;i++){
    const v=low+(high-low)*i/4,g=limit*i/4;
    html+='<path stroke="#e2e7ef" d="M54 '+y(v)+'H484"/><text x="48" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toFixed(field==="training_loss"?3:1))+'</text>';
    html+='<text x="'+x(g)+'" y="204" text-anchor="middle">'+(g>=1000?g/1000+"k":g)+'</text>';
  }
  series.forEach((rows,i)=>{
    const points=rows.map(r=>x(r.game)+","+y(r[field])).join(" ");
    html+='<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="2.8" stroke-dasharray="'+(i?"6 4":"none")+'"/>';
    for(const r of rows) html+='<circle cx="'+x(r.game)+'" cy="'+y(r[field])+'" r="3" fill="'+(i?"white":color)+'" stroke="'+color+'"/>';
  });
  html+='<line id="cursor'+key+'" y1="12" y2="182" stroke="#93a3bb" stroke-dasharray="3 3"/></svg></article>';
  return html;
}
function tableRows(rows){
  return rows.map(r=>'<tr><td class="'+r.model+'"><b>'+r.model+'</b></td><td>'+r.dataset+'</td>'+
    ["accuracy","meaningful_accuracy","win","draw","loss"].map(k=>"<td>"+pct(r[k])+"</td>").join("")+
    "<td>"+(r.training_loss===null?"–":r.training_loss.toFixed(4))+"</td><td>"+r.training_seconds.toFixed(1)+"s</td></tr>").join("");
}
function render(){
  if(!data || !data.rows.length) return;
  const field=$("metric").value,single=field.startsWith("training_");
  const all=data.rows.filter(r=>r.mode===$("mode").value);
  const rows=all.filter(r=>r.condition==="correct");
  const end=latest(rows).game,at=Number($("at").value||end);
  const series=["A","B"].map(key=>(single?["training"]:["training","validation"]).map(pool=>
    rows.filter(r=>r.model===key && r.dataset===pool && r[field]!==null)));
  const vals=series.flat(2).map(r=>r[field]);
  const limit=end||data.settings.evaluation;
  const pad=Math.max((Math.max(...vals)-Math.min(...vals))*.12,single?.01:1);
  const low=Math.max(0,Math.min(...vals)-pad),high=Math.min(single?Infinity:100,Math.max(...vals)+pad);
  $("legend").textContent=(single?"":"━━ Training    ┄┄ Validation    ·    ")+"Games per model";
  $("charts").innerHTML=series.map((s,i)=>chart("AB"[i],s,field,low,high,limit)).join("");
  function focus(game){
    series.forEach((s,i)=>{
      if(!s[0].length)return;
      const k="AB"[i],idx=s[0].findIndex(r=>r.game>=game),r=s[0][idx<0?s[0].length-1:idx];
      const val=s[1] && s[1][s[0].indexOf(r)][field];
      const value=single?(field==="training_loss"?r[field].toFixed(4):r[field].toFixed(1)+"s"):pct(r[field])+" / "+pct(val);
      $("value"+k).innerHTML='<span class="figure">'+value+'</span><br><small>'+num(r.game)+' games'+(single?"":" · gap "+(r[field]-val).toFixed(2)+" pp")+'</small>';
      const x=54+430*r.game/limit;
      $("cursor"+k).setAttribute("x1",x); $("cursor"+k).setAttribute("x2",x);
    });
  }
  focus(at);
  for(const svg of document.querySelectorAll("svg")){
    svg.onpointermove=e=>{
      const box=svg.getBoundingClientRect();
      const pos=((e.clientX-box.left)*500/box.width-54)/430*limit;
      focus(Math.round(pos/data.settings.evaluation)*data.settings.evaluation);
    };
    svg.onpointerleave=()=>focus(at);
  }
  $("scores").innerHTML=tableRows(rows.filter(r=>r.game===at||r.model==="Random"));
  $("conditions").innerHTML=all.some(r=>r.condition==="constant")?
    '<table><tr><th>Model</th><th>Dataset</th><th>Inputs</th><th>Optimal</th><th>Meaningful</th><th>Win</th><th>Draw</th><th>Loss</th></tr>'+
    all.filter(r=>r.game===end).map(r=>'<tr><td>'+r.model+'</td><td>'+r.dataset+'</td><td>'+r.condition+'</td>'+["accuracy","meaningful_accuracy","win","draw","loss"].map(k=>"<td>"+pct(r[k])+"</td>").join("")+"</tr>").join("")+"</table>":
    "<p>Correct, shuffled and constant rule inputs will appear after the final evaluation.</p>";
}
for(const id of ["metric","mode","at"]) $(id).onchange=render;
function tab(play){
  $("play").hidden=!play; $("results").hidden=play;
  $("title").textContent=play?"Checkpoint playground":"Rule generalization";
  $("arena").classList.toggle("active",play); $("monitor").classList.toggle("active",!play);
  if(play && !position && data) reset();
}
$("arena").onclick=()=>tab(true);
$("monitor").onclick=()=>tab(false);
const names=["Top row","Middle row","Bottom row","Left column","Middle column","Right column","Main diagonal","Anti-diagonal","Reverse mode"];
$("rules").innerHTML=names.map((name,i)=>'<label><small>'+i+'</small>'+name+'<input type="checkbox" id="rule'+i+'"></label>').join("");
$("rules").onchange=()=>{
  config=names.map((_,i)=>+$("rule"+i).checked).join("");
  reset();
};
function reset(sample=""){
  if(!data)return;
  moves="";
  pinned=Number($("step").value||latest(data.checkpoints));
  inspect(sample);
}
async function inspect(sample=""){
  const id=++request;
  clearTimeout(timer);
  position=null;
  $("apply").disabled=$("undo").disabled=true;
  $("board").innerHTML=$("analysis").innerHTML=$("hint").textContent=$("compare").textContent="";
  $("turn").textContent="Loading…";
  $("pool").textContent="";
  $("playing").textContent="Model "+$("model").value+" · checkpoint "+num(pinned);
  try{
    const p=await get("/position?"+new URLSearchParams({config,moves,step:pinned,model:$("model").value,sample}));
    if(id!==request)return;
    position=p;config=p.config;
    $("pool").textContent=p.dataset;
    const over=p.result!==null,side=Number($("side").value),auto=side && side!==p.turn && !over;
    $("turn").textContent=over?(p.result?label(p.result)+" wins":"Draw"):(auto?"Model":side?"Your turn":"Inspect")+" · "+label(p.turn);
    $("hint").textContent=(config[8]==="1"?"Completing an active line loses.":"Completing an active line wins.")+" Green cells are optimal. Blue outlines the model pick.";
    for(let i=0;i<9;i++){
      const cell=document.createElement("button");
      cell.innerHTML="<i>"+(i+1)+"</i>"+(p.board[i]?label(p.board[i]):over?"":"<em>"+p.scores[i].toFixed(3)+"</em>");
      cell.disabled=!!(over||auto||p.board[i]);
      cell.className=[p.best.includes(i)?"best":"",p.pick===i?"pick":"",p.lines.flat().includes(i)?"line":"",p.board[i]===1?"A":"B"].join(" ");
      cell.onclick=()=>move(i);
      $("board").appendChild(cell);
    }
    if(!over){
      $("compare").textContent="Model: "+(p.pick+1)+" · Optimal: "+p.best.map(i=>i+1).join(", ")+" · "+(p.best.includes(p.pick)?"Match":"Different");
      $("analysis").innerHTML="<table><tr><th>Cell</th><th>Value</th><th>Optimal</th></tr>"+Object.entries(p.scores).map(([i,s])=>"<tr><td>"+(+i+1)+(p.pick===+i?" ←":"")+"</td><td>"+s.toFixed(5)+"</td><td>"+(p.best.includes(+i)?"Yes":"–")+"</td></tr>").join("")+"</table>";
      if(auto) timer=setTimeout(()=>move(p.pick),1100);
    }
    $("apply").disabled=over||!!side;
    $("undo").disabled=!moves.length || (side===-1 && moves.length===1);
  }catch(e){
    if(id!==request)return;
    $("turn").textContent=e.message;
    $("pool").textContent=e.message.startsWith("Test")?"Locked":"Unavailable";
  }
  names.forEach((_,i)=>$("rule"+i).checked=config[i]==="1");
  $("bits").textContent=config.split("").join("  ");
}
function move(i){
  if(!position||position.result!==null||position.board[i])return;
  moves+=i;inspect();
}
$("apply").onclick=()=>move(position.pick);
$("undo").onclick=()=>{
  const side=Number($("side").value);
  moves=moves.slice(0,-1);
  if(side && (moves.length%2?-1:1)!==side) moves=moves.slice(0,-1);
  inspect();
};
$("restart").onclick=()=>reset();
for(const id of ["training","validation"]) $(id).onclick=()=>reset(id);
$("side").onchange=()=>reset();
for(const id of ["step","model"]) $(id).onchange=()=>{
  pinned=Number($("step").value||latest(data.checkpoints));inspect();
};
refresh();
