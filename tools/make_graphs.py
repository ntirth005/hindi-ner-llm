"""Builds results/graphs.html (one self-contained page) from results/all_results.csv.
Usage: python3 tools/make_results_csv.py && python3 tools/make_graphs.py
Open results/graphs.html in a browser. Hover (or Tab to) a bar or dot for the exact numbers; each chart has a data table underneath.
Colours: the three models keep the same colour in every chart (validated categorical slots 1-3, see the dataviz palette notes).
"""
import csv
import json
import pathlib

import argparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(ROOT / "results"))
RES = pathlib.Path(ap.parse_args().results)
rows = []
for r in csv.DictReader(open(RES / "all_results.csv", encoding="utf-8")):
    rows.append({k: (None if v == "" else (float(v) if k not in ("source", "model", "system", "split", "note") else v)) for k, v in r.items()})

LOSS = [{"model": r["model"], "kind": r["kind"], "step": float(r["step"]), "loss": float(r["loss"])}
        for r in csv.DictReader(open(RES / "loss_curves.csv", encoding="utf-8"))]
PAIRED = {r["a"]: float(r["diff"]) for r in csv.DictReader(open(RES / "paired_differences.csv", encoding="utf-8")) if r["kind"] == "fine-tuned minus untrained (6 examples)"}

ERR = [dict(r) for r in csv.DictReader(open(RES / "error_analysis.csv", encoding="utf-8")) if r["kind"] in ("gold", "pred")]

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hindi NER with small language models: results</title>
<style>
:root{color-scheme:light dark;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--ring:rgba(11,11,11,.10);
--s1:#257de0;--s2:#f47230;--s3:#00b894}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);
--s1:#338ced;--s2:#e76624;--s3:#00a888}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:24px;line-height:1.25;margin:0 0 8px}
.intro{color:var(--ink2);margin:0 0 24px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:18px 18px 12px;margin:0 0 20px}
.card h2{font-size:17px;line-height:1.3;margin:0 0 4px}
.card p.sub{color:var(--ink2);font-size:13px;margin:0 0 10px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:0 0 6px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:baseline}
svg{display:block;width:100%;height:auto}
svg text{font-family:inherit}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--ink2);font-size:11px}.cat{fill:var(--ink);font-size:12px}.ytitle{fill:var(--ink2);font-size:11px}
.val{fill:var(--ink);font-size:11px}.pt{fill:var(--ink);font-size:12px}
.whisk{stroke:var(--ink2);stroke-width:1.5}
.hit{fill:transparent;cursor:default}.hit:focus{outline:2px solid var(--ink);outline-offset:-2px}
details{margin:8px 0 4px;font-size:13px;color:var(--ink2)}summary{cursor:pointer}
table{border-collapse:collapse;margin:8px 0;width:100%;font-size:12px}
th,td{border-bottom:1px solid var(--grid);padding:4px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600}td{color:var(--ink)}
#tip{position:fixed;display:none;pointer-events:none;z-index:10;background:var(--surface);color:var(--ink);border:1px solid var(--axis);
border-radius:8px;padding:8px 10px;font-size:12px;line-height:1.45;max-width:260px;box-shadow:0 2px 8px rgba(0,0,0,.15)}
.foot{color:var(--ink2);font-size:12px;margin-top:8px}
</style></head><body><main>
<h1>Hindi named-entity recognition with small language models: results</h1>
<p class="intro">Three models under 2 billion parameters, fine-tuned with LoRA on 30,000 Hindi sentences to find people, organisations and places and answer in a fixed JSON format. A name counts as correct only when its text and its type both match exactly (strict F1).</p>
<div id="cards"></div>
<p class="foot">Validation labels were made by a machine and contain mistakes; the test labels were corrected by people, which is why test scores run higher. Intervals are 95% bootstrap intervals over sentences. All numbers come from results/all_results.csv.</p>
</main><div id="tip" role="tooltip"></div>
<script>
const D=__DATA__;
const LOSS=__LOSS__;
const ERR=__ERR__;     // error counts per model from results/error_analysis.csv (tools/error_analysis.py)
const PAIRED=__PAIRED__;   // paired-bootstrap gains (fine-tuned minus the 6-example baseline) from results/paired_differences.csv
const MODELS=[{name:"Qwen3-1.7B",c:"var(--s1)"},{name:"Gemma-3-1b",c:"var(--s2)"},{name:"SmolLM2-1.7B",c:"var(--s3)"}];
const find=(m,sys,split)=>{const r=D.find(r=>r.model===m&&r.system===sys&&r.split===split);if(!r)throw new Error("missing row "+[m,sys,split]);return r};
const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const f3=v=>v.toFixed(3), sgn=v=>(v>=0?"+":"")+v.toFixed(3);
const W=680,H=330,L=50,R=14,T=16,B=50,PW=W-L-R,PH=H-T-B;

function bar(x,y,w,h){const r=Math.min(4,h,w/2);return `M${x},${y+h}V${y+r}Q${x},${y} ${x+r},${y}H${x+w-r}Q${x+w},${y} ${x+w},${y+r}V${y+h}Z`}
function axes(yMin,yMax,ticks,fmt,ytitle){let s="";for(const t of ticks){const y=T+PH*(1-(t-yMin)/(yMax-yMin));
  s+=`<line class="grid" x1="${L}" x2="${W-R}" y1="${y}" y2="${y}"/><text class="tick" x="${L-8}" y="${y+4}" text-anchor="end">${fmt(t)}</text>`}
  s+=`<line class="axis" x1="${L}" x2="${W-R}" y1="${T+PH}" y2="${T+PH}"/>`;
  if(ytitle)s+=`<text class="ytitle" transform="translate(11 ${T+PH/2}) rotate(-90)" text-anchor="middle">${ytitle}</text>`;return s}
const hit=(x,y,w,h,tip)=>`<rect class="hit" tabindex="0" x="${x}" y="${y}" width="${w}" height="${h}" data-tip="${esc(tip)}" aria-label="${esc(tip.replace(/<[^>]+>/g," "))}"/>`;
const legend=(mods=MODELS)=>`<div class="legend">${mods.map(m=>`<span class="lg"><i style="background:${m.c}"></i>${m.name}</span>`).join("")}</div>`;
function table(head,body){return `<details><summary>Show data as a table</summary><table><thead><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${body.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></details>`}
function card(title,sub,svg,tbl,mods){const d=document.createElement("section");d.className="card";
  d.innerHTML=`<h2>${title}</h2><p class="sub">${sub}</p>${legend(mods)}<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">${svg}</svg>${tbl}`;document.getElementById("cards").appendChild(d)}

// grouped columns: one group per category, one column per model
function grouped(o){const n=o.groups.length,band=PW/n,bw=24,gap=8,k=o.groups[0].vals.length,cl=k*bw+(k-1)*gap,y=v=>T+PH*(1-v/o.yMax);
  let s=axes(0,o.yMax,o.ticks,o.tfmt||o.fmt,o.ytitle);
  o.groups.forEach((g,i)=>{const x0=L+band*i+(band-cl)/2;
    g.vals.forEach((v,j)=>{const x=x0+j*(bw+gap),h=PH*v/o.yMax,cx=x+bw/2;
      if(h>0.5)s+=`<path d="${bar(x,y(v),bw,h)}" style="fill:${MODELS[j].c}"/>`;
      if(g.lo&&g.hi[j]>g.lo[j]){const a=y(g.lo[j]),b=y(g.hi[j]);
        s+=`<line class="whisk" x1="${cx}" x2="${cx}" y1="${a}" y2="${b}"/><line class="whisk" x1="${cx-4}" x2="${cx+4}" y1="${a}" y2="${a}"/><line class="whisk" x1="${cx-4}" x2="${cx+4}" y1="${b}" y2="${b}"/>`}
      if(o.labelGroups.includes(i)){const top=g.hi?y(g.hi[j]):y(v);s+=`<text class="val" x="${cx}" y="${top-6}" text-anchor="middle">${o.fmt(v)}</text>`}
      s+=hit(x-gap/2,T,bw+gap,PH,g.tips[j])});
    g.label.split("\n").forEach((part,k)=>{s+=`<text class="cat" x="${L+band*i+band/2}" y="${T+PH+20+k*15}" text-anchor="middle">${part}</text>`})});
  return s}

// A. untrained vs fine-tuned on the test set
(function(){const stages=[["untrained-zero-shot","Untrained, no examples"],["untrained-6-shot","Untrained, 6 examples"],["fine-tuned-30k","Fine-tuned (30,000 rows)"]];
  const groups=stages.map(([sys,label])=>{const rs=MODELS.map(m=>find(m.name,sys,"test"));
    return{label,vals:rs.map(r=>r.f1),tips:rs.map(r=>`<b>${r.model}</b><br>${label}<br>F1 ${f3(r.f1)} (95% ${f3(r.ci_lo)} to ${f3(r.ci_hi)})<br>${r.invalid_pct}% invalid answers`)}});
  const gain=MODELS.map(m=>`${m.name} ${sgn(PAIRED[m.name])}`).join(", ");
  card("Fine-tuning lifted every model far above its untrained score",`Test set, 864 sentences, F1. Gain over the 6-example baseline: ${gain}. Gemma's untrained score of 0 is because 99.9% of its answers were not valid JSON.`,
    grouped({groups,yMax:1,ticks:[0,.2,.4,.6,.8,1],tfmt:v=>v.toFixed(1),ytitle:"F1",labelGroups:[2],fmt:f3}),
    table(["System",...MODELS.map(m=>m.name)],stages.map(([sys,label])=>[label,...MODELS.map(m=>f3(find(m.name,sys,"test").f1))])))})();

// B. validation vs test with 95% intervals
(function(){const sp=[["validation-2000","Validation (2,000 sentences)"],["test","Test (864 sentences)"]];
  const groups=sp.map(([split,label])=>{const rs=MODELS.map(m=>find(m.name,"fine-tuned-30k",split));
    return{label,vals:rs.map(r=>r.f1),lo:rs.map(r=>r.ci_lo),hi:rs.map(r=>r.ci_hi),tips:rs.map(r=>`<b>${r.model}</b><br>${label}<br>F1 ${f3(r.f1)}<br>95% interval ${f3(r.ci_lo)} to ${f3(r.ci_hi)}`)}});
  card("Qwen is ahead on both validation and test, and the order never changes","Fine-tuned models, F1 with 95% intervals. Validation: 2,000 sentences the models never saw, with machine-made labels. Test: 864 sentences corrected by people.",
    grouped({groups,yMax:1,ticks:[0,.2,.4,.6,.8,1],tfmt:v=>v.toFixed(1),ytitle:"F1",labelGroups:[0,1],fmt:f3}),
    table(["Set",...MODELS.map(m=>m.name)],sp.map(([split,label])=>[label,...MODELS.map(m=>{const r=find(m.name,"fine-tuned-30k",split);return `${f3(r.f1)} (${f3(r.ci_lo)}-${f3(r.ci_hi)})`})])))})();

// C. F1 by entity type (test)
(function(){const ty=[["f1_per","Person (PER)"],["f1_org","Organisation (ORG)"],["f1_loc","Place (LOC)"]];
  const groups=ty.map(([k,label])=>{const rs=MODELS.map(m=>find(m.name,"fine-tuned-30k","test"));
    return{label,vals:rs.map(r=>r[k]),tips:rs.map(r=>`<b>${r.model}</b><br>${label}<br>F1 ${f3(r[k])}`)}});
  card("Organisations are the hardest type for every model","Fine-tuned models, test set, F1 for each entity type.",
    grouped({groups,yMax:1,ticks:[0,.2,.4,.6,.8,1],tfmt:v=>v.toFixed(1),ytitle:"F1",labelGroups:[1],fmt:f3}),
    table(["Type",...MODELS.map(m=>m.name)],ty.map(([k,label])=>[label,...MODELS.map(m=>f3(find(m.name,"fine-tuned-30k","test")[k]))])))})();

// D. invalid JSON before and after (test)
(function(){const stages=[["untrained-zero-shot","Untrained, no examples"],["untrained-6-shot","Untrained, 6 examples"],["fine-tuned-30k","Fine-tuned (30,000 rows)"]];
  const groups=stages.map(([sys,label])=>{const rs=MODELS.map(m=>find(m.name,sys,"test"));
    return{label,vals:rs.map(r=>r.invalid_pct),tips:rs.map(r=>`<b>${r.model}</b><br>${label}<br>${r.invalid_pct}% of answers were not valid JSON`)}});
  card("Fine-tuning almost removed invalid answers","Share of test answers that were not valid JSON in the required format (lower is better). Part of the F1 gain is simply learning the format.",
    grouped({groups,yMax:100,ticks:[0,25,50,75,100],ytitle:"Invalid answers",labelGroups:[2],fmt:v=>v%1?v.toFixed(1)+"%":v+"%"}),
    table(["System",...MODELS.map(m=>m.name)],stages.map(([sys,label])=>[label,...MODELS.map(m=>find(m.name,sys,"test").invalid_pct+"%")])))})();

// E. 5k vs 30k rows (same 300 validation sentences)
(function(){const yMin=.5,yMax=.75,xs=[L+PW*.25,L+PW*.75],dx=j=>(j-1)*10,y=v=>T+PH*(1-(v-yMin)/(yMax-yMin));   // dx: small sideways offset so equal scores do not hide each other
  let s=axes(yMin,yMax,[.5,.6,.7],v=>v.toFixed(1),"F1 (axis starts at 0.50)");
  const data=MODELS.map(m=>[find(m.name,"fine-tuned-5k","validation-300").f1,find(m.name,"fine-tuned-30k","validation-300").f1]);
  data.forEach((p,j)=>{s+=`<polyline points="${xs.map((x,i)=>(x+dx(j))+","+y(p[i])).join(" ")}" fill="none" style="stroke:${MODELS[j].c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`});
  data.forEach((p,j)=>p.forEach((v,i)=>{s+=`<circle cx="${xs[i]+dx(j)}" cy="${y(v)}" r="5" style="fill:${MODELS[j].c};stroke:var(--surface)" stroke-width="2"/>`;
    s+=hit(xs[i]+dx(j)-5,y(v)-18,10,36,`<b>${MODELS[j].name}</b><br>${i?"30,000":"5,000"} training rows<br>F1 ${f3(v)}`+(i?`<br>gain ${sgn(v-p[0])}`:""))}));
  xs.forEach((x,i)=>{s+=`<text class="cat" x="${x}" y="${T+PH+22}" text-anchor="middle">${i?"30,000":"5,000"} training rows</text>`});
  const gains=data.map((p,j)=>`${MODELS[j].name} ${sgn(p[1]-p[0])}`).join(", ");
  card("More training data helped every model, most for the weakest",`F1 on the same 300 validation sentences after training on 5,000 and then 30,000 rows. Gain: ${gains}.`,s,
    table(["Training rows",...MODELS.map(m=>m.name)],[["5,000",...data.map(p=>f3(p[0]))],["30,000",...data.map(p=>f3(p[1]))],["Gain",...data.map(p=>sgn(p[1]-p[0]))]]))})();

// F. speed vs accuracy (test, fine-tuned)
(function(){const xMin=.3,xMax=.9,yMin=.70,yMax=.83,X=v=>L+PW*(v-xMin)/(xMax-xMin),Y=v=>T+PH*(1-(v-yMin)/(yMax-yMin));
  let s=axes(yMin,yMax,[.70,.75,.80],v=>v.toFixed(2),"F1 on test (axis starts at 0.70)");
  for(const t of [.3,.5,.7,.9])s+=`<text class="tick" x="${X(t)}" y="${T+PH+18}" text-anchor="middle">${t.toFixed(1)}</text>`;
  s+=`<text class="ytitle" x="${L+PW/2}" y="${T+PH+38}" text-anchor="middle">Seconds per sentence when answering (lower is faster)</text>`;
  const rs=MODELS.map(m=>find(m.name,"fine-tuned-30k","test")),tr=MODELS.map(m=>find(m.name,"fine-tuned-30k","validation-300").train_min);
  rs.forEach((r,j)=>{const x=X(r.sec_per_sentence),y=Y(r.f1);
    s+=`<circle cx="${x}" cy="${y}" r="7" style="fill:${MODELS[j].c};stroke:var(--surface)" stroke-width="2"/><text class="pt" x="${x+13}" y="${y+4}">${MODELS[j].name}</text>`;
    s+=hit(x-18,y-18,36,36,`<b>${r.model}</b><br>F1 ${f3(r.f1)}<br>${r.sec_per_sentence} s per sentence<br>trained in ${tr[j]} min`)});
  card("Gemma is the fastest to answer, Qwen is the most accurate",`Fine-tuned models on the test set. Speed was measured in the notebook 08 run on a T4 GPU. Training time was ${MODELS.map((m,j)=>m.name+" "+tr[j]).join(", ")} minutes.`,s,
    table(["Model","F1 (test)","Seconds per sentence","Training minutes"],rs.map((r,j)=>[MODELS[j].name,f3(r.f1),r.sec_per_sentence,tr[j]])))})();

// G. learning rate sweep (5k rows, 300 validation sentences)
(function(){const lrs=["1e-4","2e-4","5e-4","1e-3"],yMin=.45,yMax=.72,xs=lrs.map((_,i)=>L+PW*(.12+.76*i/3)),y=v=>T+PH*(1-(v-yMin)/(yMax-yMin));
  let s=axes(yMin,yMax,[.5,.6,.7],v=>v.toFixed(1),"F1 (axis starts at 0.45)");
  const data=MODELS.map(m=>lrs.map(l=>find(m.name,"lr-sweep-"+l,"validation-300").f1));
  data.forEach((p,j)=>{s+=`<polyline points="${xs.map((x,i)=>x+","+y(p[i])).join(" ")}" fill="none" style="stroke:${MODELS[j].c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`});
  data.forEach((p,j)=>p.forEach((v,i)=>{s+=`<circle cx="${xs[i]}" cy="${y(v)}" r="5" style="fill:${MODELS[j].c};stroke:var(--surface)" stroke-width="2"/>`;
    s+=hit(xs[i]-5,y(v)-18,10,36,`<b>${MODELS[j].name}</b><br>learning rate ${lrs[i]}<br>F1 ${f3(v)}`)}));
  lrs.forEach((l,i)=>{s+=`<text class="cat" x="${xs[i]}" y="${T+PH+22}" text-anchor="middle">${l}</text>`});
  s+=`<text class="ytitle" x="${L+PW/2}" y="${T+PH+40}" text-anchor="middle">Learning rate (evenly spaced, not to scale)</text>`;
  card("A learning rate of 5e-4 was best or tied-best for all three models","F1 on 300 validation sentences after training on 5,000 rows. F1 rises up to 5e-4 and is flat or slightly lower at 1e-3.",s,
    table(["Learning rate",...MODELS.map(m=>m.name)],lrs.map((l,i)=>[l,...data.map(p=>f3(p[i]))])))})();

// H. validation loss during the 30k runs (each model relative to its own first check, because loss levels depend on the tokenizer)
(function(){const xMax=1875,X=v=>L+PW*v/xMax,yMin=.5,yMax=1.05,y=v=>T+PH*(1-(v-yMin)/(yMax-yMin));
  let s=axes(yMin,yMax,[.6,.8,1.0],v=>v.toFixed(1),"Validation loss, relative to the first check");
  for(const t of [0,500,1000,1500])s+=`<text class="tick" x="${X(t)}" y="${T+PH+18}" text-anchor="middle">${t}</text>`;
  s+=`<text class="ytitle" x="${L+PW/2}" y="${T+PH+38}" text-anchor="middle">Training step (1,875 steps = the one epoch)</text>`;
  const series=MODELS.map(m=>LOSS.filter(r=>r.model===m.name&&r.kind==="validation").sort((a,b)=>a.step-b.step));
  series.forEach((p,j)=>{const base=p[0].loss;
    s+=`<polyline points="${p.map(r=>X(r.step)+","+y(r.loss/base)).join(" ")}" fill="none" style="stroke:${MODELS[j].c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
    p.forEach(r=>{s+=`<circle cx="${X(r.step)}" cy="${y(r.loss/base)}" r="4" style="fill:${MODELS[j].c};stroke:var(--surface)" stroke-width="2"/>`;
      s+=hit(X(r.step)-8,y(r.loss/base)-18,16,36,`<b>${MODELS[j].name}</b><br>step ${r.step}<br>validation loss ${r.loss.toFixed(4)}<br>${(100*r.loss/base).toFixed(0)}% of the first check`)})});
  const ends=series.map(p=>`${(100*p[p.length-1].loss/p[0].loss).toFixed(0)}%`);
  card("Validation loss fell steadily and never turned upward",`Loss on 500 validation rows, checked every 200 steps; each model is shown relative to its own first check (step 200) because loss levels are not comparable across tokenizers. At the end it stood at ${MODELS.map((m,j)=>m.name+" "+ends[j]).join(", ")} of the first value.`,s,
    table(["Step",...MODELS.map(m=>m.name+" (loss)")],series[0].map((r,i)=>[r.step,...series.map(p=>p[i].loss.toFixed(4))])))})();

// I. precision and recall by type (test)
(function(){const ty=[["per","Person"],["org","Organisation"],["loc","Place"]];const groups=[];
  for(const [k,label] of ty)for(const [m,mn] of [["p","precision"],["r","recall"]]){const rs=MODELS.map(x=>find(x.name,"fine-tuned-30k","test"));
    groups.push({label:`${label}\n${mn}`,vals:rs.map(q=>q[m+"_"+k]),tips:rs.map(q=>`<b>${q.model}</b><br>${label} ${mn}<br>${f3(q[m+"_"+k])}`)})}
  card("Recall is usually higher than precision, most clearly for organisations","Fine-tuned models, test set. Precision: of the names the model gave, how many were right. Recall: of the real names, how many the model found.",
    grouped({groups,yMax:1,ticks:[0,.2,.4,.6,.8,1],tfmt:v=>v.toFixed(1),ytitle:"Score",labelGroups:[2,3],fmt:f3}),
    table(["Type and measure",...MODELS.map(m=>m.name)],groups.map(g=>[g.label,...g.vals.map(f3)])))})();

// J. what kinds of mistakes (test): counts of names
(function(){const key={"Qwen3-1.7B":"qwen3-1.7b","Gemma-3-1b":"gemma-3-1b-it","SmolLM2-1.7B":"smollm2-1.7b-instruct"};
  const n=(mdl,kind,outs)=>ERR.filter(e=>e.model===key[mdl]&&e.kind===kind&&outs.includes(e.outcome)).reduce((a,e)=>a+Number(e.count),0);
  const cats=[["Wrong edges\n(long or short)","gold",["boundary_same_type","boundary_other_type"],"Gold names found, but with different words"],["Missed\ncompletely","gold",["missed"],"Gold names with nothing like them in the answer"],
    ["Cut-off or\ninvalid answer","gold",["invalid_output"],"Gold names lost because the whole answer was not valid JSON"],["Right words,\nwrong type","gold",["wrong_type"],"Same text, different type"],["Invented\nextra names","pred",["spurious"],"Names in the answer with nothing like them in the gold"]];
  const groups=cats.map(([label,kind,outs,desc])=>{const v=MODELS.map(m=>n(m.name,kind,outs));return{label,vals:v,tips:MODELS.map((m,j)=>`<b>${m.name}</b><br>${label}: ${v[j]} names<br>${desc}`)}});
  const mx=Math.max(...groups.flatMap(g=>g.vals)),yMax=Math.ceil(mx/50)*50;
  card("Most mistakes are wrong edges, missed names and invented names; wrong type is rare",`Test set, number of names in each kind of mistake (1,929 real names in total). Classes are counted separately, so the bars are not parts of one total.`,
    grouped({groups,yMax,ticks:Array.from({length:yMax/100+1},(_,i)=>i*100),ytitle:"Number of names",labelGroups:[0,1,2,3,4],fmt:v=>String(v)}),
    table(["Kind of mistake",...MODELS.map(m=>m.name)],groups.map(g=>[g.label,...g.vals])))})();

// K. two training seeds (Qwen and Gemma only)
(function(){const two=MODELS.slice(0,2),runs=[["validation-2000","fine-tuned-30k","Validation\nseed 0"],["validation-2000","fine-tuned-30k-seed1","Validation\nseed 1"],["test","fine-tuned-30k","Test\nseed 0"],["test","fine-tuned-30k-seed1","Test\nseed 1"]];
  const groups=runs.map(([split,sys,label])=>{const rs=two.map(m=>find(m.name,sys,split));
    return{label,vals:rs.map(r=>r.f1),lo:rs.map(r=>r.ci_lo),hi:rs.map(r=>r.ci_hi),tips:rs.map(r=>`<b>${r.model}</b><br>${label}<br>F1 ${f3(r.f1)}<br>95% interval ${f3(r.ci_lo)} to ${f3(r.ci_hi)}`)}});
  card("Retraining with a second seed","Qwen and Gemma, F1 with 95% intervals over sentences. Same 30,000 rows, settings and evaluation sentences; only the training seed differs. SmolLM2 was not retrained.",
    grouped({groups,yMax:1,ticks:[0,.2,.4,.6,.8,1],tfmt:v=>v.toFixed(1),ytitle:"F1",labelGroups:[0,1,2,3],fmt:f3}),
    table(["Set and seed",...two.map(m=>m.name)],runs.map(([split,sys,label])=>[label,...two.map(m=>{const r=find(m.name,sys,split);return `${f3(r.f1)} (${f3(r.ci_lo)}-${f3(r.ci_hi)})`})])),two)})();

// tooltip (mouse and keyboard)
const tip=document.getElementById("tip");
function showTip(html,x,y){tip.innerHTML=html;tip.style.display="block";const w=tip.offsetWidth,h=tip.offsetHeight;let nx=x+14,ny=y-h-10;
  if(nx+w>innerWidth-8)nx=x-w-14;if(ny<8)ny=y+16;tip.style.left=nx+"px";tip.style.top=ny+"px"}
const hideTip=()=>{tip.style.display="none"};
document.addEventListener("mousemove",e=>{const t=e.target.closest&&e.target.closest(".hit");t?showTip(t.dataset.tip,e.clientX,e.clientY):hideTip()});
document.addEventListener("focusin",e=>{const t=e.target.closest&&e.target.closest(".hit");if(t){const b=t.getBoundingClientRect();showTip(t.dataset.tip,b.left+b.width/2,b.top+24)}});
document.addEventListener("focusout",hideTip);
</script></body></html>
"""
out = RES / "graphs.html"
out.write_text(TEMPLATE.replace("__DATA__", json.dumps(rows, ensure_ascii=False)).replace("__LOSS__", json.dumps(LOSS)).replace("__PAIRED__", json.dumps(PAIRED)).replace("__ERR__", json.dumps(ERR)), encoding="utf-8")
print(f"wrote {out} ({len(rows)} data rows)")
