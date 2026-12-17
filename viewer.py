"""Build a local, offline listening report next to the separated WAVs."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf


def _peaks(path: Path) -> list[float]:
    # Stream at most 48 overview bins at a time, keeping up to 1600 peaks.
    with sf.SoundFile(path) as wav:
        width = max(1, (len(wav) + 1599) // 1600)
        values = []
        for block in wav.blocks(48 * width, dtype="float32", always_2d=True):
            mono = np.abs(block).max(axis=1)
            values.extend(np.maximum.reduceat(mono, np.arange(0, len(mono), width)))
    return np.round(np.asarray(values, dtype=float), 5).tolist()


def write(folder: Path, report: dict):
    """Write index.html. Only the waveform overview and diagnostics are inlined."""
    folder = Path(folder)
    files = ["A", "Vocals"]
    if report["status"] == "complete" and (folder / "B.wav").exists():
        files.insert(1, "B")
    for name in ("A", "B"):
        if (
            name in files
            and name in report.get("spoken", {})
            and (folder / (name + "_Speech.wav")).is_file()
        ):
            files.append(name + "_Speech")
    data = {
        key: report.get(key)
        for key in (
            "source",
            "profile",
            "duration_s",
            "status",
            "advisor",
            "spatial",
            "spectral",
            "repeats",
            "bands",
            "baseline",
            "rounds",
        )
    }
    data["source"] = str(data["source"]).replace("\\", "/").rsplit("/", 1)[-1]
    data["peaks"] = {k: _peaks(folder / f"{k}.wav") for k in files}
    # A filename or model reply may contain a literal closing script tag.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    (folder / "index.html").write_text(_HTML.replace("/*DATA*/", payload), encoding="utf-8")


_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' file:">
<title>AliveCat VocalLab · 人声试听</title>
<style>
:root{color-scheme:dark;--ink:#f1f4f5;--dim:#abb4bf;--border:#31353f;--accent:#b3fa8c}
*{box-sizing:border-box}
body{font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;background:#101115;color:var(--ink);margin:0}
main{max-width:1080px;margin:auto;padding:30px 26px 40px}
header,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}
small,.muted,footer{color:var(--dim);font-size:13px}
.brand{display:flex;align-items:center;font-weight:720;font-size:18px;gap:10px;letter-spacing:-.45px}
h1{font-size:clamp(20px,3vw,31px);line-height:1.4;letter-spacing:-.6px;overflow-wrap:anywhere;margin:22px 0 16px}
h2{font-size:16px;margin:0;font-weight:630}
h2+small{margin-left:auto}
.panel{border:1px solid var(--border);border-radius:15px;background:#191b21;padding:20px;min-width:0}
.player{background:#1c1f26}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}
button,a{font:inherit;background:#252831;border:1px solid #363a45;border-radius:8px;color:var(--ink);padding:8px 14px;cursor:pointer;text-decoration:none}
button:hover,a:hover{border-color:var(--dim)}
button[aria-pressed=true],#play{color:#15191b;background:var(--accent);border-color:var(--accent);font-weight:bold}
button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid #fff;outline-offset:3px}
#save{color:var(--dim);background:transparent;margin-left:auto}
.view{position:relative;margin:18px 0;background:#121419;border-radius:10px;overflow:hidden}
canvas{display:block;width:100%;height:165px}
#wave{height:130px}
#seek{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize}
.view:focus-within{outline:1px solid #fff}
#cursor{position:absolute;top:0;bottom:0;width:1px;background:white;pointer-events:none}
#pan{cursor:crosshair}
#clock,#total,.numeric{font:14px ui-monospace,Consolas,monospace;letter-spacing:.1px}
#message{margin-left:auto}
.tag{font-size:12px;padding:2px 8px;border-radius:5px;background:#2d3239;color:#c3cbd4}
.ok{background:#253a31;color:#b3fa8c}
#rounds{margin:14px 0 0}
.round{display:grid;grid-template-columns:95px 80px 1fr;gap:12px;align-items:center;padding:10px 0;border-top:1px solid var(--border)}
.round:last-child{padding-bottom:0}
details{margin-top:8px}
summary{cursor:pointer;color:var(--dim)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#111317;padding:12px;border-radius:9px;font-size:12px}
.list{max-height:206px;overflow:auto;margin-top:12px}
.list .row{padding:7px 0;border-top:1px solid var(--border);gap:8px}
.list button{padding:5px 8px;font:13px ui-monospace,Consolas,monospace}
footer{margin-top:16px}
@media(max-width:740px){
  main{padding:18px 12px}.grid{grid-template-columns:1fr}.panel{padding:14px}
  button,a{padding:8px 10px}#save{margin-left:0}#message{width:100%;margin-left:0}
  .row{gap:8px}.brand{font-size:16px}#wave{height:104px}
}
</style>
<main>
<header>
  <div class="brand">
    <svg width="29" height="29" viewBox="0 0 30 30" aria-hidden="true">
      <rect width="30" height="30" rx="7" fill="#b3fa8c"/>
      <path stroke="#14171a" stroke-width="2.5" stroke-linecap="round" d="M6 13v4M10.5 8v14M15 12v6M19.5 6v18M24 11v8"/>
    </svg>
    AliveCat VocalLab
  </div>
  <small id="profile"></small>
</header>
<h1 id="title"></h1>
<section class="panel player" aria-label="人声试听">
  <div class="row" id="tracks"><a id="save" download>保存音轨</a></div>
  <div class="view">
    <canvas id="wave" aria-hidden="true"></canvas><div id="cursor"></div>
    <input id="seek" type="range" min="0" step=".001" value="0" aria-label="播放位置">
  </div>
  <div class="row">
    <button id="play">▶ 播放</button>
    <span id="clock"></span><span class="muted">/</span><span id="total" class="muted"></span>
    <small id="message" aria-live="polite"></small>
  </div>
</section>
<div class="grid">
  <section class="panel">
    <div class="row"><h2>人声声像</h2><small id="where"></small></div>
    <canvas id="pan" aria-label="声像角度随时间变化，点击可跳转"></canvas>
    <small>正角偏左，负角偏右。超过 ±45° 时，需留意反相。</small>
  </section>
  <section class="panel">
    <div class="row"><h2>倍频程频谱</h2><small>■ 混音　<span style="color:#b3fa8c">■ 人声</span></small></div>
    <canvas id="spectrum" aria-label="混音与人声的频带平均电平"></canvas>
    <small>横轴为中心频率（Hz），纵轴为有效值（dBFS）。</small>
  </section>
  <section class="panel">
    <div class="row"><h2>重复片段</h2><small id="count"></small></div>
    <div id="pairs" class="list"></div>
  </section>
  <section class="panel">
    <div class="row"><h2>频谱事件</h2><small id="events"></small></div>
    <div id="cuts" class="list"></div>
  </section>
</div>
<section class="panel">
  <div class="row"><h2>候选评估</h2><small id="method"></small></div>
  <div id="rounds"></div>
  <small>分数来自本曲的无参考估计，越高越好。不同歌曲之间无法直接比较，请以试听为准。</small>
  <details><summary>查看各轮参数</summary><pre id="plans"></pre></details>
</section>
<footer>图表显示调参前的分析结果。点击时间可从片段前 0.25 秒开始试听。<br>请保留同目录下的 WAV 文件。</footer>空格键控制播放与暂停，按 A、B、V 可切换可用音轨。</footer>
</main>
<script>
'use strict';
const d=/*DATA*/;
const $=id=>document.getElementById(id);
function add(parent,tag,text,cls=''){
  const el=document.createElement(tag);
  el.textContent=text; el.className=cls; parent.append(el); return el;
}
const dur=d.duration_s, sp=d.spatial, colors={A:'#b3fa8c',B:'#c6acff',Vocals:'#87d8ff',A_Speech:'#ace9a1',B_Speech:'#dfcaff'};
const names={A:'A · 固定算法',B:'B · 参数优化',Vocals:'完整人声 · 立体声',A_Speech:'A · 念白',B_Speech:'B · 念白'};
const tracks={}, buttons={};
let active='A';
const current=()=>tracks[active];
const fmt=t=>Math.floor(t/60)+':'+String(Math.floor(t)%60).padStart(2,'0')+'.'+Math.floor(t*10)%10;
$('title').textContent=d.source;
$('profile').textContent='本地试听　/　'+d.profile;
$('total').textContent=fmt(dur);
$('seek').max=dur;
$('method').textContent=({api:'GPT API',manual:'手动方案',none:'仅固定算法',replay:'参数回放'})[d.advisor]||d.advisor;
const hint={complete:'切换音轨时保持播放位置',pending:'等待优化方案，可先听 A',error:'优化未完成，可先听 A',a_only:'切换音轨时保持播放位置'};
$('message').textContent=hint[d.status]||'';
function canvas(id){
  const el=$(id), box=el.getBoundingClientRect(), w=box.width, h=box.height;
  const ratio=Math.min(3,devicePixelRatio||1);
  el.width=Math.round(w*ratio); el.height=Math.round(h*ratio);
  const c=el.getContext('2d'); c.scale(ratio,ratio); c.font='11px system-ui'; c.fillStyle='#abb4bf';
  return [c,w,h];
}
function waveform(){
  const [c,w,h]=canvas('wave'), p=d.peaks[active];
  const scale=(h/2-7)/Math.max(.001,...Object.values(d.peaks).map(v=>Math.max(...v)));
  c.fillStyle=colors[active];
  for(let x=0;x<w;x+=3){
    const seg=p.slice(Math.floor(x*p.length/w),Math.ceil((x+3)*p.length/w));
    const amp=Math.max(.6,scale*Math.max(0,...seg)); c.fillRect(x,h/2-amp,2,2*amp);
  }
}
function line(c,x,y,X,Y,color='#343741'){
  c.strokeStyle=color;c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.stroke();
}
function panorama(t){
  const [c,w,h]=canvas('pan'), x=s=>36+(w-40)*s/dur, y=a=>11+(90-a)/180*(h-46);
  [90,45,0,-45,-90].forEach(a=>{
    c.fillText(a+'°',0,y(a)+4);line(c,36,y(a),w-4,y(a));
  });
  for(let i=0;i<=4;i++){
    const sec=dur*i/4;
    c.textAlign=i===0?'left':i===4?'right':'center';
    c.fillText(fmt(sec),x(sec),h-10);
  }
  const a=sp.angle_deg;
  for(let i=0;i<a.length;i++){
    c.globalAlpha=.2+.8*(sp.confidence[i]||0);
    line(c,x(i*sp.step_s),y(a[i]),x(Math.min(dur,(i+1)*sp.step_s)),y(a[i+1]??a[i]),'#87d8ff');
  }
  c.globalAlpha=1;line(c,x(t),8,x(t),h-32,'#fff');
  const j=Math.min(a.length-1,Math.max(0,Math.round(t/sp.step_s)));
  $('where').textContent=a.length?a[j].toFixed(1)+'°　空间置信度 '+Math.round(100*sp.confidence[j])+'%':'';
}
function spectrum(){
  const [c,w,h]=canvas('spectrum'), b=d.bands;
  const dx=(w-34)/Math.max(1,b.hz.length), y=v=>12+(h-44)*Math.max(0,Math.min(1,-v/96));
  for(let v=0;v>=-96;v-=24){c.fillText(v,0,y(v)+4);line(c,28,y(v),w-3,y(v));}
  c.textAlign='center';
  b.hz.forEach((f,i)=>{
    const x=30+dx*(i+.5);
    [b.mix_db[i],b.vocal_db[i]].forEach((v,j)=>{
      c.fillStyle=j?'#b3fa8c':'#929ca9';c.fillRect(x+(j-1)*dx*.34,y(v),dx*.29,y(-96)-y(v));
    });
    if(i%Math.ceil(32/dx)===0){
      c.fillStyle='#abb4bf';c.fillText(f>=1000?+(f/1000).toFixed(1)+'k':Math.round(f),x,h-10);
    }
  });
}
function update(){
  const t=current().currentTime;
  $('clock').textContent=fmt(t);$('seek').value=t;$('cursor').style.left=(100*t/dur)+'%';
  $('play').textContent=current().paused?'▶ 播放':'Ⅱ 暂停';
  panorama(t);
}
function start(){
  const a=current();
  a.play().catch(e=>{if(a===current()&&e.name!=='AbortError')$('message').textContent='无法播放，请检查同目录的 '+active+'.wav';});
}
function choose(k){
  if(!tracks[k])return;
  const a=current(), t=a.currentTime, resume=!a.paused;
  if(k!==active){a.pause();active=k;current().currentTime=t;if(resume)start();}
  document.documentElement.style.setProperty('--accent',colors[k]);
  Object.keys(buttons).forEach(key=>buttons[key].setAttribute('aria-pressed',key===k));
  $('save').href=k+'.wav';$('save').textContent='保存 '+k+'.wav';
  waveform(); update();
}
Object.keys(d.peaks).forEach(k=>{
  const a=tracks[k]=new Audio(); a.preload='metadata';a.src=k+'.wav';
  a.ontimeupdate=a.onplay=a.onpause=a.onended=()=>{if(a===current())update();};
  const btn=buttons[k]=add($('tracks'),'button',names[k]);btn.onclick=()=>choose(k);
  $('tracks').append($('save'));
});
$('play').onclick=()=>current().paused?start():current().pause();
function jump(t){current().currentTime=Math.max(0,Math.min(dur,t));update();}
$('seek').oninput=e=>jump(+e.target.value);
$('pan').onclick=e=>jump(dur*(e.offsetX-36)/($('pan').clientWidth-40));
window.onkeydown=e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;
  if(e.code==='Space'){e.preventDefault();$('play').click();}
  if(e.code==='KeyA')choose('A');
  if(e.code==='KeyB')choose('B');
  if(e.code==='KeyV')choose('Vocals');
};
function cue(el,t){
  const btn=add(el,'button',fmt(t));
  btn.onclick=()=>{jump(Math.max(0,t-.25));start();};
}
$('events').textContent=d.spectral.event_count+' 处'+(d.spectral.event_count>d.spectral.events.length?'，显示 '+d.spectral.events.length+' 处':'');
const cuts=d.spectral.events;
if(!cuts.length)add($('cuts'),'small','未检测到需标记的频谱事件。');
for(const e of cuts){
  const row=add($('cuts'),'div','','row');cue(row,e.start_s);
  add(row,'span',e.kind==='tonal'?'窄带音':'瞬态','tag');
  add(row,'span',Math.round(e.frequency_hz)+' Hz');
  add(row,'small','最多衰减 '+Math.abs(e.attenuation_db).toFixed(1)+' dB');
}
$('count').textContent=d.repeats.match_count+' 对';
if(!d.repeats.matches.length)add($('pairs'),'small','未找到符合条件的重复片段。');
for(const m of d.repeats.matches){
  const row=add($('pairs'),'div','','row');
  cue(row,m.start_s);add(row,'small','↔');cue(row,m.other_start_s);
  add(row,'span',m.kind==='vocal'?'人声':'伴奏','tag');add(row,'small',(m.end_s-m.start_s).toFixed(1)+' 秒');
}
const rounds=d.rounds||[];
if(tracks.B && rounds.length && !rounds.some(r=>r.accepted)){
  $('message').textContent='未采纳候选，B 沿用 A';
}
[d.baseline,...rounds].forEach((r,i)=>{
  const row=add($('rounds'),'div','','round');
  add(row,'span',i?'第 '+i+' 轮':'A · 基线');add(row,'span',r.score.toFixed(3),'numeric');
  const state=add(row,'span','');add(state,'span',i?(r.accepted?'采纳':'保留上版'):'初始结果',i&&r.accepted?'tag ok':'tag');
});
$('plans').textContent=JSON.stringify(rounds.map(r=>r.plan),null,2);
$('plans').parentElement.hidden=!rounds.length;
window.onresize=()=>{waveform();panorama(current().currentTime);spectrum();};
choose('A'); spectrum();
</script>
</html>
"""
