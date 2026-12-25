"""Build a self-contained view of recorded aggregate scores. No network requests."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
PAGE = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mnemore · 300 soru</title>
<style>
:root{color-scheme:light dark;--ink:var(--foreground,light-dark(#1e2632,#eaf0f8));--dim:var(--muted-foreground,light-dark(#56606c,#aeb6bf));--line:var(--border,light-dark(#dadfe5,#41454b));--m:var(--chart-1,light-dark(#096d69,#45b9b2));--bm:var(--chart-2,light-dark(#4968b0,#98adf7));--no:var(--chart-3,light-dark(#ac6934,#d8985f))}
*{box-sizing:border-box}
body{margin:0;padding:0;color:var(--ink);font:14px/1.45 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{max-width:850px;margin:auto}
header{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
strong, b{font-weight:630}
select{max-width:100%;font:inherit;font-size:13px;padding:5px 9px;color:inherit;border:1px solid var(--line);border-radius:7px;background-color:var(--background,Canvas)}
#n{font-size:13px;color:var(--dim)}
#chart{margin-top:14px;display:grid;gap:14px}
.row{display:grid;grid-template-columns:1fr auto;gap:6px 9px;align-items:baseline}
.name{font-weight:550}
.score{font-weight:660;white-space:nowrap}
.score small{display:inline-block;text-align:right;color:var(--dim);font-size:13px;min-width:71px;font-weight:430;margin-left:6px}
.track{width:100%;height:13px;background:color-mix(in srgb,var(--ink) 7%,transparent);border-radius:4px;grid-column:1/-1;position:relative;overflow:hidden}
.track:after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent calc(100% - 1px),color-mix(in srgb,var(--background,Canvas) 65%,transparent) 0);background-size:25% 100%}
.bar{height:13px;border-radius:4px}
#note{font-size:13px;margin:14px 0 0;border-top:1px solid var(--line);padding:11px 0 2px;color:var(--dim)}
#note b{color:var(--ink)}
@media(max-width:430px){.name{font-size:13px}.score small{min-width:auto;margin-left:3px;font-size:12px}#chart{gap:11px}header{gap:6px}#n{font-size:12px}}
</style>
</head>
<body>
<main>
<header><select id="filter" aria-label="Soru kümesi">
<option value="all">1M · Tüm sorular</option>
<optgroup label="Proje"><option value="pytorch">PyTorch</option><option value="transformers">Transformers</option><option value="ray">Ray</option><option value="tensorflow">TensorFlow</option><option value="pandas">pandas</option></optgroup>
<optgroup label="Soru türü"><option value="default">Varsayılan değer</option><option value="branch">Koşullu dönüş</option><option value="description">Açıklamadan isim bulma</option><option value="link">Dosyalar arası bağlantı</option></optgroup>
<optgroup label="Ek analiz"><option value="without_description">Açıklama soruları hariç</option><option value="outside_128k">128K dışından kanıt gerektirenler</option></optgroup>
<option value="control">128K / 1M · Aynı 60 soru</option>
</select>
<span id="n"></span></header>
<section aria-live="polite" aria-atomic="true"><div id="chart"></div><p id="note"></p></section>
</main>
<script>
const groups=__RESULTS__;
const field=document.getElementById("filter");
const fmt=new Intl.NumberFormat("tr-TR",{minimumFractionDigits:1,maximumFractionDigits:1});
const names={windows:"Mnemore · 1M",matched:"Satır BM25 · 1M",closed:"Kaynaksız",small:"Mnemore · 128K",full128:"Tam metin · 128K"};
const palette={windows:"--m",matched:"--bm",closed:"--no",small:"--bm",full128:"--no"};
function draw(){
 let key=field.value, g=groups[key], ctl=key==="control", total=g.windows.n;
 document.getElementById("n").textContent=total+" soru · Tam eşleşme";
 document.getElementById("chart").innerHTML=(ctl?["small","windows","full128"]:["windows","matched","closed"]).map(k=>{
 const v=g[k],pct=v.correct/total*100;
 return '<div class="row"><span class="name">'+names[k]+'</span><span class="score">%'+fmt.format(pct)+' <small>'+v.correct+' / '+total+'</small></span><div class="track" aria-hidden="true"><div class="bar" style="width:'+pct+'%;background:var('+palette[k]+')"></div></div></div>';
 }).join("");
 document.getElementById("note").innerHTML=ctl?
 'Bu 60 sorunun tüm kanıtları ilk 131.072 token içinde. Dosyalar arası sorular bu karşılaştırmaya dahil değil.':
 'Tüm işaretli satırları Mnemore <b>'+g.windows.all_evidence+'</b>, satır BM25 <b>'+g.matched.all_evidence+'</b> soruda buldu. Modele ortalama <b>'+fmt.format(g.windows.avg_source)+'</b> ve <b>'+fmt.format(g.matched.avg_source)+'</b> kaynak token’ı gönderildi.';
}
field.addEventListener("change",draw);draw();
</script></body></html>
"""


def build(summary):
    data = {key: summary[key] for key in ("all", "control")}
    for sub in ("project", "kind"):
        data.update(summary[sub])
    for sub in ("without_description", "outside_128k"):
        data[sub] = summary["diagnostics"][sub]
    return PAGE.replace("__RESULTS__", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    scores = json.loads((BASE / "summary.json").read_bytes())
    (BASE / "results.html").write_text(build(scores), encoding="utf-8")
