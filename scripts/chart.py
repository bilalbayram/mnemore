"""Regenerate the original portable chart from a rebuilt report."""

import json

from experiments.paths import RUNS
from scripts.results import LABELS, load

TEMPLATE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>128K kaynakla kısa yanıt doğruluğu</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.4 var(--font-sans,system-ui);color:var(--foreground,CanvasText)}
main{max-width:800px;margin:auto}header{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin:4px 0 18px}
strong{font-weight:600;font-size:16px;letter-spacing:-.02em}
select{border:1px solid var(--border,#aaa);background:var(--card,Canvas);color:inherit;padding:5px 9px;border-radius:8px;font:inherit;max-width:100%}
#rows{display:grid;gap:13px}.row{display:grid;align-items:center;gap:12px;grid-template-columns:165px minmax(25px,1fr) 53px}
.key{font-size:13px}.track{height:15px;overflow:hidden;border-radius:4px;background:color-mix(in srgb,currentColor 7%,transparent)}
.fill{height:100%;border-radius:4px;background:var(--chart-2,#4877b3)}
[data-key=windows] .fill{background:var(--chart-1,#177963)}
[data-key=windows] .key{font-weight:650}
[data-key=closed] .fill,[data-key=tail] .fill{background:color-mix(in srgb,currentColor 38%,transparent)}
.score{font:600 13px var(--font-mono,monospace);font-variant-numeric:tabular-nums;text-align:right}
footer{font-size:12px;color:var(--muted-foreground,GrayText);margin:17px 0 4px;padding-top:10px;border-top:1px solid var(--border,#ddd)}
@media(max-width:475px){.row{grid-template-columns:126px minmax(20px,1fr) 42px;gap:6px}.key{font-size:12px}.score{font-size:12px}strong{font-size:15px}header{margin-bottom:12px}select{font-size:13px}.track{height:12px}}
</style></head>
<body><main>
<header><strong>Doğru yanıt sayısı</strong><select aria-label="Proje veya soru türü">
<option value="all">Tüm sorular</option><optgroup label="Proje"><option value="django">Django</option><option value="pytest">pytest</option><option value="rich">Rich</option></optgroup>
<optgroup label="Soru türü"><option value="direct">Değer bulma</option><option value="logic">Kodun davranışı</option><option value="multi">İki dosya</option></optgroup></select></header>
<div id="rows" aria-live="polite"></div>
<footer>Qwen3-4B-Instruct-2507 · Her projede 131.072 kaynak token’ı. Tam eşleşmede yalnızca yanıtın başındaki ve sonundaki boşluklar yok sayıldı.</footer>
<script>
const data=__DATA__,labels=__LABELS__,order=__ORDER__;
function draw(){
 const group=data[document.querySelector('select').value];
 document.getElementById('rows').innerHTML=order.map(k=>{
 const [a,n]=group[k];
 return `<div class="row" data-key="${k}"><span class="key">${labels[k]}</span><div class="track" title="%${(a*100/n).toFixed(1).replace('.',',')}"><div class="fill" style="width:${100*a/n}%"></div></div><span class="score">${a}/${n}</span></div>`;
 }).join('')
}
document.querySelector('select').addEventListener('change',draw);draw()
</script></main></body></html>"""


def render(destination=RUNS):
    data = load(destination / "results.json")
    scores = {
        group: {k: [v["correct"], v["n"]] for k, v in values.items()}
        for group, values in data["groups"].items()
    }
    order = sorted(LABELS, key=lambda k: -scores["all"][k][0])
    html = (
        TEMPLATE.replace("__DATA__", json.dumps(scores))
        .replace("__ORDER__", json.dumps(order))
        .replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False))
    )
    (destination / "comparison.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    render()
