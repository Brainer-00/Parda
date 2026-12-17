"""Render actual model metrics with accessible SVG charts."""
from html import escape
import json
import math
from pathlib import Path
from .icons import icon
from parda.self_assessment import RiskModel


def stats(items):
    return '<div class="parda-metrics">' + "".join(
        f'<div class="parda-stat"><small>{escape(str(label))}</small><strong>{escape(str(value))}</strong></div>'
        for label, value in items) + "</div>"


def report_html():
    try:
        report = json.loads(Path("models/document_risk_report.json").read_text(encoding="utf-8"))
        model = RiskModel.load(Path("models/document_risk.json"))
        if not math.isclose(report["threshold"],model.threshold,rel_tol=0,abs_tol=1e-8):
            raise ValueError("Report cutoff differs from bundled model")
        test = report["metrics"]["test"]
        train, val = report["loss"]["loss"], report["loss"]["val_loss"]
        n = len(train)
        if n != len(val) or n != report["epochs"] or n < 2 or not all(math.isfinite(x) and x >= 0 for x in train+val):
            raise ValueError("Invalid loss history")
        lo = math.floor(min(train+val)*20)/20
        hi = max(math.ceil(max(train+val)*20)/20,lo+.05)
        best = min(range(n),key=val.__getitem__)
        def x(i): return 58+i*650/(n-1)
        def y(v): return 230-(v-lo)*185/(hi-lo)
        def line(values): return " ".join(f"{x(i):.1f},{y(v):.1f}" for i,v in enumerate(values))
        grid = ""
        for i in range(5):
            v = lo+(hi-lo)*i/4
            yy = y(v)
            grid += f'<path d="M58 {yy:.1f}H708" stroke="#39332e" stroke-dasharray="3 5"/><text x="47" y="{yy+4:.1f}" text-anchor="end">{v:.3f}</text>'
        for i in sorted({0,n//4,n//2,3*n//4,n-1}):
            grid += f'<text x="{x(i):.1f}" y="251" text-anchor="middle">{i+1}</text>'
        dots = ""
        for name,values,color in (("Training",train,"#f97316"),("Validation",val,"#93c5fd")):
            for i,v in enumerate(values):
                dots += f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.5" fill="{color}" stroke="#1c1917" stroke-width="1"><title>{name} · epoch {i+1} · {v:.5f}</title></circle>'
        area = " L".join(f"{x(i):.1f} {y(v):.1f}" for i,v in enumerate(train))
        chart = f"""<section class="parda-chart"><div class="parda-chart-head"><h3>{icon("model")} Training history</h3><span class="parda-chart-tag">Best validation · epoch {best+1}</span></div>
        <svg class="parda-chart-plot" viewBox="0 0 748 279" role="img" aria-label="Training and validation binary cross-entropy loss by epoch">
        <defs><linearGradient id="parda-loss-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f97316" stop-opacity=".20"/><stop offset="100%" stop-color="#f97316" stop-opacity="0"/></linearGradient></defs>
        <g fill="#a8a29e" font-size="11">{grid}<text x="383" y="273" text-anchor="middle">Epoch</text><text x="58" y="23">Loss (BCE)</text></g>
        <path d="M{x(0):.1f} 230 L{area} L708 230 Z" fill="url(#parda-loss-fill)"/>
        <path d="M{x(best):.1f} 45V230" stroke="#a8a29e" stroke-dasharray="4 4"/>
        <polyline points="{line(train)}" fill="none" stroke="#f97316" stroke-width="2.8" stroke-linejoin="round"/>
        <polyline points="{line(val)}" fill="none" stroke="#93c5fd" stroke-width="2.5" stroke-linejoin="round"/>
        {dots}</svg><div class="parda-legend"><span><i style="background:#f97316"></i>Training</span><span><i style="background:#93c5fd"></i>Validation</span></div></section>"""
        bars = '<section class="parda-chart"><div class="parda-chart-head"><h3>'+icon("review")+' Proceed / withhold</h3></div>'
        table = '<section class="parda-chart"><div class="parda-chart-head"><h3>'+icon("ann")+' Held-out evaluation</h3></div><table><thead><tr><th>Method</th><th>Missed failures</th><th>False holds</th><th>Failures caught</th></tr></thead><tbody>'
        for name in ("ann","rule","combined"):
            m = test[name]
            total = m["n"]
            if (total <= 0 or sum(m[k] for k in ("tn","fp","fn","tp")) != total
                    or any(type(m[k]) is not int or m[k] < 0 for k in ("tn","fp","fn","tp"))
                    or total != test["ann"]["n"]):
                raise ValueError("Invalid sample count")
            proceed = (m["tn"]+m["fn"])/total
            hold = (m["tp"]+m["fp"])/total
            bars += f'<div class="parda-eval-row"><span>{name.upper()}</span><div class="parda-eval-bar" aria-label="{proceed:.0%} proceed, {hold:.0%} withhold"><span title="Proceed: {proceed:.0%}" style="width:{proceed*100:.3f}%;background:#93c5fd"></span><span title="Withhold: {hold:.0%}" style="width:{hold*100:.3f}%;background:#f97316"></span></div><span class="parda-eval-value">{proceed:.0%}</span></div>'
            table += f'<tr><td>{name.upper()}</td><td>{m["fn"]}</td><td>{m["fp"]}/{m["fp"]+m["tn"]}</td><td>{m["tp"]}/{m["tp"]+m["fn"]}</td></tr>'
        bars += '<div class="parda-legend"><span><i style="background:#93c5fd"></i>Proceed</span><span><i style="background:#f97316"></i>Withhold</span></div></section>'
        table += '</tbody></table></section>'
        ann = test["ann"]
        note = (f'<p class="parda-note">Historical training report · {ann["n"]} synthetic test samples, '
                f'including {ann["tp"]+ann["fn"]} incomplete masks. The ANN falsely withheld '
                f'{ann["fp"]} successful masks. Not validated for real IDs, live cameras or CCTV.</p>')
        return stats([("Parameters",sum(w.size for w in model.weights)),("Samples",sum(x["count"] for x in report["counts"])),
                      ("Epochs",report["epochs"]),("Cutoff",f'{report["threshold"]:.4f}')])+chart+'<div class="parda-eval-grid">'+bars+table+'</div>'+note
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return '<p class="parda-muted">Training report unavailable.</p>'
