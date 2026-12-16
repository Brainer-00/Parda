"""Small HTML metric panels. No recognized text or identities are rendered."""
from html import escape
import json
from pathlib import Path


def stats(items):
    return '<div class="parda-metrics">' + "".join(
        f'<div class="parda-stat"><small>{escape(str(label))}</small><strong>{escape(str(value))}</strong></div>'
        for label, value in items) + "</div>"


def report_html():
    try:
        report = json.loads(Path("models/document_risk_report.json").read_text(encoding="utf-8"))
        test = report["metrics"]["test"]
        loss = report["loss"]
        train, val = loss["loss"], loss["val_loss"]
        if len(train) != len(val) or len(train) < 2:
            raise ValueError("Invalid loss history")
        lo, hi = min(train+val), max(train+val)
        def line(values):
            return " ".join(f"{40+i*540/(len(values)-1):.1f},{165-(v-lo)*130/max(hi-lo,1e-9):.1f}"
                            for i,v in enumerate(values))
        chart = f"""<section class="parda-chart"><h3>Training history</h3>
        <svg viewBox="0 0 620 200" role="img" aria-label="Training loss declines while validation loss rises">
        <g stroke="#44403c" stroke-dasharray="3 5"><path d="M40 35H580M40 78H580M40 122H580M40 165H580"/></g>
        <g fill="#a8a29e" font-size="11"><text x="1" y="39">{hi:.2f}</text><text x="1" y="169">{lo:.2f}</text>
        <text x="40" y="188">1</text><text x="564" y="188">{len(train)}</text></g>
        <polyline points="{line(train)}" fill="none" stroke="#f97316" stroke-width="3" stroke-linejoin="round"/>
        <polyline points="{line(val)}" fill="none" stroke="#a8a29e" stroke-width="2.5" stroke-linejoin="round"/>
        </svg><div class="parda-legend"><span class="orange">● Training</span><span>● Validation</span></div></section>"""
        table = '<section class="parda-chart"><h3>Held-out evaluation</h3><table><thead><tr><th>Method</th><th>Failures caught</th><th>False holds</th><th>Proceed</th></tr></thead><tbody>'
        for name in ("ann","rule","combined"):
            m = test[name]
            table += f'<tr><td>{name.upper()}</td><td>{m["tp"]}/{m["tp"]+m["fn"]}</td><td>{m["fp"]}/{m["fp"]+m["tn"]}</td><td>{m["proceed_coverage"]:.0%}</td></tr>'
        table += '</tbody></table><p class="parda-muted">20 synthetic test samples; only 2 incomplete masks. ANN is conservative and frequently withholds successful masks. Not validated on live cards, portraits or CCTV.</p></section>'
        return stats([("Parameters",289),("Samples",sum(x["count"] for x in report["counts"])),
                      ("Epochs",report["epochs"]),("Cutoff",f'{report["threshold"]:.4f}')])+chart+table
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return '<p class="parda-muted">Training report unavailable.</p>'
