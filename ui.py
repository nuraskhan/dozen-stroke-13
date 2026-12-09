"""Visual layer of the app: design tokens, CSS and the HTML blocks.

Everything here only builds strings. The model, the SHAP values and all numbers come
from app.py; this module decides how they look.
"""
from html import escape

# Design tokens (light / dark), taken from the designer's spec.
TOKENS = {
    "light": {"bg": "#F6F8FA", "surface": "#FFFFFF", "surface2": "#EEF2F6", "border": "#D9E0E7",
              "border2": "#B8C3CE", "text": "#0F1B26", "text2": "#4A5A6A", "text3": "#5F6F7F",
              "accent": "#14324D", "on-accent": "#FFFFFF", "accent-soft": "#E3ECF4",
              "low": "#1B66A8", "low-soft": "#E4F0FA", "low-fill": "#1B66A8",
              "elev": "#8A5A00", "elev-soft": "#FBF0D9", "elev-fill": "#E0A230",
              "flag": "#B3301C", "flag-soft": "#FBE9E5", "flag-fill": "#B3301C",
              "raise": "#8E2A8C", "raise-soft": "#F5E6F5", "lower": "#0D7269", "lower-soft": "#E0F2EF"},
    "dark": {"bg": "#0C141B", "surface": "#121D27", "surface2": "#1A2733", "border": "#2A3947",
             "border2": "#465A6C", "text": "#E8EEF4", "text2": "#A9B7C5", "text3": "#8D9CAB",
             "accent": "#CFE2F3", "on-accent": "#0C141B", "accent-soft": "#1D2E3E",
             "low": "#6DB3EC", "low-soft": "#12293D", "low-fill": "#3F8FD0",
             "elev": "#E8B341", "elev-soft": "#33280F", "elev-fill": "#E8B341",
             "flag": "#FF8A73", "flag-soft": "#3A1A14", "flag-fill": "#E5593F",
             "raise": "#E08FDD", "raise-soft": "#331A33", "lower": "#4CC4B4", "lower-soft": "#0F2E2B"},
}

GROTESK = "font-family:'Space Grotesk',Inter,sans-serif"

# Small text icons. (st.html removes inline SVG, so the icons are plain characters.)
ICON = {"info": "i", "low": "✓", "elev": "!", "flag": "!", "pulse": "∿", "up": "↑", "down": "↓"}
ROUND = {"info", "low", "elev", "flag"}          # drawn inside an outlined circle / badge


def icon(name, size=16, color=None, width=2):
    color = f"color:{color};" if color else ""
    if name in ROUND:
        radius = "3px" if name == "flag" else "50%"
        return (f'<span aria-hidden="true" style="flex:none;display:inline-flex;align-items:center;justify-content:center;'
                f'width:{size}px;height:{size}px;border:1.5px solid currentColor;border-radius:{radius};{color}'
                f'font-size:{size * 0.62:.0f}px;font-weight:700;line-height:1">{ICON[name]}</span>')
    return (f'<span aria-hidden="true" style="flex:none;{color}font-size:{size}px;font-weight:700;line-height:1">'
            f'{ICON[name]}</span>')


def css(theme):
    """Page CSS: tokens as CSS variables, our own blocks (.sre-*), and Streamlit widget tweaks."""
    variables = ";".join(f"--{k}:{v}" for k, v in TOKENS[theme].items())
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap');
:root{{{variables}}}
.stApp{{background:var(--bg);color:var(--text);font-variant-numeric:tabular-nums}}
.stMainBlockContainer{{max-width:1320px;padding-top:2.5rem;padding-bottom:3rem}}
header[data-testid="stHeader"]{{background:transparent}}

/* ---- our HTML blocks ---- */
.sre{{color:var(--text);font-family:Inter,system-ui,sans-serif;font-size:16px;line-height:1.5}}
.sre *{{box-sizing:border-box}}
.sre p{{margin:0}}
.sre h1,.sre h2,.sre h3{{margin:0;padding:0;color:var(--text)}}
.sre .eyebrow{{font-size:13px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--text3)}}
.sre .badge{{display:inline-flex;align-items:center;gap:6px;min-height:28px;padding:2px 10px;border:1px solid var(--border2);border-radius:999px;background:var(--surface);font-size:13px;font-weight:500;color:var(--text2)}}
.sre .h1{{{GROTESK};font-weight:600;font-size:clamp(32px,4.2vw,52px);line-height:1.1;letter-spacing:-.02em}}
.sre .h2{{{GROTESK};font-weight:600;font-size:clamp(24px,2.4vw,28px);line-height:1.2}}
.sre .h3{{font-size:16px;font-weight:600}}
.sre .lead{{max-width:680px;font-size:clamp(16px,1.5vw,19px);color:var(--text2)}}
.sre .card{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:clamp(16px,2.4vw,24px)}}
.sre .muted{{color:var(--text2)}}
.sre .small{{font-size:13px;color:var(--text3)}}
.sre .stack{{display:flex;flex-direction:column}}
.sre .big{{{GROTESK};font-weight:600;font-size:clamp(64px,8vw,132px);line-height:1;letter-spacing:-.03em}}
.sre .pill{{display:inline-flex;align-items:center;min-height:32px;padding:2px 14px;border-radius:999px;background:var(--accent-soft);font-size:15px;font-weight:600}}
.sre .gauge{{position:relative;padding:12px 0}}
.sre .gauge .zones{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px}}
.sre .gauge .zones div{{height:18px;border-radius:3px}}
.sre .gauge .marker{{position:absolute;top:0;bottom:0;width:6px;margin-left:-3px;border-radius:3px;background:var(--text);box-shadow:0 0 0 3px var(--surface);animation:sreSlide .9s cubic-bezier(.2,.8,.2,1)}}
@keyframes sreSlide{{from{{left:0}}}}
@keyframes sreFade{{from{{opacity:0;transform:translateY(6px)}}}}
.sre .appear{{animation:sreFade .45s ease-out}}
.sre .scale{{position:relative;height:18px;font-size:13px;color:var(--text3)}}
.sre .scale span{{position:absolute}}
.sre .legend{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--text2)}}
.sre .legend span{{display:inline-flex;align-items:center;gap:6px}}
.sre .banner{{display:flex;gap:12px;padding:16px;border-radius:12px}}
.sre .grid{{display:grid;gap:12px}}
.sre .tag{{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:14px;font-weight:600}}
.sre .row{{display:flex;flex-wrap:wrap;align-items:center;gap:6px 16px}}
.sre .row .lab{{flex:1 1 240px;min-width:0;display:flex;justify-content:space-between;gap:12px;font-size:14px}}
.sre .bar{{flex:3 1 280px;position:relative;height:22px;border-radius:4px;background:var(--surface2)}}
.sre .bar .base{{position:absolute;top:-5px;bottom:-5px;border-left:1px dashed var(--border2)}}
.sre .bar .fill{{position:absolute;top:3px;bottom:3px;border-radius:3px}}
.sre .bar .tip{{display:none;position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);padding:6px 10px;border-radius:6px;background:var(--text);color:var(--bg);font-size:13px;white-space:nowrap;z-index:2;pointer-events:none}}
.sre .bar:hover .tip{{display:block}}
.sre details{{color:var(--text)}}
.sre summary{{cursor:pointer;font-weight:500;min-height:32px}}
.sre .note{{display:flex;gap:12px;padding:16px;border:1px solid var(--border2);border-radius:12px;background:var(--surface2)}}
.sre .dashed{{padding:24px;border:1px dashed var(--border2);border-radius:14px;color:var(--text2)}}
.sre ul{{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:8px;color:var(--text2)}}
.sre .footer{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px 24px;padding-top:20px;border-top:1px solid var(--border);font-size:14px;color:var(--text3)}}
.sre .warn{{display:flex;gap:8px;font-size:14px;color:var(--elev)}}
.sre .ticks{{position:relative;height:24px;margin:-14px 8px 0}}
.sre .ticks span{{position:absolute;top:0;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;gap:2px;font-size:12px;color:var(--text3)}}
.sre .ticks i{{width:1px;height:6px;background:var(--border2)}}
@media (prefers-reduced-motion:reduce){{.sre .gauge .marker,.sre .appear{{animation:none}}}}

/* ---- Streamlit widgets, restyled to the design ---- */
div[class*="st-key-card_"]{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:clamp(16px,2.4vw,24px)}}
div[class*="st-key-chip_"] button{{min-height:56px;padding:8px 16px;border-radius:12px;border:1px solid var(--border2);justify-content:flex-start;text-align:left}}
div[class*="st-key-chip_"] button div[data-testid="stMarkdownContainer"]{{width:100%;text-align:left}}
div[class*="st-key-chip_"] button > div,div[class*="st-key-chip_"] button > div > div{{width:100%;justify-content:flex-start;text-align:left}}
div[class*="st-key-chip_"] button p{{font-size:15px;line-height:1.35}}
div[class*="st-key-chip_"] button[kind="primary"],div[class*="st-key-chip_"] button[kind="primary"] p,.st-key-cta button p{{color:var(--on-accent)}}
.st-key-cta button{{min-height:52px;border-radius:10px}}
.st-key-cta button p{{font-size:17px;font-weight:600}}
div[data-testid="stColumn"]:has(.st-key-result_panel){{position:sticky;top:1rem;align-self:flex-start}}
.st-key-result_panel{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:clamp(20px,2.4vw,32px)}}
div[data-testid="stExpander"] details{{border-radius:14px;border-color:var(--border);background:var(--surface)}}
@media (max-width:640px){{div[data-testid="stColumn"]:has(.st-key-result_panel){{position:static}}}}
</style>"""


def wrap(inner, extra_style=""):
    return f'<div class="sre" style="{extra_style}">{inner}</div>'


def hero():
    return wrap(f"""
<div class="stack" style="gap:16px">
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px">
    <span class="eyebrow">Team DoZeN · MSc machine-learning project</span>
    <span class="badge">{icon('info', 14)}Educational demo, not a diagnosis</span>
  </div>
  <h1 class="h1">Stroke Risk Explainer</h1>
  <p class="lead">Enter a patient profile to get a predicted stroke probability and see which factors raised or lowered it.</p>
  <p style="margin-top:8px;font-size:14px;font-weight:600;color:var(--text2)">Try an example patient</p>
</div>""")


def section_title(title, text=None):
    sub = f'<p class="muted" style="max-width:720px">{escape(text)}</p>' if text else ""
    return wrap(f'<div class="stack" style="gap:6px;margin-top:24px"><h2 class="h2">{escape(title)}</h2>{sub}</div>')


def card_title(title):
    return wrap(f'<h2 class="h3">{escape(title)}</h2>')


def glucose_ticks():
    """Tick marks under the glucose slider at the clinical bands (slider range 40 to 400)."""
    def left(v):
        return f"{(v - 40) / 360 * 100:.1f}%"
    return wrap(f"""
<div class="ticks" aria-hidden="true"><span style="left:{left(140)}"><i></i>140</span><span style="left:{left(200)}"><i></i>200</span></div>
<p class="small">Ticks mark the clinical bands at 140 and 200 mg/dL.</p>""")


def range_warning(text):
    return wrap(f'<p class="warn">{icon("elev", 18)}{escape(text)}</p>')


def gauge_position(p, prevalence, threshold):
    """Marker position (0..1) on a gauge whose three zones have equal width."""
    if p < prevalence:
        return p / prevalence / 3
    if p < threshold:
        return (1 + (p - prevalence) / (threshold - prevalence)) / 3
    return (2 + min(1.0, (p - threshold) / (0.50 - threshold))) / 3


def zone_of(p, prevalence, threshold):
    return "low" if p < prevalence else ("elev" if p < threshold else "flag")


def result_panel(p, prevalence, threshold):
    """Right-hand panel. p=None draws the empty state."""
    prev, thr = f"{prevalence:.1%}", f"{threshold:.1%}"
    zone = zone_of(p, prevalence, threshold) if p is not None else None
    zones = {
        "low": ("Below average", f"This estimate is below the {prev} average, so the model does not flag this profile. "
                                 f"A low score does not rule out stroke."),
        "elev": ("Elevated", f"This estimate is above the {prev} average but under the {thr} threshold, "
                             f"so the model does not flag this profile."),
        "flag": ("Flagged", f"This estimate is at or above the {thr} decision threshold, so the model flags this "
                            f"profile. In the test data about 1 in 4 flagged patients had a stroke."),
    }

    if p is None:
        top = f"""
<div class="stack" style="gap:12px">
  <span style="display:flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:12px;background:var(--surface2);color:var(--text2)">{icon('pulse', 22)}</span>
  <h2 style="{GROTESK};font-size:24px;font-weight:600;line-height:1.2">No estimate yet</h2>
  <p class="muted">Fill in the patient profile or pick an example, then select Estimate stroke risk. The probability, its risk zone and the explanation appear here.</p>
</div>"""
        label = "Risk gauge with three zones: below average, elevated and flagged. No estimate yet."
        marker, banner = "", ""
    else:
        name, sentence = zones[zone]
        top = f"""
<div class="stack appear" style="gap:12px">
  <span style="font-size:15px;font-weight:600;color:var(--text2)">Predicted stroke probability</span>
  <div class="big">{p:.1%}</div>
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px">
    <span class="pill">{p / prevalence:.1f}× the average patient</span>
    <span class="small" style="font-size:14px">Average patient: {prev}</span>
  </div>
</div>"""
        label = f"Risk gauge: {p:.1%}, in the {name.lower()} zone"
        marker = f'<div class="marker" style="left:{gauge_position(p, prevalence, threshold) * 100:.2f}%"></div>'
        banner = f"""
<div role="status" class="banner appear" style="background:var(--{zone}-soft);border:1px solid var(--{zone})">
  {icon(zone, 24, f'var(--{zone})')}
  <div class="stack" style="gap:2px"><strong style="font-size:17px;color:var(--{zone})">{name}</strong><span>{sentence}</span></div>
</div>"""

    def opacity(z):
        return 0.35 if p is None else (1 if z == zone else 0.3)

    return wrap(f"""
<div class="stack" style="gap:24px" aria-live="polite">
  {top}
  <div class="stack" style="gap:8px">
    <div class="gauge" role="img" aria-label="{label}">
      <div class="zones">
        <div style="border-radius:9px 3px 3px 9px;background:var(--low-fill);opacity:{opacity('low')}"></div>
        <div style="background:var(--elev-fill);opacity:{opacity('elev')}"></div>
        <div style="border-radius:3px 9px 9px 3px;background:var(--flag-fill);opacity:{opacity('flag')}"></div>
      </div>{marker}
    </div>
    <div class="scale" aria-hidden="true"><span style="left:0">0%</span><span style="left:33.33%;transform:translateX(-50%)">{prev}</span><span style="left:66.67%;transform:translateX(-50%)">{thr}</span><span style="right:0">50%+</span></div>
    <div class="legend" style="margin-top:4px">
      <span>{icon('low', 16, 'var(--low)')}Below average, under {prev}</span>
      <span>{icon('elev', 16, 'var(--elev)')}Elevated, {prev} to {thr}</span>
      <span>{icon('flag', 16, 'var(--flag)')}Flagged, {thr} and above</span>
    </div>
  </div>
  {banner}
  <p class="small">Educational demo. Not a medical device and not a diagnosis.</p>
</div>""")


def signed(v):
    return ("+" if v >= 0 else "−") + f"{abs(v):.2f}"


def direction(v):
    return "raises risk" if v >= 0 else "lowers risk"


def factor_cards(factors):
    """Top factors as cards. factors: list of dicts with name, val, shap (largest first)."""
    cards = []
    for f in factors:
        kind = "raise" if f["shap"] >= 0 else "lower"
        cards.append(f"""
<div class="card stack appear" style="gap:4px;padding:16px">
  <span class="muted" style="font-size:14px">{escape(f['name'])}</span>
  <span style="font-size:20px;font-weight:600">{escape(f['val'])}</span>
  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:8px">
    <span class="tag" style="background:var(--{kind}-soft);color:var(--{kind})">{icon('up' if kind == 'raise' else 'down', 16, width=2.5)}{direction(f['shap'])}</span>
    <span style="{GROTESK};font-size:24px;font-weight:600">{signed(f['shap'])}</span>
  </div>
</div>""")
    return wrap(f'<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr))">{"".join(cards)}</div>')


def waterfall(rows, base, base_p, p):
    """HTML waterfall on the log-odds scale. rows: list of dicts with label, shap (in drawing order)."""
    cum, c = [base], base
    for r in rows:
        r["from"], c = c, c + r["shap"]
        r["to"] = c
        cum.append(c)
    lo, hi = min(cum), max(cum)
    span = (hi - lo) or 1.0

    def x(v):
        return 5 + (v - lo) / span * 90

    base_left = f"{x(base):.2f}%"

    def row(label, value, color, weight, left, width, tip):
        return f"""
<div class="row">
  <div class="lab"><span style="font-weight:{weight}">{escape(label)}</span><span style="font-weight:600;color:{color}">{value}</span></div>
  <div class="bar" role="img" aria-label="{escape(tip)}"><span class="base" style="left:{base_left}"></span><span class="fill" style="left:{left};width:{width};background:{color}"></span><span class="tip">{escape(tip)}</span></div>
</div>"""

    out = [row("Baseline (model average)", f"{base_p:.1%}", "var(--text)", 600, f"calc({base_left} - 3px)", "6px",
               f"Start: model baseline, {base_p:.1%}")]
    text = []
    for r in rows:
        color = "var(--raise)" if r["shap"] >= 0 else "var(--lower)"
        tip = f"{r['label']}: {direction(r['shap'])}, {signed(r['shap'])}"
        out.append(row(r["label"], signed(r["shap"]), color, 400, f"{x(min(r['from'], r['to'])):.2f}%",
                       f"{max(abs(r['shap']) / span * 90, 0.8):.2f}%", tip))
        text.append(f"{r['label']} {direction(r['shap'])} ({signed(r['shap'])})")
    out.append(row("This patient", f"{p:.1%}", "var(--text)", 600, f"calc({x(c):.2f}% - 3px)", "6px",
                   f"End: this patient, {p:.1%}"))
    chart_text = (f"Starting from the model baseline at {base_p:.1%}: " + "; ".join(text)
                  + f". Final estimate for this patient: {p:.1%}.")

    return wrap(f"""
<div class="card stack appear" style="gap:16px">
  <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 16px">
    <h3 class="h3">From the model baseline to this patient</h3>
    <div class="legend" style="font-size:14px">
      <span><span style="width:14px;height:14px;border-radius:3px;background:var(--raise)"></span>Raises risk (+)</span>
      <span><span style="width:14px;height:14px;border-radius:3px;background:var(--lower)"></span>Lowers risk (−)</span>
    </div>
  </div>
  <div class="stack" style="gap:10px">{"".join(out)}</div>
  <details style="padding-top:12px;border-top:1px solid var(--border)">
    <summary>How to read this chart</summary>
    <p class="muted" style="margin-top:8px;max-width:760px">Start at the top row, the model's baseline ({base_p:.1%}). Each bar then moves the estimate: bars marked + push it up, bars marked − pull it down, and longer bars matter more. The last row is this patient's probability. The dashed line marks the baseline. Contributions are SHAP values and add up on the log-odds scale, so they do not convert one-to-one into percentage points. The baseline is the model's average output on that scale, which is why it is lower than the average stroke rate.</p>
  </details>
  <details>
    <summary>Read the chart as text</summary>
    <p class="muted" style="margin-top:8px;max-width:760px">{escape(chart_text)}</p>
  </details>
</div>""")


def bmi_note():
    return wrap(f"""
<div role="note" class="note">{icon('info', 22)}
  <span><strong>BMI is unknown for this patient.</strong> The model raises the risk for a missing BMI because of how the data were recorded, not for a medical reason.</span>
</div>""")


def empty_explanation():
    return wrap('<div class="dashed">Run an estimate to see the top factors and the waterfall chart for that patient.</div>')


def about(metrics, threshold):
    caught, strokes = metrics["test_strokes_caught"], metrics["test_strokes"]
    tiles = [("PR-AUC", f"{metrics['test_pr_auc']:.3f}", "Precision-recall, test set"),
             ("ROC-AUC", f"{metrics['test_roc_auc']:.3f}", "Ranking quality, test set"),
             ("Strokes caught", f"{caught} of {strokes}", f"{caught / strokes:.0%} recall"),
             ("False alarms", f"{metrics['test_false_alarms']}", "At the threshold"),
             ("Decision threshold", f"{threshold:.1%}", "Flag at or above")]
    tile_html = "".join(f"""
<div class="card stack" style="gap:4px;padding:16px"><span class="muted" style="font-size:14px">{a}</span>
<span style="{GROTESK};font-size:clamp(24px,2.4vw,32px);font-weight:600;line-height:1.2">{b}</span><span class="small">{c}</span></div>"""
                        for a, b, c in tiles)
    return wrap(f"""
<div class="stack" style="gap:20px">
  <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(min(148px,100%),1fr))">{tile_html}</div>
  <div class="grid" style="gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))">
    <div class="card stack" style="gap:12px">
      <h3 class="h3">Research question and result</h3>
      <p class="muted">Do explicit age-interaction features (age × hypertension, age × heart disease, age × glucose, age²) improve stroke prediction under severe class imbalance, and only for a linear model? They did not: no gain for Logistic Regression and a small loss for the tree ensembles, so the hypothesis was rejected.</p>
      <p class="muted">The deployed model is a tuned Gradient Boosting classifier inside a scikit-learn Pipeline. At a {threshold:.1%} decision threshold it caught {caught} of {strokes} test strokes with {metrics['test_false_alarms']} false alarms (PR-AUC {metrics['test_pr_auc']:.3f}, ROC-AUC {metrics['test_roc_auc']:.3f}). Trained on {metrics['n_train']:,} patients, tested once on {metrics['n_test']:,}.</p>
    </div>
    <div class="card stack" style="gap:12px">
      <h3 class="h3">Limitations</h3>
      <ul>
        <li>Misses young patients without classic risk factors. A low score must not be used to rule out stroke.</li>
        <li>Smoking status is effectively unused by the model: only "unknown" survived feature selection.</li>
        <li>A missing BMI raises risk as a data artefact, not a medical signal.</li>
        <li>Probabilities are not calibrated, and the test set has only {strokes} strokes.</li>
        <li>Gender, marital status and most work types were removed by feature selection, so changing them does not change the estimate.</li>
      </ul>
    </div>
  </div>
</div>""")


def footer():
    return wrap('<div class="footer" style="margin-top:24px"><span>Educational demo by team DoZeN. Not a medical device and not a diagnosis.</span>'
                '<span>No login. No data is stored.</span></div>')
