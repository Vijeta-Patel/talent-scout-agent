"""HTML view of the market brief for the Streamlit app.

Display only. The citations are not chosen here: `write_brief` stores them in
the brief (`brief["citations"]`, `brief["sources"]`, see citations.py), and this
view draws them as small numbers linking to the ads, plus a Sources list. The
Markdown download and sources.csv use the same numbers.
"""
from __future__ import annotations

import html
from typing import Any

from .citations import date_text as _date
from .citations import money as _money

e = html.escape

# small "opens in a new tab" arrow after each source title
ARROW = '<span class="ext" aria-hidden="true">↗</span>'


class Marks:
    """Draws stored citation numbers as links with a hover card."""

    def __init__(self, sources: list[dict[str, Any]]) -> None:
        self.by_n = {s["n"]: s for s in sources}

    def __call__(self, nums: list[int] | None) -> str:
        out = []
        for n in nums or []:
            s = self.by_n.get(n)
            if not s:
                continue
            out.append(
                f'<span class="cite"><a href="{e(s["url"])}" target="_blank" rel="noopener">{n}</a>'
                f'<span class="pop"><span class="pop-title">{e(s["title"])}</span>'
                f'<span class="pop-line">{e(s["employer"])}, {e(s["location"])}</span>'
                f'<span class="pop-line">{e(s["pay"])}, posted {_date(s["posted"])}</span>'
                f'<span class="pop-hint">click the number to open the ad on Adzuna</span></span></span>')
        return "".join(out)


def render(brief: dict[str, Any], facts: dict[str, Any], posts: list[dict[str, Any]]) -> str:
    d = facts.get("demand") or {}
    comp = facts.get("compensation") or {}
    cur = comp.get("currency") or brief["recommendations"]["salary_band"].get("currency", "")
    cites = brief.get("citations") or {}
    sources = brief.get("sources") or []
    c = Marks(sources)
    st_c = cites.get("stats") or {}
    outlook = brief["hiring_outlook"]
    tone = {"Favourable": "good", "Competitive": "mid", "Hard to fill": "bad"}.get(outlook["rating"], "mid")

    parts: list[str] = ['<article class="rep">']

    # header
    parts.append(
        f'<header class="rep-head"><h1>{e(brief["role"])} in {e(brief["location"])}</h1>'
        f'<p class="rep-meta">Market brief from {d.get("relevant_postings", len(posts))} live job postings, '
        f'{_date(brief["generated_at"])}. Data from the '
        f'<a href="https://www.adzuna.co.uk" target="_blank" rel="noopener">Adzuna API</a>. '
        f'Small numbers link to the job ads behind each claim.</p></header>'
    )

    # outlook + summary
    parts.append(
        f'<section class="outlook {tone}"><p class="label">hiring outlook</p>'
        f'<p class="outlook-rating">{e(outlook["rating"])}</p>'
        f'<p class="outlook-reason">{e(outlook["reason"])}{c(cites.get("outlook"))}</p></section>'
    )

    # key numbers
    n_pay = comp.get("postings_with_disclosed_pay", 0)
    stats = [
        (str(d.get("relevant_postings", len(posts))), "relevant postings", c(st_c.get("relevant"))),
        (str(d.get("distinct_employers", "n/a")), "employers hiring", ""),
        (_money(comp.get("median"), cur), f"median annual pay, from {n_pay} that disclose it", c(st_c.get("pay"))),
        (str(d.get("posted_last_7_days", "n/a")), "posted in the last 7 days", c(st_c.get("recent"))),
    ]
    parts.append('<section class="stats">' + "".join(
        f'<div class="stat"><p class="stat-num">{e(num)}</p><p class="stat-label">{e(lbl)}{cite}</p></div>'
        for num, lbl, cite in stats) + "</section>")

    parts.append(f'<section><h2>Summary</h2><p class="lead">{e(brief["summary"])}'
                 f'{c(cites.get("summary"))}</p></section>')

    # insights
    rows = []
    ins_c = cites.get("insights") or []
    for i, ins in enumerate(brief["insights"]):
        conf = ins["confidence"]
        why = e(ins.get("confidence_reason") or "")
        rows.append(
            f'<li class="insight"><p class="insight-text">{e(ins["finding"])}{c(ins_c[i] if i < len(ins_c) else [])}</p>'
            f'<p class="insight-meta"><span class="conf {conf.lower()}" title="{why}">{conf.lower()} confidence</span>'
            f'based on {ins["supporting_postings"]} postings</p></li>'
        )
    parts.append('<section><h2>What the postings show</h2><ul class="insights">' + "".join(rows) + "</ul></section>")

    # recommendations
    rec = brief["recommendations"]
    band = rec["salary_band"]
    band_txt = (f"{_money(band.get('low'), band.get('currency', cur))} to {_money(band.get('high'), band.get('currency', cur))} a year"
                if band.get("low") is not None else "Not enough disclosed pay to suggest a band")
    chips = "".join(f'<span class="chip">{e(s)}{c((cites.get("lead_skills") or {}).get(s))}</span>' for s in rec["lead_skills"])
    parts.append(
        '<section><h2>Recommendations</h2><dl class="recs">'
        f'<dt>Job title to post</dt><dd>{e(rec["job_title"])}{c(cites.get("job_title"))}</dd>'
        f'<dt>Salary band</dt><dd>{e(band_txt)}{c(cites.get("salary_band"))}'
        f'<span class="basis">{e(band.get("basis", ""))}</span></dd>'
        f'<dt>Lead the job description with</dt><dd class="chips">{chips}</dd></dl></section>'
    )

    # employers and skills, with bars
    def bars(items: list[tuple[str, int, list[int] | None]]) -> str:
        top = max((n for _, n, _ in items), default=1) or 1
        return "".join(
            f'<li><span class="bar-name">{e(name)}{c(src)}</span><span class="bar-n">{n}</span>'
            f'<span class="bar"><span style="width:{max(4, round(100 * n / top))}%"></span></span></li>'
            for name, n, src in items)

    ec, sc = cites.get("employers") or {}, cites.get("skills") or {}
    emps = [(x["employer"], x["postings"], ec.get(x["employer"])) for x in d.get("top_employers", [])[:6]]
    sks = [(x["skill"], x["postings"], sc.get(x["skill"])) for x in (facts.get("skills") or {}).get("top_skills", [])[:6]]
    parts.append(
        '<section class="twocol"><div><h2>Who is hiring</h2><p class="sub">Postings per employer</p>'
        f'<ul class="bars">{bars(emps)}</ul></div>'
        '<div><h2>Skills asked for</h2><p class="sub">Postings that mention each skill</p>'
        f'<ul class="bars">{bars(sks)}</ul></div></section>'
    )

    # run notes
    rn = brief.get("run_notes") or {}
    notes = [f'Asked: {e(q.get("question", ""))} Answer: <b>{e(q.get("answer", ""))}</b>' for q in rn.get("questions_and_answers", [])]
    if rn.get("plan_review"):
        notes.append(f'Search plan: {e(rn["plan_review"])}')
    notes.append(f'Postings fetched {rn.get("postings_fetched", 0)}, analysed {rn.get("postings_analysed", 0)}, '
                 f'broadening retries {rn.get("broaden_retries", 0)}.')
    notes += [f'Assumption: {e(a)}' for a in rn.get("assumptions", [])]
    notes += [f'Note: {e(x)}' for x in rn.get("errors", [])]
    parts.append('<section class="notes"><h2>How this brief was made</h2><ul>'
                 + "".join(f"<li>{x}</li>" for x in notes) + "</ul></section>")

    # sources
    src = []
    for x in sources:
        src.append(
            f'<li><span class="src-n">{x["n"]}</span><div><a href="{e(x["url"])}" target="_blank" rel="noopener">'
            f'{e(x["title"])}{ARROW}</a><p>{e(x["employer"])}, {e(x["location"])}. {e(x["pay"])}, posted '
            f'{_date(x["posted"])}</p></div></li>')
    parts.append(f'<section class="sources"><h2>Sources</h2><p class="sub">{len(sources)} cited, '
                 f'of {len(posts)} analysed. All of them, with links, are in sources.csv below.</p>'
                 f'<ol>{"".join(src)}</ol></section>')
    parts.append("</article>")
    return "".join(parts)


CSS = """
<style>
.rep { color:var(--ink); padding:4px 0 8px; }
.rep p, .rep li, .rep dd, .rep dt { font-size:15.5px; line-height:1.7; font-weight:300; margin:0; }
.rep b, .rep strong { font-weight:600; }
.rep h1 { font-family:var(--display); font-size:34px; line-height:1.15; font-weight:500; letter-spacing:-0.01em;
          margin:0 0 10px; padding:0; color:var(--ink); }
.rep h2 { font-family:var(--display); font-size:22px; line-height:1.3; font-weight:500; letter-spacing:-0.01em;
          margin:0 0 12px; padding:0; color:var(--ink); }
.rep section { margin-top:40px; }
.rep ul, .rep ol { padding-left:0 !important; margin:0 !important; list-style:none; }
.rep li { margin:0 !important; }
.rep a { color:var(--accent); text-decoration:none; }
.rep a:hover { text-decoration:underline; }
.rep .label { font-family:var(--mono); font-size:11px !important; color:var(--faint); line-height:1.4 !important; }
.rep-meta { font-family:var(--mono); color:var(--faint); font-size:11.5px !important; line-height:1.6 !important; }
.rep .sub { font-family:var(--mono); color:var(--faint); font-size:11px !important; margin:-6px 0 12px !important; }
.rep .ext { margin-left:6px; font-size:13px; color:var(--accent); }
.cite { position:relative; display:inline-block; vertical-align:super; line-height:1; }
.cite > a { font-family:var(--mono); font-size:11px; font-weight:500; margin:0 1px 0 2px; color:var(--accent) !important; }
.cite .pop { display:none; position:absolute; left:50%; top:100%; transform:translateX(-50%); z-index:30; margin-top:6px;
             width:290px; background:var(--night); color:#fff; border-radius:12px; padding:12px 14px;
             box-shadow:0 8px 30px rgba(0,0,0,.25); text-align:left; }
.cite:hover .pop, .cite:focus-within .pop { display:block; }
.pop span { display:block; font-family:var(--sans); font-size:12.5px; line-height:1.45; font-weight:300; }
.pop .pop-title { font-weight:500; font-size:13px; margin-bottom:4px; }
.pop .pop-line { color:rgba(255,255,255,.75); }
.pop .pop-hint { font-family:var(--mono); font-size:10px; color:rgba(255,255,255,.5); margin-top:6px; }
.outlook-rating { font-family:var(--display); font-size:30px !important; font-weight:500 !important; line-height:1.25 !important; }
.outlook.good .outlook-rating { color:var(--accent); } .outlook.mid .outlook-rating { color:var(--orange); }
.outlook.bad .outlook-rating { color:#c2410c; }
.outlook-reason { max-width:68ch; margin-top:4px !important; }
.stats { display:grid; grid-template-columns:repeat(4,1fr); gap:0; background:var(--card); border-radius:14px; }
.stat { padding:16px 18px; } .stat + .stat { border-left:1px solid var(--line); }
.stat-num { font-family:var(--display); font-size:28px !important; font-weight:500 !important; line-height:1.2 !important;
            font-variant-numeric:tabular-nums; }
.stat-label { font-family:var(--mono); color:var(--faint); font-size:11px !important; line-height:1.5 !important; margin-top:6px !important; }
.lead { font-size:17px !important; line-height:1.7 !important; max-width:68ch; }
.insights { list-style:none; padding:0; margin:0; }
.insight { padding:16px 0 !important; border-top:1px solid var(--line); }
.insight:last-child { border-bottom:1px solid var(--line); }
.insight-meta { font-family:var(--mono); color:var(--faint); font-size:11px !important; margin-top:6px !important; }
.conf { margin-right:10px; font-weight:500; } .conf.high { color:var(--accent); } .conf.medium { color:var(--ink); }
.conf.low { color:var(--orange); }
.recs { display:grid; grid-template-columns:200px 1fr; gap:14px 20px; margin:0; }
.recs dt { font-family:var(--mono); color:var(--faint); font-size:11.5px !important; padding-top:4px; }
.recs dd { margin:0; font-weight:500 !important; }
.basis { display:block; font-family:var(--mono); font-weight:400; color:var(--faint); font-size:11px; line-height:1.5; margin-top:2px; }
.chips { display:flex; flex-wrap:wrap; gap:8px; }
.chip { font-weight:400; font-size:14px; background:var(--card); border-radius:10px; padding:4px 10px; }
.twocol { display:grid; grid-template-columns:1fr 1fr; gap:36px; }
.bars { list-style:none; padding:0; margin:0; }
.bars li { display:grid; grid-template-columns:1fr auto; align-items:center; gap:3px 12px; padding:6px 0; }
.bar-name { font-size:14.5px !important; } .bar-n { font-family:var(--mono); font-size:12px; color:var(--muted); }
.bar { grid-column:1 / -1; height:5px; background:var(--warm); border-radius:3px; overflow:hidden; }
.bar span { display:block; height:100%; background:var(--accent); border-radius:3px; opacity:.75; }
.notes ul { padding-left:18px !important; list-style:disc; } .notes li { color:var(--muted); font-size:14px !important; padding:2px 0; }
.sources ol { list-style:none; padding:0; margin:0; }
.sources li { display:flex; gap:12px; padding:6px 0; align-items:baseline; }
.src-n { flex:none; width:22px; text-align:right; font-family:var(--mono); font-size:11px; color:var(--faint); }
.sources a { color:var(--ink) !important; font-size:14.5px; font-weight:400; }
.sources a:hover { color:var(--accent) !important; }
.sources p { font-family:var(--mono); color:var(--faint); font-size:11px !important; line-height:1.5 !important; }
@media (max-width: 700px) { .stats { grid-template-columns:1fr 1fr; } .stat:nth-child(3) { border-left:none; }
  .twocol, .recs { grid-template-columns:1fr; } }
</style>
"""
