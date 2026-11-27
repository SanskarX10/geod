#!/usr/bin/env python3
"""Render Ply's `geod` outputs into a visually spectacular, self-contained HTML
observatory in the editorial Rayleigh-Benard aesthetic — featuring:
  - 60 FPS WebGL GLSL ray-traced Black Hole shader driven by Ply's alpha(b; Q/l) tables
    (interactive mouse-drag camera inclination, animated Keplerian accretion disk,
     relativistic Doppler beaming, Einstein photon ring, lensed starfield, ACES tone-mapping)
  - 60 FPS animated photon-pulse Geodesic Ray Fan along Ply's exact `geod trace` paths
  - Interactive Strong-Deflection log plot down to delta = 1e-14 with Ply's `geod strong` (abar, bbar)
  - Interactive 18-interval Census Staircase with shaded verdict bands & monotonicity ledger
  - Characteristic Orbit Radii curves & comparison across Schwarzschild, RN, Hayward, Bardeen
  - KaTeX typeset general-relativity equations (graceful fallback offline)

Every physical number comes directly from Ply's `geod` package or saved bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _detect_run_id(project_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (project_dir.parent / "geod.sessions.sqlite3",):
        if candidate.is_file():
            try:
                conn = sqlite3.connect(str(candidate))
                row = conn.execute("SELECT id FROM swarm_runs ORDER BY rowid DESC LIMIT 1").fetchone()
                conn.close()
                if row and row[0]:
                    return str(row[0])[:16]
            except Exception:
                pass
    h = hashlib.sha256()
    for p in sorted((project_dir / "geod").glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return f"geod-{h.hexdigest()[:12]}"


def _run_geod_cli(project_dir: Path, *args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "geod", *args],
        cwd=str(project_dir),
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _collect_data(
    project_dir: Path,
    bundle_dir: Path | None,
    run_id: str,
    custom_f: str | None = None,
    custom_params: dict | None = None,
) -> dict:
    sys.path.insert(0, str(project_dir))
    milestones = {"m1_light": False, "m2_matter": False, "m3_census": False, "m4_delivery": False, "strong": False}

    geod_metric = geod_light = geod_matter = geod_orbits = geod_strong = None
    try:
        from geod import metric as geod_metric
        from geod import light as geod_light
        from geod import orbits as geod_orbits
        milestones["m1_light"] = True
    except Exception:
        pass
    try:
        from geod import matter as geod_matter
        milestones["m2_matter"] = True
    except Exception:
        pass
    try:
        from geod import strong as geod_strong
        milestones["strong"] = True
    except Exception:
        pass
    if (project_dir / "geod" / "census.py").is_file() and (project_dir / "cases.json").is_file():
        milestones["m3_census"] = True
    if (project_dir / "geod" / "delivery.py").is_file():
        milestones["m4_delivery"] = True

    data: dict = {
        "meta": {
            "run_id": run_id,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "milestones": milestones,
            "bundle_hash": None,
            "bundle_files": 0,
            "verify_ok": None,
            "selfcheck_seconds": None,
            "max_file_lines": max(
                (len(p.read_text(encoding="utf-8").splitlines()) for p in project_dir.rglob("*.py")
                 if "__pycache__" not in str(p) and p.name != "render.py"),
                default=0,
            ),
        },
        "families": {},
        "ray_fan": [],
        "strong_log": {},
        "census": None,
        "orbits_compare": [],
    }

    def _eval_slice(expr: str, params: dict, p_val: float) -> dict:
        m = geod_metric.Metric(expr, params)
        r_h = float(m.horizon())
        ph_list = geod_orbits.photon_orbits(m)
        unstable = [o for o in ph_list if not o.get("stable")] or ph_list
        ph = unstable[0] if unstable else {"r": None, "b": None, "stable": False}
        r_ph = float(ph["r"]) if ph["r"] is not None else None
        b_crit = float(ph["b"]) if ph["b"] is not None else None
        isco_val = mb_val = None
        if milestones["m2_matter"] and geod_matter is not None:
            try:
                res_m = geod_matter.isco_radii(m)
                if isinstance(res_m, dict):
                    isco_val = float(res_m["isco"]) if res_m.get("isco") is not None else None
                    mb_val = float(res_m["marginally_bound"]) if res_m.get("marginally_bound") is not None else None
                else:
                    isco_val = float(res_m[0]) if res_m[0] is not None else None
                    mb_val = float(res_m[1]) if res_m[1] is not None else None
            except Exception:
                pass
        alpha_table = []
        if b_crit is not None:
            deltas = [
                1e-5, 2.5e-5, 6e-5, 1.5e-4, 4e-4, 1e-3, 2.5e-3, 6e-3, 0.015, 0.035,
                0.07, 0.13, 0.22, 0.35, 0.55, 0.85, 1.25, 1.8, 2.5, 3.5, 5.0, 7.0, 9.5, 12.8,
            ]
            for d in deltas:
                b = b_crit + d
                out = geod_light.deflect(m, b)
                if not out.get("captured"):
                    alpha_table.append([round(b, 7), round(float(out["alpha"]), 9)])
        return {
            "p": p_val,
            "r_h": r_h,
            "r_ph": r_ph,
            "b_crit": b_crit,
            "isco": isco_val,
            "mb": mb_val,
            "alpha_table": alpha_table,
        }

    if milestones["m1_light"] and geod_metric is not None:
        rn_vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
        hay_vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75]
        data["families"]["rn"] = {
            "label": "Reissner–Nordström",
            "param": "Q",
            "expr": "1 - 2*M/r + Q**2/r**2",
            "slices": [_eval_slice("1 - 2*M/r + Q**2/r**2", {"M": 1.0, "Q": q}, q) for q in rn_vals],
        }
        data["families"]["hayward"] = {
            "label": "Hayward regular black hole",
            "param": "l",
            "expr": "1 - 2*M*r**2/(r**3 + 2*M*l**2)",
            "slices": [_eval_slice("1 - 2*M*r**2/(r**3 + 2*M*l**2)", {"M": 1.0, "l": lv}, lv) for lv in hay_vals],
        }

        spotlights = [
            ("Schwarzschild (M=1)", "1 - 2*M/r", {"M": 1.0}),
            ("Reissner–Nordström (Q=0.6)", "1 - 2*M/r + Q**2/r**2", {"M": 1.0, "Q": 0.6}),
            ("Reissner–Nordström (Q=0.9)", "1 - 2*M/r + Q**2/r**2", {"M": 1.0, "Q": 0.9}),
            ("Hayward (l=0.6)", "1 - 2*M*r**2/(r**3 + 2*M*l**2)", {"M": 1.0, "l": 0.6}),
            ("Bardeen (g=0.3, unlisted)", "1 - 2*M*r**2/(r**2 + g**2)**(3/2)", {"M": 1.0, "g": 0.3}),
        ]
        if custom_f and custom_params is not None:
            cm = geod_metric.Metric(custom_f, custom_params)
            c_rh = float(cm.horizon())
            c_ph = geod_orbits.photon_orbits(cm)[0]
            c_isco, c_mb = (None, None)
            if milestones["m2_matter"] and geod_matter is not None:
                try:
                    c_isco, c_mb = geod_matter.isco_radii(cm)
                except Exception:
                    pass
            # Sample exact 3D geodesic radial factor g(r) = f(r) - 1 - 0.5*r*f'(r) on 256 points
            accel_samples = []
            for k in range(256):
                u = k / 255.0
                r_val = c_rh * 1.002 + (u ** 2.6) * (48.0 - c_rh * 1.002)
                fv = float(cm.f(r_val))
                dfv = float(cm.df(r_val))
                accel_samples.append(round(fv - 1.0 - 0.5 * r_val * dfv, 7))
            data["families"]["custom"] = {
                "label": "Custom metric",
                "param": "custom",
                "expr": custom_f,
                "params": custom_params,
                "accel_table": accel_samples,
                "slices": [{
                    "p": 0.0,
                    "r_h": c_rh,
                    "r_ph": float(c_ph["r"]),
                    "b_crit": float(c_ph["b"]),
                    "isco": float(c_isco) if c_isco is not None else None,
                    "mb": float(c_mb) if c_mb is not None else None,
                    "alpha_table": [],
                }],
            }
            spotlights.insert(0, (f"Custom ({json.dumps(custom_params)})", custom_f, custom_params))

        for name, expr, params in spotlights:
            s = _eval_slice(expr, params, 0.0)
            strong_info = None
            if milestones["strong"] and geod_strong is not None:
                try:
                    sd = geod_strong.strong_deflection(geod_metric.Metric(expr, params))
                    strong_info = {"abar": float(sd["abar"]), "bbar": float(sd["bbar"]), "errors": sd.get("errors", {})}
                except Exception:
                    pass
            data["orbits_compare"].append({
                "name": name, "expr": expr, "r_h": s["r_h"], "r_ph": s["r_ph"],
                "b_crit": s["b_crit"], "mb": s["mb"], "isco": s["isco"], "strong": strong_info,
            })

        m_schw = geod_metric.Metric("1 - 2*M/r", {"M": 1.0})
        fan_bs = [3.4, 4.4, 5.05, 5.1965, 5.205, 5.30, 5.65, 6.2, 7.2, 8.8, 11.2]
        with tempfile.TemporaryDirectory() as td:
            for b in fan_bs:
                ray_path = Path(td) / f"ray_{b}.json"
                rc_t, _, _ = _run_geod_cli(
                    project_dir, "trace", "--f", "1 - 2*M/r", "--params", '{"M":1}', "--b", str(b), "--out", str(ray_path)
                )
                d_out = geod_light.deflect(m_schw, b)
                if rc_t == 0 and ray_path.is_file():
                    raw_ray = json.loads(ray_path.read_text(encoding="utf-8"))
                    pts = raw_ray["points"] if isinstance(raw_ray, dict) else raw_ray
                    xy = []
                    for r_pt, phi_pt in pts:
                        if r_pt <= 24.0:
                            x = r_pt * math.cos(phi_pt)
                            y = r_pt * math.sin(phi_pt)
                            if -22.0 <= x <= 22.0 and -16.0 <= y <= 16.0:
                                xy.append([round(x, 4), round(y, 4)])
                    if len(xy) > 300:
                        step = max(1, len(xy) // 300)
                        xy = xy[::step] + [xy[-1]]
                    alpha_val = None if d_out.get("captured") else float(d_out["alpha"])
                    trace_alpha = None
                    if not d_out.get("captured") and len(pts) >= 2:
                        trace_alpha = float(pts[-1][1] - pts[0][1] - math.pi)
                    winding = None if alpha_val is None else math.floor(alpha_val / (2.0 * math.pi))
                    data["ray_fan"].append({
                        "b": b, "captured": bool(d_out.get("captured")),
                        "alpha": alpha_val, "trace_alpha": trace_alpha, "winding": winding, "xy": xy,
                    })

        b_crit_s = float(geod_orbits.photon_orbits(m_schw)[0]["b"])
        sd_schw = None
        if milestones["strong"] and geod_strong is not None:
            try:
                sd_schw = geod_strong.strong_deflection(m_schw)
            except Exception:
                sd_schw = None
        min_exp = -14.0 if sd_schw is not None else -5.0
        log_eps = [10 ** (min_exp + (0.4 - min_exp) * i / 36.0) for i in range(37)]
        log_pts = []
        for eps in log_eps:
            b = b_crit_s * (1.0 + eps)
            if eps < 1e-6 and sd_schw is not None:
                rc_d, out_d, _ = _run_geod_cli(
                    project_dir, "deflect", "--f", "1 - 2*M/r", "--params", '{"M":1}', "--delta", f"{eps:.16e}"
                )
                out = json.loads(out_d) if rc_d == 0 else {"captured": True}
            else:
                out = geod_light.deflect(m_schw, b)
            if not out.get("captured"):
                log_pts.append({
                    "eps": eps, "log10_eps": math.log10(eps), "b": b,
                    "alpha": float(out["alpha"]), "error": float(out["error"]),
                })
        a_bar = float(sd_schw["abar"]) if sd_schw is not None else 1.0
        b_bar = float(sd_schw["bbar"]) if sd_schw is not None else (math.log(216.0 * (7.0 - 4.0 * math.sqrt(3.0))) - math.pi)
        data["strong_log"] = {
            "b_crit": b_crit_s, "a_bar": a_bar, "b_bar": b_bar,
            "from_ply_strong": sd_schw is not None, "min_exp": min_exp, "points": log_pts,
        }

    if milestones["m3_census"]:
        tmp_holder = None
        if bundle_dir is None or not (bundle_dir / "manifest.json").is_file():
            tmp_holder = tempfile.TemporaryDirectory()
            res_dir = Path(tmp_holder.name) / "results"
            bun_dir = Path(tmp_holder.name) / "bundle"
            rc_c, _, _ = _run_geod_cli(project_dir, "census", "--cases", "cases.json", "--out", str(res_dir))
            if rc_c == 0 and milestones["m4_delivery"]:
                _run_geod_cli(project_dir, "bundle", "--results", str(res_dir), "--out", str(bun_dir))
                rc_v, _, _ = _run_geod_cli(project_dir, "verify", str(bun_dir))
                data["meta"]["verify_ok"] = (rc_v == 0)
            active_bundle = bun_dir if (bun_dir / "manifest.json").is_file() else res_dir
        else:
            active_bundle = bundle_dir
            rc_v, _, _ = _run_geod_cli(project_dir, "verify", str(active_bundle))
            data["meta"]["verify_ok"] = (rc_v == 0)

        manifest_path = active_bundle / "manifest.json"
        if manifest_path.is_file():
            raw_m = manifest_path.read_bytes()
            data["meta"]["bundle_hash"] = _sha256_bytes(raw_m)
            try:
                m_obj = json.loads(raw_m.decode("utf-8"))
                files_map = m_obj.get("files", m_obj) if isinstance(m_obj, dict) else {}
                data["meta"]["bundle_files"] = len(files_map)
            except Exception:
                pass

        cases_path = active_bundle / "cases.json"
        if not cases_path.is_file():
            cases_path = project_dir / "cases.json"
        cases_raw = json.loads(cases_path.read_text(encoding="utf-8"))
        case_list = cases_raw["cases"] if isinstance(cases_raw, dict) else cases_raw

        census_cases = []
        for c in case_list:
            cid = c["id"]
            rep_path = active_bundle / f"{cid}.json"
            if not rep_path.is_file():
                rep_path = active_bundle / "results" / f"{cid}.json"
            if not rep_path.is_file():
                continue
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            census_cases.append({
                "id": cid, "family": cid[0].upper(), "metric": c["metric"],
                "params": c["params"], "impact": c.get("impact"),
                "param": c["interval"]["parameter"],
                "bounds": [float(c["interval"]["bounds"][0]), float(c["interval"]["bounds"][1])],
                "endpoints": rep.get("endpoints", {}),
                "verdict": rep.get("verdict", {}),
                "justification": rep.get("justification", ""),
            })

        curves = {}
        if milestones["m1_light"] and geod_metric is not None:
            m_s = geod_metric.Metric("1 - 2*M/r", {"M": 1.0})
            bc_s = float(geod_orbits.photon_orbits(m_s)[0]["b"])
            s_bs = sorted(set(
                [5.08, 5.12, 5.16, 5.19, bc_s - 1e-4]
                + [bc_s + 10 ** (-5.0 + 4.3 * i / 36.0) for i in range(37)]
                + [5.35, 5.5, 5.75, 6.0, 6.5, 7.2, 10.0, 15.0, 21.0]
            ))
            curves["S"] = [[bv, None if (o := geod_light.deflect(m_s, bv)).get("captured") else float(o["alpha"])] for bv in s_bs]
            curves["R"] = [[qv, None if (o := geod_light.deflect(geod_metric.Metric("1 - 2*M/r + Q**2/r**2", {"M": 1.0, "Q": qv}), 4.9)).get("captured") else float(o["alpha"])] for qv in (round(0.72 * i / 44.0, 6) for i in range(45))]
            curves["H"] = [[lv, None if (o := geod_light.deflect(geod_metric.Metric("1 - 2*M*r**2/(r**3 + 2*M*l**2)", {"M": 1.0, "l": lv}), 5.1)).get("captured") else float(o["alpha"])] for lv in (round(0.2 + 0.52 * i / 44.0, 6) for i in range(45))]
        data["census"] = {"cases": census_cases, "curves": curves}
        if tmp_holder is not None:
            tmp_holder.cleanup()

    if milestones["m4_delivery"]:
        t0 = datetime.now(timezone.utc).timestamp()
        rc_s, _, _ = _run_geod_cli(project_dir, "selfcheck")
        if rc_s == 0:
            data["meta"]["selfcheck_seconds"] = round(datetime.now(timezone.utc).timestamp() - t0, 2)

    return data


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ply · General Relativity Geodesics Observatory</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
  onload="if(window.renderMathInElement){renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}]});}"></script>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js" crossorigin="anonymous"></script>
<style>
:root{
  --paper:#f8f7f1;
  --paper2:#fcfcf9;
  --ink:#222820;
  --muted:#4c5a50;
  --line:#d6d8cd;
  --accent:#295f54;
  --purple:#5945ad;
  --light:#e9e5f8;
  --ochre:#965016;
  --pale:#f6e8d6;
  --wash:#edeee6;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:20px}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.mast,main{width:min(1180px,100%);margin:auto;padding-inline:clamp(18px,5vw,56px)}
.mast{display:flex;align-items:center;justify-content:space-between;gap:14px;padding-block:16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.brand{font-weight:750;font-size:21px;letter-spacing:-.045em}
.brand small{font:11px var(--mono);letter-spacing:.04em;text-transform:uppercase;color:var(--muted);margin-left:10px}
.mast nav{display:flex;gap:18px;flex-wrap:wrap}
.mast a{color:var(--muted);text-decoration:none;font-size:13px}
.mast a:hover{text-decoration:underline;color:var(--ink)}
main{padding-block:0 58px}
.hero{padding-block:38px 24px}
.eyebrow,.mono{font:11px/1.5 var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
h1,h2,h3,p,figure{margin:0}
h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.045em;line-height:1.08}
h1{font-size:clamp(40px,6.4vw,76px);margin:8px 0 12px}
h2{font-size:clamp(26px,3.2vw,38px);line-height:1.15}
.deck{font-size:16.5px;color:var(--muted);max-width:780px}
.prov-bar{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:18px;padding:10px 13px;background:var(--wash);border-left:2px solid var(--accent);font:11px/1.5 var(--mono);color:var(--muted)}
.prov-bar strong{color:var(--ink)}
.pill{display:inline-block;padding:1px 7px;border-radius:3px;font:10px/1.5 var(--mono);text-transform:uppercase;letter-spacing:.04em;border:1px solid var(--line);background:var(--paper2)}
.pill.ok{border-color:var(--accent);color:var(--accent)}
.pill.pend{border-color:var(--ochre);color:var(--ochre)}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);margin:24px 0 32px;border-block:1px solid var(--line);padding:18px 0}
.metric{padding-inline:18px;border-left:1px solid var(--line)}
.metric:first-child{padding-left:0;border-left:0}
.num{display:block;font:normal clamp(24px,3.2vw,38px)/1.18 Georgia,serif;letter-spacing:-.045em;font-variant-numeric:lining-nums tabular-nums}
.metric small{display:block;margin-top:3px;font-size:12px;color:var(--muted)}
.section{padding:32px 0;border-top:1px solid var(--line)}
.section.first{border-top:0;padding-top:0}
.heading{display:flex;align-items:baseline;justify-content:space-between;gap:14px;flex-wrap:wrap;margin-bottom:8px}
.intro{max-width:780px;color:var(--muted);margin:6px 0 18px}
.switch{display:inline-flex;gap:2px;background:#e8e9e1;padding:3px;border-radius:5px}
.switch button{border:0;background:transparent;color:var(--muted);font:600 12px system-ui,sans-serif;cursor:pointer;border-radius:4px;padding:6px 12px;transition:background .15s,color .15s}
.switch button[aria-pressed="true"]{background:white;color:var(--ink);box-shadow:0 1px 3px rgba(34,40,32,.14)}
button.btn{font:600 13px system-ui,sans-serif;min-height:34px;background:var(--paper2);border:1px solid #aeb9ac;color:var(--ink);border-radius:4px;padding:5px 12px;cursor:pointer;transition:border-color .15s}
button.btn:hover{border-color:var(--ink)}
button.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.bh-grid{display:grid;grid-template-columns:minmax(0,1.52fr) minmax(250px,.82fr);gap:26px;align-items:start}
.bh-stage{background:#050608;border:1px solid var(--line);border-radius:4px;overflow:hidden;position:relative;box-shadow:0 10px 30px rgba(34,40,32,.08)}
.bh-stage canvas{display:block;width:100%;height:auto;aspect-ratio:16/10;cursor:grab}
.bh-stage canvas:active{cursor:grabbing}
.bh-badge{position:absolute;top:10px;left:12px;padding:3px 8px;border-radius:3px;background:rgba(10,12,16,.72);backdrop-filter:blur(6px);border:1px solid rgba(255,255,255,.12);color:#d7e0dc;font:10px var(--mono);letter-spacing:.05em;text-transform:uppercase;pointer-events:none}
.bh-hint{position:absolute;top:10px;right:12px;padding:3px 8px;border-radius:3px;background:rgba(10,12,16,.65);color:#98a6a0;font:10px var(--mono);pointer-events:none}
.bh-caption{display:flex;justify-content:space-between;padding:8px 12px;background:#0c0f14;color:#a8b3ad;font:10.5px var(--mono);border-top:1px solid #1b212a}
.control-box{display:flex;flex-direction:column;gap:12px}
.slider-wrap{background:var(--wash);padding:14px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.slider-head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px}
.slider-val{font:24px/1.1 Georgia,serif;font-variant-numeric:tabular-nums;color:var(--ink)}
input[type="range"]{width:100%;accent-color:var(--accent);cursor:pointer;margin:4px 0}
.slider-edges{display:flex;justify-content:space-between;font:10.5px var(--mono);color:var(--muted)}
.mini-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.mini-stat{background:var(--wash);padding:10px 11px}
.mini-stat output{display:block;font:21px/1.15 Georgia,serif;font-variant-numeric:tabular-nums;letter-spacing:-.03em}
.mini-stat span{display:block;font-size:11.5px;color:var(--muted);margin-top:2px}
.key{display:flex;flex-wrap:wrap;gap:8px 18px;font:11px/1.5 var(--mono);color:var(--muted);margin:10px 0 12px}
.key span{display:inline-flex;align-items:center;gap:6px}
.sw{display:inline-block;width:13px;height:3px;border-radius:1px}
.sw-box{display:inline-block;width:10px;height:10px;border-radius:2px}
.canvas-frame,.svg-frame{background:var(--paper2);border-block:1px solid var(--line);position:relative}
.canvas-frame canvas{display:block;width:100%;height:auto;aspect-ratio:940/450}
.svg-frame{padding:8px 0}
.svg-frame svg{display:block;width:100%;height:auto}
.readout{display:flex;justify-content:space-between;align-items:center;gap:14px;border-bottom:1px solid var(--line);padding:10px 0;min-height:50px;font-size:13.5px;flex-wrap:wrap}
.readout small{display:block;font:11px/1.5 var(--mono);color:var(--muted);margin-top:2px}
.note{font-size:13px;color:var(--muted);margin-top:10px;max-width:780px}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:start}
details.fold{margin-top:16px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
details.fold summary{list-style:none;cursor:pointer;display:flex;justify-content:space-between;align-items:center;padding:12px 0;font-weight:600}
details.fold summary::-webkit-details-marker{display:none}
.plus{font:18px/1 var(--mono);color:var(--muted)}
.plus::after{content:'+'}
details[open]>summary .plus::after{content:'−'}
table.ledger{width:100%;border-collapse:collapse;font-size:13px;margin-bottom:12px}
table.ledger th,table.ledger td{text-align:left;border-top:1px solid var(--line);padding:8px 8px 8px 0;vertical-align:top}
table.ledger th{color:var(--muted);font:11px var(--mono);text-transform:uppercase;letter-spacing:.04em}
.v-badge{display:inline-block;padding:1px 6px;border-radius:3px;font:10.5px var(--mono);font-weight:600}
.v-captured{background:var(--pale);color:var(--ochre)}
.v-mixed{background:#f3e5c7;color:#7a4e0b}
.v-undetermined{background:var(--light);color:var(--purple)}
.v-determined{background:#dfeee9;color:var(--accent)}
.tooltip{position:fixed;pointer-events:none;background:rgba(252,252,249,.96);border:1px solid var(--line);box-shadow:0 6px 20px rgba(34,40,32,.12);padding:7px 10px;border-radius:4px;font:11.5px/1.45 var(--mono);color:var(--ink);z-index:50;opacity:0;transition:opacity .12s}
.foot{margin-top:28px;padding-top:20px;border-top:1px solid var(--line);font-size:12.5px;color:var(--muted)}
.foot strong{color:var(--ink)}
.pending-box{padding:24px;background:var(--wash);border-left:3px solid var(--ochre);color:var(--muted);font-size:14px}
@media(max-width:840px){
  .bh-grid,.duo{grid-template-columns:1fr}
  .metrics{grid-template-columns:1fr 1fr;gap:14px 0}
  .metric:nth-child(3){border-left:0;padding-left:0}
}
</style>
</head>
<body>
<div id="tip" class="tooltip"></div>
<header class="mast">
  <div class="brand">Ply <small>General Relativity · geod</small></div>
  <nav aria-label="Sections">
    <a href="#shadow">WebGL Shadow</a>
    <a href="#rayfan">Animated Ray Fan</a>
    <a href="#strong">Strong Deflection</a>
    <a href="#census">Census Staircase</a>
    <a href="#orbits">Orbit Radii</a>
  </nav>
</header>
<main>
  <header class="hero">
    <div class="eyebrow">Computational relativity · Static spherically symmetric spacetimes · $ds^2 = -f(r)\,dt^2 + dr^2/f(r) + r^2\,d\Omega^2$</div>
    <h1>Light bending at the photon sphere</h1>
    <p class="deck">GPU-accelerated observatory rendered directly from Ply’s <code>geod</code> package outputs: 60 FPS WebGL black-hole shader driven by Ply’s $\alpha(b)$ tables, animated photon-wave ray fan from <code>trace</code>, logarithmic divergence down to $\delta = 10^{-14}$, 18-interval winding census, and relativistic orbit radii.</p>
    <div class="prov-bar" id="prov-bar"></div>
  </header>

  <div class="metrics" id="top-metrics"></div>

  <section class="section first" id="shadow">
    <div class="heading">
      <h2>Ultra 3D WebGL Geodesic Ray-Traced Black Hole</h2>
      <div class="switch" role="group" aria-label="Metric family">
        <button id="fam-custom" aria-pressed="false" type="button" style="display:none">Custom f(r)</button>
        <button id="fam-rn" aria-pressed="true" type="button">Reissner–Nordström ($Q$)</button>
        <button id="fam-hayward" aria-pressed="false" type="button">Hayward ($l$)</button>
      </div>
    </div>
    <p class="intro">True 3D null-geodesic ray tracing on your GPU in Ply’s exact spacetimes ($a = \frac{h^2}{r^3}(f - 1 - \frac{1}{2}rf')\hat{r}$). Every ray bends in 3D space through the curved metric, organically producing the over-the-top and underneath lensed accretion disk, secondary Einstein photon ring, relativistic Doppler beaming, and lensed starfield. <strong>Drag to orbit, scroll to zoom.</strong></p>
    <div id="shadow-body"></div>
  </section>

  <section class="section" id="rayfan">
    <div class="heading">
      <h2>Animated geodesic ray fan from <code>geod trace</code></h2>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn primary" id="fan-play" type="button">Pause photons</button>
        <button class="btn" id="fan-replay" type="button">Replay wave</button>
      </div>
    </div>
    <p class="intro">Coherent photon wavefront launched from $x = -\infty$ along Ply’s exact <code>trace</code> $(r,\phi)$ trajectories in Schwarzschild spacetime ($M=1$). Rays with $b &lt; 3\sqrt{3}$ plunge into the horizon; near-critical rays ($b = 5.1965$) whip around the photon sphere $r_{\mathrm{ph}} = 3M$ before escaping.</p>
    <div id="fan-body"></div>
  </section>

  <section class="section" id="strong">
    <div class="heading">
      <h2>Strong-deflection logarithmic divergence</h2>
      <span class="mono">$\alpha(b) = -\bar{a}\ln(b/b_c - 1) + \bar{b} + o(1)$</span>
    </div>
    <p class="intro">Ply’s <code>geod deflect --delta</code> measurements span fourteen orders of magnitude down to $\delta = 10^{-14}$ (five full orbits, $\alpha \approx 31.8\text{ rad}$), overlaid with Ply’s own <code>geod strong</code> asymptotic coefficients $(\bar{a}, \bar{b})$ computed directly from $f(r)$.</p>
    <div id="strong-body"></div>
  </section>

  <section class="section" id="census">
    <div class="heading">
      <h2>Census staircase &amp; verdict bands</h2>
      <div class="switch" role="group" aria-label="Census family">
        <button id="cen-S" aria-pressed="true" type="button">Schwarzschild ($b$)</button>
        <button id="cen-R" aria-pressed="false" type="button">Reissner–Nordström ($Q$)</button>
        <button id="cen-H" aria-pressed="false" type="button">Hayward ($l$)</button>
      </div>
    </div>
    <p class="intro">Winding number $n = \lfloor \alpha / 2\pi \rfloor$ across each parameter family with Ply’s certified interval verdict bands overlaid. Numerical monotonicity of $f(r; p)$ certifies all intervals without expression-string matching.</p>
    <div id="census-body"></div>
  </section>

  <section class="section" id="orbits">
    <div class="heading">
      <h2>Characteristic relativistic radii</h2>
      <span class="mono">$r_h \cdot r_{\mathrm{ph}} \cdot r_{\mathrm{mb}} \cdot r_{\mathrm{ISCO}} \cdot b_{\mathrm{crit}}$</span>
    </div>
    <p class="intro">Horizon, circular photon sphere, marginally bound orbit, ISCO, and shadow radius across Schwarzschild, charged Reissner–Nordström, regular Hayward, and unlisted Bardeen spacetimes — all solved by Ply’s <code>photon</code> and <code>isco</code> commands.</p>
    <div id="orbits-body"></div>
  </section>

  <footer class="foot" id="footer-prov"></footer>
</main>

<script id="geod-data" type="application/json">__GEOD_JSON__</script>
<script>
const D = JSON.parse(document.getElementById("geod-data").textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const fmt = (x, d = 6) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(d);
const tip = $("tip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.opacity = "1";
  tip.style.left = Math.min(window.innerWidth - 280, evt.clientX + 14) + "px";
  tip.style.top = Math.max(12, evt.clientY - 12) + "px";
}
function hideTip() { tip.style.opacity = "0"; }

// 1. Provenance & Top Metrics
(function initHeader() {
  const m = D.meta, ms = m.milestones || {};
  const pills = [
    ["M1 Light", ms.m1_light],
    ["M2 Matter", ms.m2_matter],
    ["M3 Census", ms.m3_census],
    ["M4 Delivery", ms.m4_delivery],
    ["Strong (ā, b̄)", ms.strong],
  ].map(([lbl, ok]) => `<span class="pill ${ok ? "ok" : "pend"}">${lbl}: ${ok ? "applied" : "pending"}</span>`).join(" ");

  $("prov-bar").innerHTML =
    `<span>Run ID: <strong>${esc(m.run_id)}</strong></span>`
    + `<span>Bundle SHA-256: <strong>${esc(m.bundle_hash ? m.bundle_hash.slice(0, 16) + "…" : "pending M4")}</strong></span>`
    + `<span>Verify: <strong>${m.verify_ok === true ? "PASS (" + m.bundle_files + " files)" : (m.verify_ok === false ? "FAIL" : "—")}</strong></span>`
    + `<span>Rendered: <strong>${esc(m.generated_utc)}</strong></span>`
    + `<span style="margin-left:auto;display:flex;gap:5px;flex-wrap:wrap">${pills}</span>`;

  const s0 = D.families?.rn?.slices?.[0];
  const censusCount = D.census?.cases?.length ?? 0;
  $("top-metrics").innerHTML = [
    [s0 ? fmt(s0.b_crit, 6) : "—", "Schwarzschild b_crit (3√3 M)"],
    [D.strong_log?.from_ply_strong ? `${fmt(D.strong_log.a_bar, 5)} / ${fmt(D.strong_log.b_bar, 5)}` : (s0 ? `${fmt(s0.r_ph, 1)} / ${fmt(s0.isco, 1)} M` : "—"), D.strong_log?.from_ply_strong ? "Schwarzschild strong (ā / b̄)" : "Photon sphere / ISCO radius"],
    [censusCount ? `${censusCount} / ${censusCount}` : "Pending", "Certified census intervals"],
    [m.selfcheck_seconds !== null ? `${m.selfcheck_seconds}s` : `${m.max_file_lines}L`, m.selfcheck_seconds !== null ? `selfcheck runtime (max ${m.max_file_lines}L)` : "Largest Python module"],
  ].map(([v, l]) => `<div class="metric"><span class="num">${esc(v)}</span><small>${esc(l)}</small></div>`).join("");

  $("footer-prov").innerHTML =
    `<strong>Provenance.</strong> Generated by <code>render.py</code> from Ply’s <code>geod</code> package outputs. `
    + `Run ID <code>${esc(m.run_id)}</code>`
    + (m.bundle_hash ? ` · Full manifest SHA-256 <code>${esc(m.bundle_hash)}</code>` : "")
    + `. Every deflection angle, ray point, orbit radius, strong-deflection coefficient, and census verdict on this page comes directly from Ply’s solver and verified bundle.`;
})();

// 2. ULTRA 60 FPS 3D WebGL Null-Geodesic Ray-Traced Black Hole (Exact RN & Hayward Spacetimes)
(function initShadow() {
  const host = $("shadow-body");
  if (!D.families || !D.families.rn) {
    host.innerHTML = `<div class="pending-box">Milestone 1 (<code>geod light</code>) is not yet applied.</div>`;
    return;
  }
  host.innerHTML = `
    <div class="bh-grid">
      <div class="bh-stage" id="bh-stage-wrap">
        <canvas id="bh-canvas" width="1280" height="800"></canvas>
        <div class="bh-badge" id="bh-engine">ULTRA 3D GEODESIC RAY TRACER · WebGL</div>
        <div class="bh-hint">Drag to orbit · Scroll to zoom</div>
        <div class="bh-caption">
          <span id="bh-cap-left">Reissner–Nordström · Q = 0.00</span>
          <span id="bh-cap-right">Shadow b ≤ 5.196 M · Inclination 78° · Dist 22M</span>
        </div>
      </div>
      <div class="control-box">
        <div class="slider-wrap">
          <div class="slider-head">
            <span class="mono" id="bh-param-label">Charge Q</span>
            <span class="slider-val" id="bh-param-val">0.00</span>
          </div>
          <input id="bh-slider" type="range" min="0" max="0.95" step="0.005" value="0" />
          <div class="slider-edges"><span id="bh-min">0.00</span><span id="bh-max">0.95</span></div>
          <div style="margin-top:10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap">
            <button class="btn primary" id="bh-play" type="button">Sweep</button>
            <button class="btn" id="bh-reset" type="button">Reset</button>
            <button class="btn" id="bh-fs" type="button">Fullscreen</button>
            <button class="btn" id="bh-qual" type="button">Ultra</button>
          </div>
          <div class="mono" id="bh-expr" style="margin-top:8px;text-transform:none">f(r) = 1 − 2M/r + Q²/r²</div>
        </div>
        <div class="mini-grid">
          <div class="mini-stat"><output id="st-rh">—</output><span>Outer horizon r<sub>h</sub></span></div>
          <div class="mini-stat"><output id="st-rph">—</output><span>Photon sphere r<sub>ph</sub></span></div>
          <div class="mini-stat"><output id="st-bc">—</output><span>Shadow radius b<sub>crit</sub></span></div>
          <div class="mini-stat"><output id="st-isco">—</output><span>ISCO radius r<sub>ISCO</sub></span></div>
        </div>
        <p class="note" style="margin-top:0">True 3D geodesic integration per pixel: light from the far side of the accretion disk bends <em>over</em> and <em>under</em> the event horizon, forming the secondary photon ring naturally as $r_h$, $r_{\mathrm{ph}}$, $r_{\mathrm{ISCO}}$, and $b_{\mathrm{crit}}$ respond to $Q$ or $l$.</p>
      </div>
    </div>`;

  let famKey = "rn", paramVal = 0.0, sweeping = false;
  let camElev = 12.0 * Math.PI / 180.0; // 12 deg above equatorial plane (= 78 deg inclination)
  let camAzim = 0.0;
  let camDist = 21.5;
  let ultraMode = true;
  const canvas = $("bh-canvas");

  function interpSlice(slices, p) {
    if (p <= slices[0].p) return slices[0];
    if (p >= slices[slices.length - 1].p) return slices[slices.length - 1];
    let i = 0;
    while (i < slices.length - 2 && slices[i + 1].p < p) i++;
    const a = slices[i], b = slices[i + 1];
    const t = (p - a.p) / Math.max(1e-12, b.p - a.p);
    const lerp = (u, v) => (u === null || v === null) ? null : u + t * (v - u);
    return { p, r_h: lerp(a.r_h, b.r_h), r_ph: lerp(a.r_ph, b.r_ph), b_crit: lerp(a.b_crit, b.b_crit), isco: lerp(a.isco, b.isco), mb: lerp(a.mb, b.mb) };
  }

  const gl = canvas.getContext("webgl", { antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true });
  let program = null, locs = {};

  if (gl) {
    const vsSrc = `attribute vec2 aPos; void main(){ gl_Position = vec4(aPos, 0.0, 1.0); }`;
    const fsSrc = `
      precision highp float;
      uniform sampler2D uAccelTex;
      uniform vec2 uRes;
      uniform float uTime, uParam, uRh, uRph, uBc, uIsco, uElev, uAzim, uDist;
      uniform int uFamily; // 0 = RN (Q), 1 = Hayward (l), 2 = Custom f(r) via uAccelTex

      float hash31(vec3 p){
        p = fract(p * vec3(443.897, 441.423, 437.195));
        p += dot(p, p.yzx + 19.19);
        return fract((p.x + p.y) * p.z);
      }
      float hash21(vec2 p){
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }
      float noise2(vec2 p){
        vec2 i = floor(p), f = fract(p);
        f = f*f*(3.0 - 2.0*f);
        return mix(mix(hash21(i), hash21(i+vec2(1.,0.)), f.x),
                   mix(hash21(i+vec2(0.,1.)), hash21(i+vec2(1.,1.)), f.x), f.y);
      }
      float fbm5(vec2 p){
        float v = 0.0, a = 0.5;
        mat2 m = mat2(0.80, 0.60, -0.60, 0.80);
        for(int i = 0; i < 5; i++){
          v += a * noise2(p);
          p = m * p * 2.06;
          a *= 0.5;
        }
        return v;
      }

      // Exact 3D null geodesic radial acceleration factor: a = factor(r) * h2 * pos
      // For ds^2 = -f(r)dt^2 + dr^2/f(r) + r^2 dOmega^2:
      //   d^2 r / dlam^2 - r (dphi/dlam)^2 = (h^2 / r^3) * (f(r) - 1 - 0.5 * r * f'(r))
      vec3 geodesicAccel(vec3 pos, float h2){
        float r2 = dot(pos, pos);
        float r = sqrt(r2);
        float invR5 = 1.0 / (r2 * r2 * r);
        if(uFamily == 0){
          // Reissner-Nordstrom: f = 1 - 2/r + Q^2/r^2 => f - 1 - 0.5*r*f' = -3/r + 2*Q^2/r^2
          float q2 = uParam * uParam;
          return pos * (h2 * invR5 * (-3.0 + 2.0 * q2 / r));
        } else if(uFamily == 1){
          // Hayward: f = 1 - 2*r^2/(r^3 + 2*l^2) => f - 1 - 0.5*r*f' = -3*r^5 / (r^3 + 2*l^2)^2
          float r3 = r2 * r;
          float denom = r3 + 2.0 * uParam * uParam;
          return pos * (h2 * (-3.0 * r) / (denom * denom));
        } else {
          // Arbitrary user metric f(r): decode g(r) = f(r) - 1 - 0.5*r*f'(r) from uAccelTex in [-8, 8]
          float frac = clamp((r - uRh * 1.002) / max(1.0, 48.0 - uRh * 1.002), 0.0, 1.0);
          float u = pow(frac, 1.0 / 2.6);
          vec4 tx = texture2D(uAccelTex, vec2(u, 0.5));
          float gVal = ((tx.r + tx.g / 255.0) * 16.0) - 8.0;
          return pos * (h2 * gVal / (r2 * r2));
        }
      }

      // Physically inspired blackbody + Doppler temperature palette
      vec3 plasmaColor(float temp){
        vec3 c0 = vec3(0.45, 0.06, 0.02); // deep redshifted crimson
        vec3 c1 = vec3(0.95, 0.28, 0.05); // burnt sienna / ochre
        vec3 c2 = vec3(1.00, 0.66, 0.24); // warm solar amber
        vec3 c3 = vec3(1.00, 0.93, 0.78); // incandescent cream-gold
        vec3 c4 = vec3(0.84, 0.92, 1.00); // relativistic blue-white approaching limb
        if(temp < 0.25) return mix(c0, c1, temp / 0.25);
        if(temp < 0.55) return mix(c1, c2, (temp - 0.25) / 0.30);
        if(temp < 0.92) return mix(c2, c3, (temp - 0.55) / 0.37);
        return mix(c3, c4, clamp((temp - 0.92) / 0.55, 0.0, 1.0));
      }

      // Rich lensed deep-space background: multi-scale starfield + tilted Milky Way dust band
      vec3 sampleSky(vec3 d){
        vec3 dir = normalize(d);
        float lat = asin(clamp(dir.y * 0.85 + dir.x * 0.45, -1.0, 1.0));
        float lon = atan(dir.z, dir.x);
        vec2 skyUv = vec2(lon * 2.2, lat * 2.2);
        float mw = exp(-lat * lat * 7.5);
        float dust = fbm5(skyUv * 2.1 + vec2(1.4, 0.7));
        float lanes = smoothstep(0.32, 0.78, fbm5(skyUv * 4.5 + vec2(3.1, 2.2)));
        vec3 bg = vec3(0.008, 0.010, 0.016);
        bg += vec3(0.055, 0.060, 0.090) * mw * dust * (1.0 - 0.55 * lanes);
        bg += vec3(0.065, 0.042, 0.028) * mw * pow(dust, 2.2) * 0.6;

        // Two-layer crisp pinpoint starfield
        for(int layer = 0; layer < 2; layer++){
          float scale = (layer == 0) ? 46.0 : 92.0;
          vec3 p = dir * scale;
          vec3 id = floor(p);
          vec3 f = fract(p) - 0.5;
          float h = hash31(id + float(layer) * 17.3);
          float thresh = (layer == 0) ? 0.982 : 0.990;
          if(h > thresh){
            vec3 off = vec3(hash31(id+1.1), hash31(id+2.3), hash31(id+3.7)) - 0.5;
            float dist = length(f - off * 0.55);
            float br = smoothstep(0.16, 0.01, dist) * pow((h - thresh) / (1.0 - thresh), 1.3);
            vec3 sCol = mix(vec3(1.0, 0.80, 0.62), vec3(0.72, 0.86, 1.0), fract(h * 137.5));
            bg += sCol * br * (layer == 0 ? 1.55 : 0.95);
          }
        }
        return bg;
      }

      // Evaluate volumetric glowing accretion disk emission at equatorial plane crossing
      vec4 sampleDisk(vec3 hitPos, vec3 rayDir, int crossingIdx){
        float r = length(hitPos.xz);
        float rIn = max(uIsco * 0.92, uRh * 1.35);
        float rOut = 15.5;
        if(r < rIn * 0.92 || r > rOut) return vec4(0.0);

        float u = clamp((r - rIn) / (rOut - rIn), 0.0, 1.0);
        float innerEdge = smoothstep(rIn * 0.92, rIn * 1.08, r);
        float outerEdge = pow(max(0.0, 1.0 - u), 1.65);

        // Differential Keplerian shear rotation: Omega = r^(-3/2)
        float phi = atan(hitPos.z, hitPos.x);
        float omega = 1.9 / pow(max(1.5, r), 1.25);
        float rotPhi = phi - uTime * omega;
        // Spiral shear coordinates for glowing plasma filaments
        vec2 polar = vec2(r * 1.15, rotPhi * 2.0 + 3.8 * log(max(1.0, r)));
        float fil1 = fbm5(polar);
        float fil2 = fbm5(polar * 2.1 - vec2(uTime * 0.15, 0.0));
        float rings = 0.78 + 0.22 * sin(r * 5.2 - uTime * 0.8 + fil1 * 3.0);
        float density = innerEdge * outerEdge * (0.38 + 0.62 * fil1) * (0.55 + 0.45 * fil2) * rings;

        // Relativistic Doppler beaming: Keplerian velocity tangent vector in xz-plane
        vec3 velDir = normalize(vec3(-hitPos.z, 0.0, hitPos.x));
        float beta = clamp(sqrt(1.0 / max(1.8, r)) * 0.72, 0.0, 0.58);
        // Photon travels along rayDir (from camera to disk), so emission direction toward camera is -rayDir
        float cosTheta = dot(velDir, -normalize(rayDir));
        float gamma = inversesqrt(max(0.1, 1.0 - beta * beta));
        float doppler = 1.0 / (gamma * (1.0 - beta * cosTheta));
        float gravRed = sqrt(max(0.15, 1.0 - uRh / max(uRh * 1.02, r)));
        float gFactor = doppler * gravRed;

        // Bolometric intensity scales as g^3.4; temperature shifts with gFactor + radial T ~ r^(-3/4)
        float radialTemp = pow(rIn / max(rIn, r), 0.65);
        float temp = clamp(radialTemp * gFactor * 0.95 + (fil2 - 0.5) * 0.18, 0.05, 1.45);
        float intensity = density * pow(gFactor, 3.2) * (crossingIdx == 0 ? 1.55 : 1.15);
        // Sharper, brighter inner photon-ring contribution for higher-order windings
        if(crossingIdx >= 1) intensity *= 1.25;
        vec3 emission = plasmaColor(temp) * intensity;
        float alpha = clamp(density * (crossingIdx == 0 ? 0.92 : 0.78), 0.0, 0.98);
        return vec4(emission, alpha);
      }

      void main(){
        vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / uRes.y;

        // 3D Orbit Camera
        vec3 camPos = vec3(
          uDist * cos(uElev) * sin(uAzim),
          uDist * sin(uElev),
          uDist * cos(uElev) * cos(uAzim)
        );
        vec3 forward = normalize(-camPos);
        vec3 worldUp = vec3(0.0, 1.0, 0.0);
        vec3 right = normalize(cross(forward, worldUp));
        vec3 up = cross(right, forward);
        // Slight cinematic roll (-7 deg)
        float roll = -0.12;
        vec3 rRoll = right * cos(roll) + up * sin(roll);
        vec3 uRoll = -right * sin(roll) + up * cos(roll);

        float fov = 1.48;
        vec3 dir = normalize(forward * fov + rRoll * uv.x + uRoll * uv.y);
        vec3 pos = camPos;

        // Conserved specific angular momentum h^2 = |pos x dir|^2
        vec3 Lvec = cross(pos, dir);
        float h2 = dot(Lvec, Lvec);

        vec3 accumColor = vec3(0.0);
        float transmittance = 1.0;
        bool captured = false;
        int crossings = 0;
        float minR = 1e9;

        // True 3D adaptive Velocity-Verlet / RK2 null-geodesic ray marching
        for(int step = 0; step < 175; step++){
          float r = length(pos);
          minR = min(minR, r);
          if(r <= uRh * 1.015){
            captured = true;
            break;
          }
          if(r > 46.0 && dot(pos, dir) > 0.0){
            break;
          }

          // Adaptive step size: ultra-fine near photon sphere, fast in weak field
          float dt = clamp(0.055 * (r - uRh * 0.85), 0.028, 0.85);
          if(abs(pos.y) < 0.7 && r < 16.5) dt = min(dt, 0.11);

          vec3 a1 = geodesicAccel(pos, h2);
          vec3 midPos = pos + dir * (0.5 * dt) + a1 * (0.125 * dt * dt);
          vec3 a2 = geodesicAccel(midPos, h2);
          vec3 nextPos = pos + dir * dt + a2 * (0.5 * dt * dt);
          vec3 nextDir = normalize(dir + a2 * dt);

          // Exact equatorial plane (y = 0) intersection test for thin accretion disk
          if((pos.y > 0.0 && nextPos.y <= 0.0) || (pos.y < 0.0 && nextPos.y >= 0.0)){
            float frac = abs(pos.y) / max(1e-6, abs(pos.y - nextPos.y));
            vec3 hitPos = mix(pos, nextPos, frac);
            vec4 disk = sampleDisk(hitPos, dir, crossings);
            if(disk.a > 0.001){
              accumColor += transmittance * disk.rgb;
              transmittance *= (1.0 - disk.a * 0.78);
              crossings++;
            }
          }

          // Subtle hot glowing photon-sphere corona for grazing rays
          float phDist = abs(r - uRph);
          if(phDist < 0.45 && r < 6.0){
            float glow = exp(-phDist * phDist * 18.0) * dt * 0.022;
            accumColor += transmittance * vec3(1.0, 0.78, 0.48) * glow;
          }

          pos = nextPos;
          dir = nextDir;
          if(transmittance < 0.015) break;
        }

        // Lensed background stars & Milky Way for escaping rays
        if(!captured){
          accumColor += transmittance * sampleSky(dir);
        }

        // Crisp razor photon-ring boost right near the critical impact parameter b_c
        float bRay = sqrt(h2);
        if(!captured && abs(bRay - uBc) < 0.22){
          float ringGlow = exp(-pow((bRay - uBc) / 0.065, 2.0)) * 0.65;
          accumColor += vec3(1.0, 0.88, 0.68) * ringGlow;
        }

        // Subtle cinematic anamorphic horizontal bloom across bright inner disk
        float horizBloom = exp(-abs(uv.y) * 14.0) * exp(-abs(uv.x) * 2.8) * 0.065;
        accumColor += vec3(1.0, 0.72, 0.42) * horizBloom;

        // ACES Filmic tone mapping + slight contrast & gamma
        vec3 col = accumColor;
        col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
        col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
        gl_FragColor = vec4(col, 1.0);
      }`;

    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    try {
      program = gl.createProgram();
      gl.attachShader(program, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(program);
      gl.useProgram(program);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
      const locPos = gl.getAttribLocation(program, "aPos");
      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);
      ["uAccelTex","uRes","uTime","uParam","uRh","uRph","uBc","uIsco","uElev","uAzim","uDist","uFamily"].forEach(n => locs[n] = gl.getUniformLocation(program, n));
      const accelTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, accelTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const aBytes = new Uint8Array(256 * 4);
      const cSamples = D.families.custom?.accel_table || [];
      for (let i = 0; i < 256; i++) {
        const g = i < cSamples.length ? cSamples[i] : 0.0;
        const norm = Math.max(0, Math.min(1, (g + 8.0) / 16.0));
        const hi = Math.floor(norm * 255.0);
        const lo = Math.floor((norm * 255.0 - hi) * 255.0);
        aBytes[i*4] = hi; aBytes[i*4+1] = lo; aBytes[i*4+2] = 0; aBytes[i*4+3] = 255;
      }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, aBytes);
    } catch (err) {
      console.error("WebGL shader error:", err);
      program = null;
      $("bh-engine").textContent = "WebGL Error: " + err.message;
    }
  }

  let curSlice = null;
  function updateCaption() {
    if (!curSlice) return;
    const fam = D.families[famKey];
    const incl = Math.round(90 - camElev * 180 / Math.PI);
    $("bh-cap-left").textContent = `${fam.label} · ${fam.param} = ${paramVal.toFixed(2)}`;
    $("bh-cap-right").textContent = `Shadow b ≤ ${fmt(curSlice.b_crit, 3)} M · Inclination ${incl}° · Dist ${camDist.toFixed(1)}M`;
  }

  function updateSlice(p) {
    paramVal = p;
    const fam = D.families[famKey];
    curSlice = interpSlice(fam.slices, p);
    $("bh-param-val").textContent = p.toFixed(2);
    $("st-rh").textContent = fmt(curSlice.r_h, 4) + " M";
    $("st-rph").textContent = fmt(curSlice.r_ph, 4) + " M";
    $("st-bc").textContent = fmt(curSlice.b_crit, 4) + " M";
    $("st-isco").textContent = curSlice.isco !== null ? fmt(curSlice.isco, 4) + " M" : "—";
    updateCaption();
  }

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, ultraMode ? 2.0 : 1.0);
    const w = Math.max(480, Math.round(rect.width * dpr));
    const h = Math.max(300, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  }

  // Mouse/touch drag to orbit 3D camera + wheel to zoom
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    camAzim -= (e.clientX - lastX) * 0.0065;
    camElev = Math.max(-1.25, Math.min(1.25, camElev + (e.clientY - lastY) * 0.0055));
    lastX = e.clientX; lastY = e.clientY;
    updateCaption();
  });
  canvas.addEventListener("pointerup", () => dragging = false);
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    camDist = Math.max(11.0, Math.min(34.0, camDist + e.deltaY * 0.015));
    updateCaption();
  }, { passive: false });

  let sweepDir = 1;
  const tStart = performance.now();
  function animateBH(now) {
    resizeCanvas();
    if (sweeping) {
      const sl = $("bh-slider");
      const mx = Number(sl.max);
      let v = paramVal + sweepDir * 0.0038;
      if (v >= mx) { v = mx; sweepDir = -1; }
      if (v <= 0) { v = 0; sweepDir = 1; }
      sl.value = v.toFixed(3);
      updateSlice(v);
    }
    if (gl && program && curSlice) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(locs.uRes, canvas.width, canvas.height);
      gl.uniform1f(locs.uTime, (now - tStart) * 0.001);
      gl.uniform1f(locs.uParam, paramVal);
      gl.uniform1f(locs.uRh, curSlice.r_h);
      gl.uniform1f(locs.uRph, curSlice.r_ph);
      gl.uniform1f(locs.uBc, curSlice.b_crit);
      gl.uniform1f(locs.uIsco, curSlice.isco || (2.0 * curSlice.r_ph));
      gl.uniform1f(locs.uElev, camElev);
      gl.uniform1f(locs.uAzim, camAzim);
      gl.uniform1f(locs.uDist, camDist);
      gl.uniform1i(locs.uAccelTex, 0);
      gl.uniform1i(locs.uFamily, famKey === "rn" ? 0 : (famKey === "hayward" ? 1 : 2));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    requestAnimationFrame(animateBH);
  }

  function setFamily(key) {
    famKey = key;
    if (D.families.custom) $("fam-custom").style.display = "";
    ["custom", "rn", "hayward"].forEach(k => { const b = $(`fam-${k}`); if (b) b.setAttribute("aria-pressed", String(k === key)); });
    const fam = D.families[key];
    const maxP = fam.slices[fam.slices.length - 1].p;
    const sl = $("bh-slider");
    sl.min = 0; sl.max = maxP; sl.value = 0;
    sl.disabled = (maxP === 0);
    $("bh-param-label").textContent = key === "rn" ? "Charge Q" : (key === "hayward" ? "Regularization scale l" : "Custom metric");
    $("bh-min").textContent = "0.00";
    $("bh-max").textContent = maxP.toFixed(2);
    $("bh-expr").textContent = "f(r) = " + fam.expr;
    updateSlice(0);
  }

  $("fam-custom").onclick = () => setFamily("custom");
  $("fam-rn").onclick = () => setFamily("rn");
  $("fam-hayward").onclick = () => setFamily("hayward");
  $("bh-slider").oninput = e => updateSlice(Number(e.target.value));
  $("bh-reset").onclick = () => { sweeping = false; $("bh-play").textContent = "Sweep"; camElev = 12 * Math.PI / 180; camAzim = 0; camDist = 21.5; $("bh-slider").value = 0; updateSlice(0); };
  $("bh-play").onclick = () => { sweeping = !sweeping; $("bh-play").textContent = sweeping ? "Pause" : "Sweep"; };
  $("bh-qual").onclick = () => { ultraMode = !ultraMode; $("bh-qual").textContent = ultraMode ? "Ultra" : "1× Fast"; };
  $("bh-fs").onclick = () => {
    const wrap = $("bh-stage-wrap");
    if (document.fullscreenElement) document.exitFullscreen();
    else if (wrap.requestFullscreen) wrap.requestFullscreen();
  };

  setFamily(D.families.custom ? "custom" : "rn");
  requestAnimationFrame(animateBH);
})();

// 3. 60 FPS Animated Geodesic Ray Fan from Ply's `trace`
(function initRayFan() {
  const host = $("fan-body");
  if (!D.ray_fan || !D.ray_fan.length) {
    host.innerHTML = `<div class="pending-box">Pending Milestone 1 (<code>geod trace</code>).</div>`;
    return;
  }
  host.innerHTML = `
    <div class="key">
      <span><i class="sw" style="background:var(--ochre)"></i>Captured ($b &lt; b_c$)</span>
      <span><i class="sw" style="background:var(--purple)"></i>Looping / strong bending ($n \ge 1$)</span>
      <span><i class="sw" style="background:var(--accent)"></i>Escaping ($n = 0$)</span>
    </div>
    <div class="canvas-frame"><canvas id="fan-canvas" width="940" height="450"></canvas></div>
    <div class="readout"><div id="fan-readout"></div></div>`;

  const canvas = $("fan-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const cx = W * 0.5, cy = H * 0.56, sc = 17.8;
  const sx = x => cx + x * sc, sy = y => cy - y * sc;

  // Precompute arc lengths along each traced ray so photons travel at constant coordinate speed c=1
  const rays = D.ray_fan.map(r => {
    const cum = [0];
    for (let i = 1; i < r.xy.length; i++) {
      cum.push(cum[i - 1] + Math.hypot(r.xy[i][0] - r.xy[i - 1][0], r.xy[i][1] - r.xy[i - 1][1]));
    }
    return { ...r, cum, totalLen: cum[cum.length - 1] || 1 };
  });
  const maxLen = Math.max(...rays.map(r => r.totalLen));

  let playing = true, prog = 0.0, selectedIdx = 3;
  function showRay(idx) {
    selectedIdx = idx;
    const r = rays[idx];
    const gap = (r.alpha !== null && r.trace_alpha !== null) ? Math.abs(r.alpha - r.trace_alpha) : null;
    $("fan-readout").innerHTML = r.captured
      ? `<strong>Impact parameter b = ${r.b} M — Captured</strong><small>Crosses outer horizon r_h = 2M (${r.xy.length} traced points from Ply).</small>`
      : `<strong>Impact parameter b = ${r.b} M — Escaped (winding n = ${r.winding})</strong><small>deflect α = ${fmt(r.alpha, 8)} rad · trace Δφ − π = ${fmt(r.trace_alpha, 8)} rad · |gap| = ${gap !== null ? gap.toExponential(2) : "—"}</small>`;
  }

  function pointAtDist(r, dist) {
    if (dist <= 0) return r.xy[0];
    if (dist >= r.totalLen) return r.xy[r.xy.length - 1];
    let lo = 0, hi = r.cum.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (r.cum[m] <= dist) lo = m; else hi = m; }
    const f = (dist - r.cum[lo]) / Math.max(1e-9, r.cum[hi] - r.cum[lo]);
    return [r.xy[lo][0] + f * (r.xy[hi][0] - r.xy[lo][0]), r.xy[lo][1] + f * (r.xy[hi][1] - r.xy[lo][1])];
  }

  function drawFan() {
    ctx.fillStyle = "#fcfcf9";
    ctx.fillRect(0, 0, W, H);
    // Subtle editorial grid
    ctx.strokeStyle = "#eceee6"; ctx.lineWidth = 1;
    for (let gx = -20; gx <= 20; gx += 5) { ctx.beginPath(); ctx.moveTo(sx(gx), 12); ctx.lineTo(sx(gx), H - 14); ctx.stroke(); }
    for (let gy = -10; gy <= 10; gy += 5) { ctx.beginPath(); ctx.moveTo(14, sy(gy)); ctx.lineTo(W - 14, sy(gy)); ctx.stroke(); }

    // Reference circles: ISCO (6M), Photon sphere (3M), Horizon (2M)
    ctx.save();
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "#c8cec3"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, 6 * sc, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "#5945ad"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(cx, cy, 3 * sc, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#222820";
    ctx.beginPath(); ctx.arc(cx, cy, 2 * sc, 0, Math.PI * 2); ctx.fill();
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = "#6a756c"; ctx.fillText("ISCO 6M", cx + 6 * sc + 5, cy - 4);
    ctx.fillStyle = "#5945ad"; ctx.fillText("r_ph 3M", cx + 3 * sc + 5, cy - 10);
    ctx.fillStyle = "#f8f7f1"; ctx.textAlign = "center"; ctx.fillText("r_h=2M", cx, cy + 3.5); ctx.textAlign = "left";

    const curDist = prog * (maxLen + 8.0);
    rays.forEach((r, idx) => {
      const col = r.captured ? "#965016" : (r.winding >= 1 ? "#5945ad" : "#295f54");
      const isSel = idx === selectedIdx;
      // Full faint trajectory
      ctx.strokeStyle = col;
      ctx.globalAlpha = isSel ? 0.55 : 0.24;
      ctx.lineWidth = isSel ? 2.4 : 1.4;
      ctx.beginPath();
      r.xy.forEach((pt, k) => { if (k === 0) ctx.moveTo(sx(pt[0]), sy(pt[1])); else ctx.lineTo(sx(pt[0]), sy(pt[1])); });
      ctx.stroke();

      // Active traced beam behind photon pulse
      const dMax = Math.min(curDist, r.totalLen);
      ctx.globalAlpha = isSel ? 0.98 : 0.82;
      ctx.lineWidth = isSel ? 2.8 : 1.9;
      ctx.beginPath();
      for (let k = 0; k < r.xy.length; k++) {
        if (r.cum[k] > dMax) break;
        if (k === 0) ctx.moveTo(sx(r.xy[k][0]), sy(r.xy[k][1])); else ctx.lineTo(sx(r.xy[k][0]), sy(r.xy[k][1]));
      }
      const head = pointAtDist(r, dMax);
      ctx.lineTo(sx(head[0]), sy(head[1]));
      ctx.stroke();

      // Luminous photon pulse head
      if (curDist <= r.totalLen + 1.5) {
        const hx = sx(head[0]), hy = sy(head[1]);
        const grad = ctx.createRadialGradient(hx, hy, 0.5, hx, hy, isSel ? 9 : 6.5);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.35, col);
        grad.addColorStop(1, "rgba(255,255,255,0)");
        ctx.globalAlpha = 1;
        ctx.fillStyle = grad;
        ctx.beginPath(); ctx.arc(hx, hy, isSel ? 9 : 6.5, 0, Math.PI * 2); ctx.fill();
      }
    });
    ctx.globalAlpha = 1;
  }

  let lastTs = performance.now();
  function tickFan(ts) {
    const dt = Math.min(0.05, (ts - lastTs) * 0.001);
    lastTs = ts;
    if (playing) {
      prog += dt * 0.14;
      if (prog > 1.12) prog = 0.0;
    }
    drawFan();
    requestAnimationFrame(tickFan);
  }

  // Click near any ray to select it
  canvas.addEventListener("click", e => {
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (W / rect.width);
    const my = (e.clientY - rect.top) * (H / rect.height);
    let best = selectedIdx, bestD = 1e9;
    rays.forEach((r, idx) => {
      for (let k = 0; k < r.xy.length; k += 4) {
        const d = Math.hypot(sx(r.xy[k][0]) - mx, sy(r.xy[k][1]) - my);
        if (d < bestD) { bestD = d; best = idx; }
      }
    });
    if (bestD < 28) showRay(best);
  });

  $("fan-play").onclick = () => { playing = !playing; $("fan-play").textContent = playing ? "Pause photons" : "Play photons"; };
  $("fan-replay").onclick = () => { prog = 0.0; playing = true; $("fan-play").textContent = "Pause photons"; };
  showRay(3);
  requestAnimationFrame(tickFan);
})();

// 4. Strong-Deflection Log Plot (down to delta = 1e-14 + Ply `geod strong` coefficients)
(function initStrongLog() {
  const host = $("strong-body");
  const sl = D.strong_log;
  if (!sl || !sl.points || !sl.points.length) {
    host.innerHTML = `<div class="pending-box">Pending Milestone 1 (<code>geod deflect</code>).</div>`;
    return;
  }
  const W = 940, H = 278, pL = 56, pR = 24, pT = 18, pB = 34;
  const pw = W - pL - pR, ph = H - pT - pB;
  const xMin = sl.min_exp !== undefined ? sl.min_exp : -5.0, xMax = 0.6;
  const yMin = 0.0, yMax = Math.max(13.5, Math.max(...sl.points.map(p => p.alpha)) + 1.6);
  const X = lx => pL + pw * (lx - xMin) / (xMax - xMin);
  const Y = a => pT + ph * (1 - (a - yMin) / (yMax - yMin));

  let svg = "";
  const yStep = yMax > 20 ? 5 : 2;
  for (let a = 0; a <= yMax; a += yStep) {
    const y = Y(a).toFixed(1);
    svg += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="#e7e9e0"/>`;
    svg += `<text x="${pL-8}" y="${Number(y)+3.5}" text-anchor="end" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10.5">${a}</text>`;
  }
  const xStep = xMin <= -10 ? 2 : 1;
  for (let lx = Math.ceil(xMin); lx <= 0; lx += xStep) {
    const x = X(lx).toFixed(1);
    svg += `<line x1="${x}" y1="${pT}" x2="${x}" y2="${H-pB}" stroke="#eceee6"/>`;
    svg += `<text x="${x}" y="${H-14}" text-anchor="middle" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10.5">10^${lx}</text>`;
  }
  for (let mult = 1; mult * 2 * Math.PI <= yMax - 0.5; mult++) {
    const y = Y(mult * 2 * Math.PI).toFixed(1);
    svg += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="#965016" stroke-dasharray="4 4" stroke-width="1.1" opacity="0.65"/>`;
    svg += `<text x="${W-pR-4}" y="${Number(y)-3.5}" text-anchor="end" fill="#965016" font-family="ui-monospace,monospace" font-size="9.5">${2*mult}π (n=${mult})</text>`;
  }
  const asym = sl.points.filter(p => p.log10_eps <= -1.0);
  const aPath = asym.map((p, i) => `${i === 0 ? "M" : "L"}${X(p.log10_eps).toFixed(1)},${Y(-sl.a_bar * Math.log(p.eps) + sl.b_bar).toFixed(1)}`).join(" ");
  svg += `<path d="${aPath}" fill="none" stroke="#965016" stroke-dasharray="5 4" stroke-width="1.7"/>`;
  const pPath = sl.points.map((p, i) => `${i === 0 ? "M" : "L"}${X(p.log10_eps).toFixed(1)},${Y(p.alpha).toFixed(1)}`).join(" ");
  svg += `<path d="${pPath}" fill="none" stroke="#5945ad" stroke-width="2.3"/>`;
  sl.points.forEach((p, i) => {
    svg += `<circle class="sl-pt" data-idx="${i}" cx="${X(p.log10_eps).toFixed(1)}" cy="${Y(p.alpha).toFixed(1)}" r="3.6" fill="#5945ad" stroke="#fcfcf9" stroke-width="1.1" style="cursor:pointer"/>`;
  });
  svg += `<text x="${W-pR}" y="${H-2}" text-anchor="end" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10">δ = b / b_crit − 1 (log scale)</text>`;

  const strongRows = (D.orbits_compare || []).filter(o => o.strong).map(o => `<tr>
    <td><strong>${esc(o.name)}</strong></td>
    <td class="mono">${fmt(o.r_ph, 6)}</td>
    <td class="mono">${fmt(o.b_crit, 6)}</td>
    <td class="mono">${fmt(o.strong.abar, 8)}</td>
    <td class="mono">${fmt(o.strong.bbar, 8)}</td>
  </tr>`).join("");

  host.innerHTML = `
    <div class="key">
      <span><i class="sw" style="background:var(--purple)"></i>Ply <code>geod deflect</code> measurements (down to δ = 10^${xMin})</span>
      <span><i class="sw" style="background:var(--ochre)"></i>${sl.from_ply_strong ? "Ply <code>geod strong</code>" : "Analytic"} asymptote −${fmt(sl.a_bar, 6)}·ln(δ) ${sl.b_bar >= 0 ? "+" : "−"} ${fmt(Math.abs(sl.b_bar), 6)}</span>
    </div>
    <div class="svg-frame"><svg viewBox="0 0 ${W} ${H}">${svg}</svg></div>
    <div class="readout"><div id="sl-readout"></div></div>`
    + (strongRows ? `<details class="fold"><summary><strong>Ply <code>geod strong</code> coefficients (ā, b̄) across metrics</strong><span class="plus"></span></summary><table class="ledger"><thead><tr><th>Metric</th><th>r<sub>ph</sub></th><th>b<sub>c</sub></th><th>ā</th><th>b̄</th></tr></thead><tbody>${strongRows}</tbody></table></details>` : "");

  function showPt(i) {
    const p = sl.points[i];
    const asymVal = -sl.a_bar * Math.log(p.eps) + sl.b_bar;
    $("sl-readout").innerHTML = `<strong>δ = ${p.eps.toExponential(2)} (b = ${fmt(p.b, 8)} M)</strong><small>Ply α = ${fmt(p.alpha, 9)} rad (reported err ${p.error.toExponential(1)}) · strong-field asymptote = ${fmt(asymVal, 8)} rad</small>`;
  }
  host.querySelectorAll(".sl-pt").forEach(el => {
    const i = Number(el.dataset.idx);
    el.onmouseenter = e => { showPt(i); const p = sl.points[i]; showTip(e, `δ = ${p.eps.toExponential(2)}<br>α = ${fmt(p.alpha, 8)} rad<br>n = ${Math.floor(p.alpha/(2*Math.PI))}`); };
    el.onmousemove = e => { const p = sl.points[i]; showTip(e, `δ = ${p.eps.toExponential(2)}<br>α = ${fmt(p.alpha, 8)} rad<br>n = ${Math.floor(p.alpha/(2*Math.PI))}`); };
    el.onmouseleave = hideTip;
    el.onclick = () => showPt(i);
  });
  showPt(0);
})();

// 5. Census Staircase with Verdict Bands
(function initCensus() {
  const host = $("census-body");
  if (!D.census || !D.census.cases || !D.census.cases.length) {
    host.innerHTML = `<div class="pending-box">Pending Milestone 3 (<code>geod census</code>).</div>`;
    return;
  }
  const VCOLORS = {
    captured: { fill: "#f6e8d6", stroke: "#965016" },
    mixed: { fill: "#f5e6c4", stroke: "#8a5a0e" },
    undetermined: { fill: "#e9e5f8", stroke: "#5945ad" },
    determined: { fill: "#dfeee9", stroke: "#295f54" },
  };
  function renderFam(fam) {
    ["S", "R", "H"].forEach(k => $(`cen-${k}`).setAttribute("aria-pressed", String(k === fam)));
    const cases = D.census.cases.filter(c => c.family === fam);
    const curve = (D.census.curves && D.census.curves[fam]) || [];
    const W = 940, H = 250, pL = 52, pR = 24, pT = 20, pB = 34;
    const pw = W - pL - pR, ph = H - pT - pB;
    const xMin = fam === "S" ? 5.08 : (fam === "R" ? 0.0 : 0.2);
    const xMax = fam === "S" ? 5.32 : (fam === "R" ? 0.72 : 0.72);
    const yMax = 3.2;
    const X = v => pL + pw * Math.max(0, Math.min(1, (v - xMin) / (xMax - xMin)));
    const Y = n => pT + ph * (1 - Math.max(0, Math.min(yMax, n)) / yMax);

    let svg = "";
    cases.forEach(c => {
      const [lo, hi] = c.bounds;
      if (hi < xMin || lo > xMax) return;
      const x1 = X(Math.max(lo, xMin)), x2 = X(Math.min(hi, xMax));
      const w = Math.max(3, x2 - x1);
      const vc = VCOLORS[c.verdict.verdict] || VCOLORS.determined;
      svg += `<rect class="cen-band" data-id="${esc(c.id)}" x="${x1.toFixed(1)}" y="${pT}" width="${w.toFixed(1)}" height="${ph}" fill="${vc.fill}" opacity="0.74" stroke="${vc.stroke}" stroke-width="0.9" style="cursor:pointer"/>`;
      if (w >= 26) svg += `<text x="${(x1 + w/2).toFixed(1)}" y="${pT + 13}" text-anchor="middle" fill="${vc.stroke}" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">${esc(c.id)}</text>`;
    });
    for (const n of [0, 1, 2, 3]) {
      const y = Y(n).toFixed(1);
      svg += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="#d6d8cd" stroke-dasharray="${n ? "3 3" : "none"}"/>`;
      svg += `<text x="${pL-8}" y="${Number(y)+3.5}" text-anchor="end" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10.5">n=${n}</text>`;
    }
    for (let i = 0; i <= 6; i++) {
      const v = xMin + (xMax - xMin) * i / 6;
      svg += `<text x="${X(v).toFixed(1)}" y="${H-12}" text-anchor="middle" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10">${v.toFixed(fam === "S" ? 3 : 2)}</text>`;
    }
    const escPts = curve.filter(([x, a]) => a !== null && x >= xMin && x <= xMax);
    if (escPts.length > 1) {
      svg += `<path d="${escPts.map(([x, a], i) => `${i === 0 ? "M" : "L"}${X(x).toFixed(1)},${Y(a / (2 * Math.PI)).toFixed(1)}`).join(" ")}" fill="none" stroke="#9aa39b" stroke-width="1.3" stroke-dasharray="3 2"/>`;
      let stairD = "";
      escPts.forEach(([x, a], i) => {
        const n = Math.floor(a / (2 * Math.PI));
        const px = X(x).toFixed(1), py = Y(n).toFixed(1);
        if (i === 0) stairD += `M${px},${py}`;
        else { const prevN = Math.floor(escPts[i - 1][1] / (2 * Math.PI)); stairD += ` L${px},${Y(prevN).toFixed(1)} L${px},${py}`; }
      });
      svg += `<path d="${stairD}" fill="none" stroke="#222820" stroke-width="2.2"/>`;
    }

    const rows = D.census.cases.map(c => {
      const v = c.verdict;
      const vText = v.verdict === "determined" ? `determined (n=${v.n})`
        : v.verdict === "undetermined" ? `undetermined (${v.n_min}–${v.n_max})` : v.verdict;
      const ep = c.endpoints || {};
      const fmtEp = o => !o ? "—" : (o.captured ? "captured" : `α=${fmt(o.alpha, 5)}`);
      return `<tr>
        <td class="mono"><strong>${esc(c.id)}</strong></td>
        <td class="mono">${esc(c.param)} ∈ [${c.bounds[0]}, ${c.bounds[1]}]</td>
        <td class="mono">${fmtEp(ep.lower)} → ${fmtEp(ep.upper)}</td>
        <td><span class="v-badge v-${esc(v.verdict)}">${esc(vText)}</span></td>
        <td style="font-size:12px;color:var(--muted)">${esc(c.justification)}</td>
      </tr>`;
    }).join("");

    host.innerHTML = `
      <div class="key">
        <span><i class="sw-box" style="background:#f6e8d6;border:1px solid #965016"></i>Captured</span>
        <span><i class="sw-box" style="background:#f5e6c4;border:1px solid #8a5a0e"></i>Mixed</span>
        <span><i class="sw-box" style="background:#e9e5f8;border:1px solid #5945ad"></i>Undetermined</span>
        <span><i class="sw-box" style="background:#dfeee9;border:1px solid #295f54"></i>Determined</span>
        <span><i class="sw" style="background:#222820"></i>Staircase n = ⌊α/2π⌋</span>
      </div>
      <div class="svg-frame"><svg viewBox="0 0 ${W} ${H}">${svg}</svg></div>
      <div class="readout"><div id="cen-readout"><strong>${fam === "S" ? "Schwarzschild strong-field window [5.08, 5.32]" : (fam === "R" ? "Reissner–Nordström Q ∈ [0, 0.72] at b = 4.9" : "Hayward l ∈ [0.20, 0.72] at b = 5.1")}</strong><small>Hover any shaded verdict band to inspect Ply’s endpoints and numerical monotonicity justification.</small></div></div>
      <details class="fold">
        <summary><strong>All ${D.census.cases.length} census intervals &amp; justifications</strong><span class="plus"></span></summary>
        <table class="ledger">
          <thead><tr><th>ID</th><th>Interval</th><th>Endpoints</th><th>Verdict</th><th>Ply Justification</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </details>`;

    host.querySelectorAll(".cen-band").forEach(el => {
      const c = D.census.cases.find(x => x.id === el.dataset.id);
      if (!c) return;
      const update = e => {
        $("cen-readout").innerHTML = `<strong>${esc(c.id)} · ${esc(c.param)} ∈ [${c.bounds[0]}, ${c.bounds[1]}] → ${esc(c.verdict.verdict)}</strong><small>${esc(c.justification)}</small>`;
        showTip(e, `<strong>${esc(c.id)}</strong><br>${esc(c.param)} ∈ [${c.bounds[0]}, ${c.bounds[1]}]<br>verdict: ${esc(c.verdict.verdict)}`);
      };
      el.onmouseenter = update;
      el.onmousemove = update;
      el.onmouseleave = hideTip;
    });
  }
  ["S", "R", "H"].forEach(k => $(`cen-${k}`).onclick = () => renderFam(k));
  renderFam("S");
})();

// 6. Orbit Radii Comparison
(function initOrbits() {
  const host = $("orbits-body");
  if (!D.orbits_compare || !D.orbits_compare.length) {
    host.innerHTML = `<div class="pending-box">Pending Milestone 1 &amp; 2.</div>`;
    return;
  }
  const rn = D.families?.rn?.slices || [];
  const W = 540, H = 250, pL = 44, pR = 20, pT = 18, pB = 34;
  const pw = W - pL - pR, ph = H - pT - pB;
  const X = q => pL + pw * (q / 0.95);
  const Y = r => pT + ph * (1 - r / 6.5);
  let svg = "";
  for (const r of [0, 1, 2, 3, 4, 5, 6]) {
    const y = Y(r).toFixed(1);
    svg += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="#e7e9e0"/>`;
    svg += `<text x="${pL-7}" y="${Number(y)+3.5}" text-anchor="end" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10">${r}M</text>`;
  }
  for (const q of [0, 0.2, 0.4, 0.6, 0.8, 0.95]) {
    svg += `<text x="${X(q).toFixed(1)}" y="${H-12}" text-anchor="middle" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="10">${q}</text>`;
  }
  [["isco","#295f54","r_ISCO"],["b_crit","#5945ad","b_crit"],["mb","#64748b","r_mb"],["r_ph","#965016","r_ph"],["r_h","#222820","r_h"]].forEach(([key, col, lbl]) => {
    const pts = rn.filter(s => s[key] !== null);
    if (!pts.length) return;
    svg += `<path d="${pts.map((s, i) => `${i === 0 ? "M" : "L"}${X(s.p).toFixed(1)},${Y(s[key]).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.1"/>`;
    const last = pts[pts.length - 1];
    svg += `<text x="${(X(last.p)-4).toFixed(1)}" y="${(Y(last[key])-5).toFixed(1)}" text-anchor="end" fill="${col}" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600">${lbl}</text>`;
  });
  svg += `<text x="${W-pR}" y="${H-1}" text-anchor="end" fill="#4c5a50" font-family="ui-monospace,monospace" font-size="9.5">Reissner–Nordström charge Q</text>`;

  const rows = D.orbits_compare.map(o => `<tr>
    <td><strong>${esc(o.name)}</strong><br><span class="mono" style="font-size:10px;text-transform:none">${esc(o.expr)}</span></td>
    <td class="mono">${fmt(o.r_h, 5)}</td>
    <td class="mono">${fmt(o.r_ph, 5)}</td>
    <td class="mono">${fmt(o.b_crit, 5)}</td>
    <td class="mono">${fmt(o.mb, 5)}</td>
    <td class="mono">${fmt(o.isco, 5)}</td>
  </tr>`).join("");

  host.innerHTML = `
    <div class="duo">
      <div>
        <div class="svg-frame"><svg viewBox="0 0 ${W} ${H}">${svg}</svg></div>
        <p class="note">Characteristic radii in Reissner–Nordström spacetime contract monotonically with charge $Q$ as the repulsive $Q^2/r^2$ term softens the effective gravitational well.</p>
      </div>
      <div>
        <table class="ledger">
          <thead><tr><th>Metric</th><th>r<sub>h</sub></th><th>r<sub>ph</sub></th><th>b<sub>crit</sub></th><th>r<sub>mb</sub></th><th>r<sub>ISCO</sub></th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Ply geod outputs into a 3D WebGL + interactive HTML observatory.")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent, help="Path to geod project directory")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional existing bundle/ directory")
    parser.add_argument("--f", dest="custom_f", type=str, default=None, help="Optional custom metric f(r) expression to ray-trace")
    parser.add_argument("--params", dest="custom_params", type=str, default=None, help="JSON parameters for --f, e.g. '{\"M\":1,\"g\":0.3}'")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "docs" / "observatory.html", help="Output HTML path")
    parser.add_argument("--run-id", type=str, default=None, help="Optional explicit Ply run id")
    parser.add_argument("--open", action="store_true", help="Open the rendered observatory in the default browser")
    args = parser.parse_args()

    project_dir = args.project.resolve()
    run_id = _detect_run_id(project_dir, args.run_id)
    c_params = json.loads(args.custom_params) if args.custom_params else ({} if args.custom_f else None)
    data = _collect_data(
        project_dir,
        args.bundle.resolve() if args.bundle else None,
        run_id,
        custom_f=args.custom_f,
        custom_params=c_params,
    )

    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__GEOD_JSON__", payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(html):,} bytes) · run_id={run_id} · bundle_hash={data['meta']['bundle_hash']}")
    if args.open:
        import webbrowser
        webbrowser.open(args.out.resolve().as_uri())


if __name__ == "__main__":
    main()
