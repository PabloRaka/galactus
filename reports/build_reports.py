"""
Builds two standalone English PDF reports from verified Colab Tesla T4 benchmarks:
  1. Research_Paper_Rust_MultiGPU_Pretraining_Pipeline.pdf (IEEE/MLSys two-column academic format)
  2. Student_Guide_Rust_Pretraining_Data_Pipeline.pdf (Illustrated study handbook for students)

Renders clean HTML + inline vector SVGs via headless Google Chrome and verifies
generated PDFs with pypdf.
"""

import os
import subprocess
import sys
from pypdf import PdfReader

REPORTS_DIR = os.path.dirname(os.path.abspath(__file__))
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

PAPER_PDF = os.path.join(REPORTS_DIR, "Research_Paper_Rust_MultiGPU_Pretraining_Pipeline.pdf")
GUIDE_PDF = os.path.join(REPORTS_DIR, "Student_Guide_Rust_Pretraining_Data_Pipeline.pdf")


def find_browser() -> str:
    for p in CHROME_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge found for headless PDF rendering.")


def render_html_to_pdf(browser_exe: str, html_content: str, pdf_path: str, tag: str) -> None:
    html_path = os.path.join(REPORTS_DIR, f"_tmp_{tag}.html")
    with open(html_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html_content)
    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        if res.returncode != 0 or not os.path.exists(pdf_path) or os.path.getsize(pdf_path) < 4096:
            raise RuntimeError(
                f"Browser PDF render failed (rc={res.returncode}): {res.stderr}\n{res.stdout}"
            )
    finally:
        if os.path.exists(html_path):
            os.remove(html_path)


# =============================================================================
# SHARED VECTOR CHARTS (SVG)
# =============================================================================

def svg_architecture_comparison() -> str:
    return """
<svg viewBox="0 0 760 250" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
    </marker>
  </defs>

  <!-- Row 1: Python Baseline -->
  <rect x="8" y="8" width="744" height="68" rx="8" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>
  <text x="20" y="27" font-size="11" font-weight="700" fill="#991b1b">A. Python Baseline (nanochat original, per GPU rank)</text>
  <rect x="20" y="36" width="105" height="30" rx="5" fill="#ffffff" stroke="#f87171"/>
  <text x="72" y="50" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">Parquet Zstd</text>
  <text x="72" y="61" text-anchor="middle" font-size="8" fill="#64748b">pyarrow (per rank)</text>
  <line x1="125" y1="51" x2="147" y2="51" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="149" y="36" width="115" height="30" rx="5" fill="#ffffff" stroke="#f87171"/>
  <text x="206" y="50" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">Live BPE + PyList</text>
  <text x="206" y="61" text-anchor="middle" font-size="8" fill="#64748b">tiktoken + GIL/heap</text>
  <line x1="264" y1="51" x2="286" y2="51" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="288" y="36" width="112" height="30" rx="5" fill="#ffffff" stroke="#f87171"/>
  <text x="344" y="50" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">O(N) Best-Fit</text>
  <text x="344" y="61" text-anchor="middle" font-size="8" fill="#64748b">Python list.pop loop</text>
  <line x1="400" y1="51" x2="422" y2="51" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="424" y="36" width="136" height="30" rx="5" fill="#ffffff" stroke="#f87171"/>
  <text x="492" y="50" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">HtoD: int64 [2, B, T]</text>
  <text x="492" y="61" text-anchor="middle" font-size="8" fill="#64748b">16 B/tok over PCIe</text>
  <line x1="560" y1="51" x2="582" y2="51" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="584" y="36" width="156" height="30" rx="5" fill="#fee2e2" stroke="#dc2626"/>
  <text x="662" y="49" text-anchor="middle" font-size="9.5" font-weight="700" fill="#991b1b">4-Rank P99: 392.1 ms</text>
  <text x="662" y="61" text-anchor="middle" font-size="8" fill="#7f1d1d">Sum RssAnon: 1,789 MB</text>

  <!-- Row 2: Phase 1 Live Rust -->
  <rect x="8" y="86" width="744" height="68" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>
  <text x="20" y="105" font-size="11" font-weight="700" fill="#1e40af">B. Phase 1: Single-Crossing Live Rust cdylib (libnanochat_fastdata.so)</text>
  <rect x="20" y="114" width="118" height="30" rx="5" fill="#ffffff" stroke="#60a5fa"/>
  <text x="79" y="128" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">Parquet + Rayon BPE</text>
  <text x="79" y="139" text-anchor="middle" font-size="8" fill="#64748b">inside Rust cdylib</text>
  <line x1="138" y1="129" x2="162" y2="129" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="164" y="114" width="128" height="30" rx="5" fill="#ffffff" stroke="#60a5fa"/>
  <text x="228" y="128" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">BTreeMap O(log N)</text>
  <text x="228" y="139" text-anchor="middle" font-size="8" fill="#64748b">u32 packed docs</text>
  <line x1="292" y1="129" x2="316" y2="129" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="318" y="114" width="136" height="30" rx="5" fill="#ffffff" stroke="#60a5fa"/>
  <text x="386" y="128" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">1 ctypes ptr crossing</text>
  <text x="386" y="139" text-anchor="middle" font-size="8" fill="#64748b">still repeats BPE per rank</text>
  <line x1="454" y1="129" x2="478" y2="129" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <rect x="480" y="114" width="260" height="30" rx="5" fill="#dbeafe" stroke="#2563eb"/>
  <text x="610" y="127" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">2x CPU speed, yet 95.7 ms CUDA P99</text>
  <text x="610" y="139" text-anchor="middle" font-size="8" fill="#1e40af">Live zstd/BPE refills still spike tail latency</text>

  <!-- Row 3: Pattern C -->
  <rect x="8" y="164" width="744" height="78" rx="8" fill="#f0fdfa" stroke="#2dd4bf" stroke-width="1.4"/>
  <text x="20" y="183" font-size="11" font-weight="700" fill="#0f766e">C. Pattern C (Multi-GPU Production): Offline 1x Pretokenize + Zero-Bloat Shared mmap &amp; Pinned int32 DMA</text>
  <rect x="20" y="194" width="132" height="36" rx="5" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="86" y="209" text-anchor="middle" font-size="9.5" font-weight="700" fill="#115e59">Stage 1 (Offline 1x)</text>
  <text x="86" y="221" text-anchor="middle" font-size="8" fill="#134e4a">.tok.bin (u16) + .tok.idx</text>
  <line x1="152" y1="212" x2="176" y2="212" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arr-teal)"/>
  <rect x="178" y="194" width="144" height="36" rx="5" fill="#ffffff" stroke="#14b8a6"/>
  <text x="250" y="209" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">Read-Only mmap (OS)</text>
  <text x="250" y="221" text-anchor="middle" font-size="8" fill="#475569">Shared page cache + Feistel</text>
  <line x1="322" y1="212" x2="346" y2="212" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arr-teal)"/>
  <rect x="348" y="194" width="144" height="36" rx="5" fill="#ffffff" stroke="#14b8a6"/>
  <text x="420" y="209" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">16B DocRef + Pinned x2</text>
  <text x="420" y="221" text-anchor="middle" font-size="8" fill="#475569">int32 [B,T+1] + CUDA Event</text>
  <line x1="492" y1="212" x2="516" y2="212" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arr-teal)"/>
  <rect x="518" y="194" width="222" height="36" rx="5" fill="#0f766e" stroke="#0f766e"/>
  <text x="629" y="209" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">82.95x CUDA | 4-Rank P99: 3.26 ms</text>
  <text x="629" y="221" text-anchor="middle" font-size="8" fill="#ccfbf1">0 pyarrow/tiktoken | Step time -38.1%</text>
</svg>
"""


def svg_latency_and_step_chart() -> str:
    return """
<svg viewBox="0 0 760 220" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <!-- Left Panel: 4-Rank DDP Worst-Rank P99 Latency (Log Scale Visual) -->
  <rect x="6" y="6" width="368" height="208" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="190" y="26" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">4-Rank Concurrent DDP: Worst-Rank P99 Stall (ms)</text>
  <text x="190" y="40" text-anchor="middle" font-size="9" fill="#64748b">Lower is better (straggler bound on NCCL allreduce barriers, CUDA)</text>

  <!-- Gridlines -->
  <line x1="118" y1="56" x2="118" y2="178" stroke="#94a3b8" stroke-width="1"/>
  <line x1="178" y1="56" x2="178" y2="178" stroke="#e2e8f0" stroke-dasharray="3,3"/>
  <line x1="238" y1="56" x2="238" y2="178" stroke="#e2e8f0" stroke-dasharray="3,3"/>
  <line x1="298" y1="56" x2="298" y2="178" stroke="#e2e8f0" stroke-dasharray="3,3"/>
  <line x1="348" y1="56" x2="348" y2="178" stroke="#e2e8f0" stroke-dasharray="3,3"/>

  <!-- Bars scaled out of 400 ms = 230px -->
  <text x="112" y="84" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">Python Baseline</text>
  <rect x="118" y="69" width="225.5" height="22" rx="3" fill="#dc2626"/>
  <text x="230" y="84" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">392.142 ms</text>

  <text x="112" y="122" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">Pattern C Trainer</text>
  <rect x="118" y="107" width="4" height="22" rx="1.5" fill="#0d9488"/>
  <text x="128" y="122" font-size="9.5" font-weight="700" fill="#0f766e">3.260 ms (120.3x lower)</text>

  <text x="112" y="160" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">Pure Rust Core</text>
  <rect x="118" y="145" width="2" height="22" rx="1" fill="#0284c7"/>
  <text x="126" y="160" font-size="9.5" font-weight="700" fill="#0369a1">0.297 ms (1320x lower)</text>

  <text x="118" y="194" text-anchor="middle" font-size="8.5" fill="#64748b">0</text>
  <text x="178" y="194" text-anchor="middle" font-size="8.5" fill="#64748b">104 ms</text>
  <text x="238" y="194" text-anchor="middle" font-size="8.5" fill="#64748b">209 ms</text>
  <text x="298" y="194" text-anchor="middle" font-size="8.5" fill="#64748b">313 ms</text>
  <text x="348" y="194" text-anchor="middle" font-size="8.5" fill="#64748b">400 ms</text>

  <!-- Right Panel: 20-Step GPT Training Loop Breakdown on Tesla T4 -->
  <rect x="386" y="6" width="368" height="208" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="570" y="26" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">20-Step GPT CUDA Training Step Breakdown (T4)</text>
  <text x="570" y="40" text-anchor="middle" font-size="9" fill="#64748b">B=4, T=512, buffer_size=1000 | Final loss identical: 9.8051</text>

  <!-- Stacked / summary bars: scale 140ms = 230px -->
  <text x="488" y="84" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">Python Baseline</text>
  <rect x="494" y="68" width="205.7" height="24" rx="3" fill="#dc2626"/>
  <text x="597" y="84" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">125.22 ms/step (P99 fetch: 444.3 ms)</text>

  <text x="488" y="126" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">Pattern C Trainer</text>
  <rect x="494" y="110" width="127.2" height="24" rx="3" fill="#0d9488"/>
  <text x="557" y="126" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">77.45 ms (-38.1%)</text>
  <text x="628" y="126" font-size="9" font-weight="600" fill="#0f766e">P99 fetch: 0.619 ms</text>

  <rect x="404" y="150" width="332" height="48" rx="5" fill="#ecfeff" stroke="#a5f3fc"/>
  <text x="570" y="169" text-anchor="middle" font-size="9.5" font-weight="700" fill="#155e75">717x Lower Data-Fetch P99 Tail Latency During Training</text>
  <text x="570" y="185" text-anchor="middle" font-size="8.8" fill="#164e63">444.283 ms -> 0.619 ms | int32 HtoD gives 0.0 gradient diff vs int64</text>
</svg>
"""


def svg_memory_footprint_chart() -> str:
    return """
<svg viewBox="0 0 760 205" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <rect x="6" y="6" width="748" height="193" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="380" y="27" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">4-Rank Concurrent DDP Host Memory Footprint (Linux /proc, CPU Isolation)</text>
  <text x="380" y="42" text-anchor="middle" font-size="9" fill="#64748b">Sum PSS (proportional shared + private) vs Sum RssAnon (private heap) across 4 parallel rank processes</text>

  <!-- Legend -->
  <rect x="235" y="50" width="12" height="10" rx="2" fill="#334155"/>
  <text x="252" y="59" font-size="9" fill="#1e293b">Sum PSS (MB)</text>
  <rect x="355" y="50" width="12" height="10" rx="2" fill="#0ea5e9"/>
  <text x="372" y="59" font-size="9" fill="#1e293b">Sum RssAnon / Private Heap (MB)</text>

  <!-- Axis baseline at x=165, scale 2200 MB = 500 px -->
  <line x1="165" y1="68" x2="165" y2="176" stroke="#94a3b8"/>

  <!-- Python Baseline -->
  <text x="157" y="85" text-anchor="end" font-size="10" font-weight="600" fill="#1e293b">Python (4x Ranks)</text>
  <rect x="165" y="72" width="453.2" height="12" rx="2" fill="#334155"/>
  <text x="624" y="82" font-size="9" font-weight="700" fill="#1e293b">1,994.2 MB</text>
  <rect x="165" y="86" width="395.5" height="12" rx="2" fill="#0ea5e9"/>
  <text x="566" y="96" font-size="9" font-weight="700" fill="#0369a1">1,740.3 MB</text>

  <!-- Pattern C Trainer -->
  <text x="157" y="124" text-anchor="end" font-size="10" font-weight="600" fill="#1e293b">Pattern C Trainer (PyTorch)</text>
  <rect x="165" y="111" width="313.1" height="12" rx="2" fill="#334155"/>
  <text x="484" y="121" font-size="9" font-weight="700" fill="#0f766e">1,377.7 MB (-30.9%)</text>
  <rect x="165" y="125" width="258.2" height="12" rx="2" fill="#0ea5e9"/>
  <text x="429" y="135" font-size="9" font-weight="700" fill="#0369a1">1,136.0 MB (-604.3 MB private heap)</text>

  <!-- Pattern C Standalone -->
  <text x="157" y="163" text-anchor="end" font-size="10" font-weight="600" fill="#1e293b">Pattern C Standalone (Pure Rust)</text>
  <rect x="165" y="150" width="11.3" height="12" rx="2" fill="#334155"/>
  <text x="182" y="160" font-size="9" font-weight="700" fill="#0f766e">49.5 MB (-97.5% vs Python)</text>
  <rect x="165" y="164" width="2" height="12" rx="1" fill="#0ea5e9"/>
  <text x="174" y="174" font-size="9" font-weight="700" fill="#0369a1">0.8 MB total (0.2 MB/rank private heap)</text>

  <text x="380" y="192" text-anchor="middle" font-size="8.5" fill="#475569">Note: Remaining 1,136 MB RssAnon in Pattern C Trainer belongs to 4x Python + PyTorch runtimes; data loader overhead is &lt; 1 MB.</text>
</svg>
"""


# =============================================================================
# 1. RESEARCH PAPER HTML (IEEE / MLSys Two-Column Format)
# =============================================================================

def build_research_paper_html() -> str:
    arch_svg = svg_architecture_comparison()
    lat_svg = svg_latency_and_step_chart()
    mem_svg = svg_memory_footprint_chart()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Eliminating Host Bottlenecks in Multi-GPU LLM Pretraining with a Two-Stage Rust Memory-Mapped Pipeline</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 17mm 14mm;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.5pt;
      color: #475569;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", Times, serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: #0f172a;
    margin: 0;
    padding: 0;
  }}
  .paper-header {{
    text-align: center;
    border-bottom: 1.5px solid #0f172a;
    padding-bottom: 10pt;
    margin-bottom: 10pt;
  }}
  .venue-tag {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8pt;
    letter-spacing: 0.9px;
    text-transform: uppercase;
    color: #0f766e;
    font-weight: 700;
    margin-bottom: 4pt;
  }}
  h1.paper-title {{
    font-size: 16.5pt;
    line-height: 1.2;
    margin: 2pt 0 6pt 0;
    font-weight: 700;
    color: #0f172a;
  }}
  .authors {{
    font-size: 9.8pt;
    color: #1e293b;
    margin-bottom: 2pt;
  }}
  .affil {{
    font-size: 8.4pt;
    color: #475569;
    font-style: italic;
  }}
  .abstract-box {{
    background: #f8fafc;
    border-left: 3px solid #0f172a;
    border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    padding: 8pt 11pt;
    margin-bottom: 12pt;
    font-size: 8.8pt;
    text-align: justify;
  }}
  .abstract-box strong {{
    text-transform: uppercase;
    font-size: 8.2pt;
    letter-spacing: 0.4px;
  }}
  .keywords {{
    margin-top: 4pt;
    font-size: 8.2pt;
    color: #334155;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 17pt;
    column-rule: 0.5px solid #e2e8f0;
    text-align: justify;
  }}
  h2 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10.6pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.35px;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2pt;
    margin: 10pt 0 5pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.4pt;
    font-weight: 700;
    color: #1e293b;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
  }}
  ul, ol {{
    margin: 3pt 0 6pt 14pt;
    padding: 0;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  code, pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2px;
  }}
  pre {{
    padding: 6pt 8pt;
    border-left: 2.5px solid #0f766e;
    overflow-x: hidden;
    white-space: pre-wrap;
    break-inside: avoid;
    margin: 5pt 0;
  }}
  .full-span {{
    column-span: all;
    margin: 9pt 0;
    break-inside: avoid;
  }}
  .figure-block {{
    column-span: all;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7pt 8pt;
    background: #ffffff;
    margin: 8pt 0;
    break-inside: avoid;
  }}
  .fig-caption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.2pt;
    color: #334155;
    margin-top: 4pt;
    text-align: left;
  }}
  .table-block {{
    column-span: all;
    margin: 8pt 0;
    break-inside: avoid;
  }}
  .table-title {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3pt;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.7pt;
  }}
  th, td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 3pt 3.5pt;
    text-align: right;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  td code {{
    white-space: nowrap;
  }}
  thead th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    border-top: 1.5px solid #0f172a;
  }}
  tr.highlight {{
    background: #f0fdfa;
    font-weight: 700;
  }}
  tr.standalone {{
    background: #eff6ff;
  }}
  .note-inline {{
    background: #fffbeb;
    border-left: 2.5px solid #d97706;
    padding: 5pt 7pt;
    margin: 5pt 0;
    font-size: 8.5pt;
    break-inside: avoid;
  }}
  .eq-box {{
    text-align: center;
    font-family: Cambria, Georgia, serif;
    font-style: italic;
    margin: 5pt 0;
    padding: 4pt;
    background: #f8fafc;
    border-radius: 3px;
    break-inside: avoid;
  }}
  .ref-list {{
    font-size: 8.1pt;
    line-height: 1.35;
    text-align: left;
  }}
</style>
</head>
<body>

<div class="paper-header">
  <div class="venue-tag">Research-Pretrain Systems Monograph &bull; November 2026</div>
  <h1 class="paper-title">Eliminating Host Bottlenecks in Multi-GPU LLM Pretraining via a Two-Stage Rust Memory-Mapped Pipeline</h1>
  <div class="authors">Research-Pretrain Empirical Study (Baseline: <code>karpathy/nanochat</code>)</div>
  <div class="affil">Hardware Validation: Google Colab NVIDIA Tesla T4 (15,360 MiB VRAM), 2 vCPU, 12 GiB Host RAM, <code>rustc 1.100.1</code></div>
</div>

<div class="abstract-box">
  <strong>Abstract—</strong>Modern Distributed Data Parallel (DDP) pretraining loops frequently suffer from host-side CPU contention, private heap duplication, and long-tail latency stalls when streaming compressed Parquet shards and performing live Byte-Pair Encoding (BPE) inside every Python rank process. Inspired by Anthropic's empirical findings on full-system Rust migration, we investigate replacing the Python input pipeline of <code>karpathy/nanochat</code> in two phases. First, we show that moving Parquet reading, Rayon-parallel BPE tokenization, and <i>O</i>(log <i>N</i>) best-fit packing behind a single-crossing Rust <code>cdylib</code> doubles loop throughput (1.90&times;&ndash;2.07&times;) yet reduces whole-process OS CPU time by only 16&ndash;25% and Peak RSS by &lt;15&nbsp;MB because PyArrow/Tiktoken runtimes and duplicated worker state remain resident in Python. Moreover, live per-batch zstd decompression and tokenization still induce 95.67&nbsp;ms P99 CUDA fetch stalls. Second, we architect <b>Pattern&nbsp;C</b>: an offline one-time Rust pre-tokenization stage writing compact <code>u16</code>/<code>u32</code> binary shards (<code>.tok.bin</code> + <code>.tok.idx</code>) paired with an in-process zero-bloat Rust <code>mmap</code> consumer writing packed <code>int32</code> rows directly into double-buffered CUDA pinned memory guarded by per-slot <code>torch.cuda.Event</code> barriers. Verified using Anthropic's Golden Oracle parity methodology across 5/5 correctness tests (0 token mismatches, <code>0.0</code> loss and gradient divergence on <code>nanochat.gpt.GPT</code>), Pattern&nbsp;C achieves <b>82.95&times;</b> CUDA feeder speedup (25.1M&nbsp;tok/s), lowers 4-rank concurrent DDP worst-rank P99 tail latency by <b>120.3&times;</b> (392.14&nbsp;ms &rarr; 3.26&nbsp;ms), cuts 4-rank node private heap (<code>RssAnon</code>) by 536&ndash;604&nbsp;MB, reduces HtoD PCIe bandwidth 4&times;, and accelerates an end-to-end 20-step Tesla&nbsp;T4 training loop by <b>38.1%</b> (125.22&nbsp;ms &rarr; 77.45&nbsp;ms per step) with a <b>717&times;</b> reduction in data-fetch P99 stalls.
  <div class="keywords"><strong>Keywords:</strong> LLM Pretraining, Rust Systems Engineering, Distributed Data Parallel, Memory-Mapped I/O, Feistel Permutation, CUDA Pinned Memory, Golden Oracle Verification.</div>
</div>

<div class="two-col">

<h2>1. Introduction</h2>
<p>In distributed large language model (LLM) pretraining, collective synchronization operators such as NCCL <code>AllReduce</code> and <code>ReduceScatter</code> impose a strict synchronous barrier at every optimization step. Consequently, multi-GPU training throughput on an 8-GPU or 64-GPU cluster is governed not by the average (P50) data-loader latency, but by the <em>worst-rank tail latency</em> (P99 across all ranks). Any rank stalling for 300&ndash;450&nbsp;ms on Parquet decompression, Python garbage collection, or live BPE tokenization stalls every accelerator in the communication group.</p>
<p>Anthropic's Nov&nbsp;2026 engineering post-mortem (<em>Migrating Our API to Rust</em>) demonstrated two transferable lessons: (1) fine-grained Python&ndash;Rust FFI ping-pong wastes substantial overhead compared to whole-pipeline Rust migration, and (2) behavioral parity during rewrites requires automated <em>Golden Oracle</em> differential testing rather than relying solely on rewritten unit tests. Applying these principles to <code>karpathy/nanochat</code>, we study how far host-side Python data pipelines limit multi-GPU pretraining and design an architecture tailored specifically for multi-rank CUDA nodes.</p>

<h2>2. Problem Analysis &amp; Architectural Evolution</h2>
<h3>2.1 Why Naive Live Rust FFI Falls Short</h3>
<p>In Phase&nbsp;1, we ported <code>nanochat</code>'s entire live pipeline&mdash;Parquet column projection (<code>parquet 60</code>), parallel BPE (<code>tiktoken-rs</code> + Rayon), SplitMix64 shuffling, and <code>BTreeMap</code> best-fit packing&mdash;into a native Rust library (<code>rust_dataloader/src/lib.rs</code>) invoked once per batch via a single <code>ctypes</code> pointer crossing (<code>libnanochat_fastdata.so</code>).</p>
<p>While loop throughput doubled (1.90&times;&ndash;2.07&times;) with 0 token mismatches across 5 Oracle parity tests (cross-mode checksum <code>56a95567ba5494f8</code>), Linux OS metrics exposed three limitations for multi-GPU training:</p>
<ol>
  <li><b>Runtime Resident Bloat:</b> Importing PyTorch, PyArrow, Tiktoken, and CUDA adds ~574&ndash;736&nbsp;MB RSS per rank before loading weights. Inside Python, Rust only trimmed Peak RSS from 736.5&nbsp;MB to 722.2&nbsp;MB on CPU. Conversely, our standalone Rust binary required just <b>37.7&nbsp;MB</b> Peak RSS (&minus;94.9%) and <b>1.791&nbsp;s</b> OS CPU (&minus;69.9%).</li>
  <li><b>Redundant <i>W</i>&times; CPU Tokenization:</b> On an <i>N</i>-rank node, every rank independently decompresses and tokenizes text once per epoch, burning host CPU budget and memory bandwidth.</li>
  <li><b>Live Refill P99 Spikes:</b> Even in compiled Rust, live row-group refill triggered P99 spikes of <b>95.666&nbsp;ms</b> on CUDA because buffer depletion forces synchronous decompression and BPE bursts.</li>
</ol>

<h3>2.2 Rejecting /dev/shm IPC Daemons for Pattern C</h3>
<p>An alternative design uses a standalone Rust producer daemon pushing packed batches through POSIX pipes or <code>/dev/shm</code> shared rings to lightweight PyTorch workers. Architectural evaluation rejected that approach on four systems grounds:</p>
<ul>
  <li><b>Pageable <code>tmpfs</code> vs. Pinned DMA:</b> <code>/dev/shm</code> lives in pageable kernel page cache, forcing either an extra CPU memcpy into <code>cudaHostAlloc</code> pinned memory or slower non-pinned HtoD staging transfers.</li>
  <li><b>Async HtoD Slot-Aliasing Hazards:</b> Without cross-process CUDA IPC events, a fast producer overwrites shared slots while GPU DMA is still reading them.</li>
  <li><b>Container Failures:</b> Docker defaults <code>/dev/shm</code> to 64&nbsp;MB; <code>SIGKILL</code> / OOM kills leak unlinked POSIX segments.</li>
  <li><b>Descriptor Deadlocks:</b> <code>fork</code>/<code>torchrun</code> pipe inheritance causes silent hangs under NCCL failures.</li>
</ul>
<p>We therefore designed <b>Pattern&nbsp;C</b>: keep Parquet/BPE offline (Stage&nbsp;1), and embed a zero-bloat Rust <code>mmap</code> packer directly inside each PyTorch rank process writing into double-buffered pinned host memory (Stage&nbsp;2).</p>

<div class="figure-block">
  {arch_svg}
  <div class="fig-caption"><b>Figure 1. Architectural Evolution.</b> Transition from per-rank live Python Parquet/BPE (Row&nbsp;A), through Phase&nbsp;1 live Rust FFI (Row&nbsp;B), to Pattern&nbsp;C (Row&nbsp;C): offline pre-tokenization paired with OS page-cache-shared read-only <code>mmap</code>, O(1)-RAM Feistel sharding, and double-buffered <code>int32</code> pinned HtoD DMA.</div>
</div>

<h2>3. Pattern C System Architecture</h2>
<h3>3.1 Stage 1: Compact Binary Shard Format</h3>
<p>The offline CLI (<code>src/bin/pretokenize.rs</code>) processes sorted <code>*.parquet</code> shards once using a Rayon pool, prepending <code>bos_token_id</code> to every document in exact shard and row-group order. Token width adapts automatically from the serialized <code>NCTK</code> vocabulary header: <code>u16</code> (2&nbsp;B/token) when <code>vocab_size &le; 65,536</code> (covering GPT-2 50,257 and 50,304 padded), otherwise <code>u32</code>. Each shard emits two immutable little-endian files:</p>
<ul>
  <li><code>.tok.bin</code>: 32-byte header (<code>"NCTOKBIN"</code> magic, version=1, <code>dtype_bytes</code>, <code>bos_id</code>, <code>vocab_size</code>, <code>shard_tokens</code>) followed by packed tokens.</li>
  <li><code>.tok.idx</code>: 32-byte header (<code>"NCTOKIDX"</code> magic, version=1, <code>num_rgs</code>, <code>shard_docs</code>, <code>shard_tokens</code>) followed by <code>N+1</code> <code>u64</code> token offsets enabling <i>O</i>(1) slice resolution for any document ID.</li>
</ul>
<p>Critically, documents are stored un-packed at natural boundaries, preserving full flexibility to alter sequence length <code>T</code>, batch size <code>B</code>, DDP world size, or shuffle seed without re-tokenizing.</p>

<h3>3.2 Stage 2: Shared mmap, Feistel Sharding &amp; 16B DocRef Packing</h3>
<p>Stage&nbsp;2 (<code>PretokDataLoader</code> in <code>src/pretok.rs</code>) opens shards via read-only kernel memory mapping (<code>memmap2::Mmap</code>) with <code>madvise(MADV_RANDOM)</code> when shuffling and <code>MADV_SEQUENTIAL</code> otherwise. Across <i>W</i> ranks on a multi-GPU node, Linux maps identical physical DRAM page-cache frames into every rank's address space, eliminating duplicate cached shard pages (reflected in Linux Proportional Set Size, <code>PSS</code>).</p>
<p>To prevent <i>O</i>(<i>N</i>) index-array allocations on multi-billion-document corpora, global document shuffling for <code>shuffle_seed &ge; 0</code> uses a 4-round cycle-walking <b>Feistel permutation</b> (<code>FeistelPerm</code>) keyed by <code>seed ^ (epoch * &phi;)</code>:</p>
<div class="eq-box">
  <i>p<sub>k</sub></i> = Feistel<sub>seed,epoch</sub>(<i>k</i> &middot; <i>W</i> + <i>r</i>) &isin; [0, <i>N</i><sub>docs</sub>), &nbsp;&nbsp; <i>&forall; r &isin; [0, W)</i>
</div>
<p>Because the round function (SplitMix64 avalanching) is invertible and cycle-walking rejects only outputs &ge; <i>N</i><sub>docs</sub>, <code>FeistelPerm</code> guarantees mathematically disjoint coverage across all <i>W</i> DDP ranks in <b>O(1) RAM</b> (~64&nbsp;bytes state). Selected documents remain uncopied on disk and are indexed in an ordered <code>BTreeMap&lt;(usize, u64), DocRef&gt;</code> storing 16-byte descriptors (<code>shard_idx: u32, len: u32, tok_offset: u64</code>). Best-fit selection executes in <i>O</i>(log&nbsp;<i>B</i><sub>buf</sub>), breaking ties by earliest <code>seq_id</code> to match Python's linear-scan FIFO semantics identically. Exact mid-epoch checkpointing serializes <code>NCPSTATE</code> snapshots (44-byte header + 24&nbsp;B per buffered descriptor).</p>

<h3>3.3 Zero-Bloat CUDA Consumer &amp; Single int32 HtoD</h3>
<p>The Python consumer (<code>nanochat/fast_dataloader.py</code>) imports only Python's standard library and <code>torch</code>&mdash;asserting the absence of <code>pyarrow</code>, <code>tiktoken</code>, and <code>rustbpe</code>. Two CUDA optimizations eliminate host/PCIe waste:</p>
<ol>
  <li><b>Single <code>int32 [B, T+1]</code> HtoD DMA (4&times; PCIe reduction):</b> Whereas <code>nanochat/dataloader.py</code> copies <code>int64 [2, B, T]</code> (16&nbsp;B/token), Pattern&nbsp;C writes packed overlapping windows once as <code>int32 [B, T+1]</code> (4&nbsp;B/token, saving ~4&times; host-to-device bytes). Because PyTorch <code>nn.Embedding</code> supports <code>int32</code> indices natively, only target labels are widened on-device to <code>int64</code> for <code>F.cross_entropy</code>.</li>
  <li><b>Double-Buffered Pinned Memory + CUDA Events:</b> Two <code>pin_memory=True</code> host buffers alternate each step. Before Rust fills slot <code>s &isin; &#123;0, 1&#125;</code>, Python synchronizes <code>self._slot_events[s]</code>, ensuring the prior non-blocking PCIe DMA from slot <code>s</code> has completed while keeping GPU execution decoupled.</li>
</ol>

<h2>4. Golden Oracle Verification &amp; Caught Bugs</h2>
<p>Following Anthropic's dual-verification strategy, we kept the untouched Python dataloader as a <b>Golden Oracle</b> and built automated differential suites across all modes:</p>
<ul>
  <li><b>Rust Unit Tests (5/5 passed):</b> <code>test_feistel_bijection_and_ddp_disjointness</code>, <code>test_pretok_roundtrip_i32_i64_and_snapshot_resume</code>, <code>test_btreemap_tie_breaking_matches_python_fifo</code>, <code>test_parse_tokenizer_blob_and_encode</code>, <code>test_splitmix64_determinism</code>.</li>
  <li><b>Pattern&nbsp;C Parity Suite (<code>tests/test_pretok_pipeline.py</code>, 5/5 passed):</b> (1) <code>test_oracle_parity_world1</code>: 0 token mismatches across 20 batches vs. Python Oracle for both <code>int64</code> and <code>int32</code>; (2) <code>test_dynamic_max_seq_len</code>: verified BOS alignment at <code>T &isin; &#123;128, 512, 2048, 4096&#125;</code> from one shard set; (3) <code>test_multirank_ddp_disjointness</code>: 0 overlapping sequences across ranks for <code>world_size &isin; &#123;4, 8&#125;</code>; (4) <code>test_exact_snapshot_resume</code>: bit-exact resume on rank&nbsp;2 of&nbsp;4; (5) <code>test_cuda_int32_vs_int64_gpt_parity</code>: <code>0.0</code> loss difference and <code>0.0</code> max parameter gradient difference on Tesla&nbsp;T4 CUDA.</li>
</ul>
<div class="note-inline">
  <b>Engineering Bugs Caught by Integration Testing:</b> (1) <i>Multi-Rank Barrier Divergence:</i> Cross-process <code>smaps_rollup</code> measurement required two synchronized file barriers (<code>.start</code> and <code>.mem</code>) in <code>bench_pretok_pipeline.rs</code> so concurrent workers hold mappings open simultaneously during PSS accounting. (2) <i>Non-Contiguous Slice Crash in <code>gpt.py:520</code>:</i> Returning strided slices <code>self._gpu_row[:, :-1]</code> and <code>[:, 1:]</code> caused <code>targets.view(-1)</code> in <code>nanochat/gpt.py</code> to fail on <code>int64</code> tensors with <code>RuntimeError: view size is not compatible with input tensor's size and stride</code>. Allocating persistent contiguous device buffers (<code>_gpu_inputs</code>, <code>_gpu_targets</code>) resolved the crash cleanly with zero per-step GPU allocation overhead.
</div>

<h2>5. Empirical Evaluation (Colab Tesla T4)</h2>
<p>All experiments ran on Google Colab Linux (2 Intel Xeon vCPUs, 12&nbsp;GiB RAM, NVIDIA Tesla&nbsp;T4 15,360&nbsp;MiB). CPU usage (<code>ru_utime + ru_stime</code>) and Peak RSS (<code>ru_maxrss</code>) were captured via <code>os.wait4(pid, 0)</code> from parent orchestrators; concurrent private vs. shared memory was read directly from <code>/proc/self/status</code> (<code>RssAnon</code>, <code>RssFile</code>, <code>VmHWM</code>) and <code>/proc/self/smaps_rollup</code> (<code>Pss</code>).</p>

<div class="table-block">
  <div class="table-title">Table I. Phase 1 Live Parquet+BPE Baseline vs. Pure-Rust Isolation (B=8, T=512, 100 batches = 409,600 tok, 2 threads)</div>
  <table>
    <thead>
      <tr><th>Device</th><th>Mode</th><th>Wall (s)</th><th>tok/s</th><th>Speedup</th><th>OS CPU (s)</th><th>CPU Red.</th><th>Peak RSS (MB)</th><th>Delta RSS (MB)</th></tr>
    </thead>
    <tbody>
      <tr><td>CPU</td><td><code>python</code> (Parquet+Tiktoken)</td><td>2.141</td><td>191,288</td><td>1.00&times;</td><td>5.943</td><td>&mdash;</td><td>736.5</td><td>+162.7</td></tr>
      <tr><td>CPU</td><td><code>rust-cdylib</code> (live Parquet+BPE)</td><td>1.033</td><td>396,519</td><td>2.07&times;</td><td>4.449</td><td>&minus;25.1%</td><td>722.2</td><td>+148.4</td></tr>
      <tr class="standalone"><td>CPU</td><td><code>rust-standalone</code> (no Python)</td><td>0.958</td><td>427,679</td><td>2.24&times;</td><td>1.791</td><td>&minus;69.9%</td><td>37.7</td><td>&minus;94.9% total</td></tr>
      <tr><td>CUDA</td><td><code>python</code></td><td>2.275</td><td>180,015</td><td>1.00&times;</td><td>5.806</td><td>&mdash;</td><td>827.0</td><td>+254.6</td></tr>
      <tr><td>CUDA</td><td><code>rust-cdylib</code></td><td>1.200</td><td>341,363</td><td>1.90&times;</td><td>4.874</td><td>&minus;16.1%</td><td>817.6</td><td>+244.9</td></tr>
      <tr class="standalone"><td>CUDA</td><td><code>rust-standalone</code></td><td>0.989</td><td>414,195</td><td>2.30&times;</td><td>1.857</td><td>&minus;68.0%</td><td>37.7</td><td>&minus;95.4% total</td></tr>
    </tbody>
  </table>
</div>

<div class="table-block">
  <div class="table-title">Table II. Pattern C Stage 1 Offline Pre-Tokenization (<code>pretokenize</code>, 2 threads on synthetic WikiText-style Parquet shards)</div>
  <table>
    <thead>
      <tr><th>Shards</th><th>Documents</th><th>Tokens (BOS-prepended)</th><th>Token Dtype</th><th>Parquet In (MB)</th><th>Binary Out (MB)</th><th>Elapsed (s)</th><th>Throughput (tok/s)</th></tr>
    </thead>
    <tbody>
      <tr class="highlight"><td>4</td><td>16,384</td><td>15,683,460</td><td><code>u16</code> (2 B/tok)</td><td>3.08</td><td>30.04</td><td>6.2989</td><td>2,489,870.04</td></tr>
    </tbody>
  </table>
</div>

<div class="table-block">
  <div class="table-title">Table III. Pattern C Single-Rank 4-Way Benchmark (B=8, T=512, 200 batches = 819,200 tokens, threads=2)</div>
  <table>
    <thead>
      <tr><th>Device</th><th>Mode</th><th>Wall (s)</th><th>tok/s</th><th>Speedup</th><th>P50 (ms)</th><th>P99 (ms)</th><th>OS CPU (s)</th><th>CPU Red.</th><th>Peak RSS (MB)</th><th>RssAnon (MB)</th><th>RssFile (MB)</th><th>PSS (MB)</th></tr>
    </thead>
    <tbody>
      <tr><td>CUDA</td><td><code>python</code></td><td>2.705</td><td>302,798</td><td>1.00&times;</td><td>3.342</td><td>77.514</td><td>7.175</td><td>+0.0%</td><td>845.9</td><td>442.0</td><td>333.7</td><td>773.6</td></tr>
      <tr><td>CUDA</td><td><code>rust-live-cdylib</code></td><td>2.732</td><td>299,800</td><td>0.99&times;</td><td>0.053</td><td>95.666</td><td>5.753</td><td>+19.8%</td><td>825.5</td><td>370.2</td><td>332.2</td><td>700.3</td></tr>
      <tr class="highlight"><td>CUDA</td><td><code>pattern-c-trainer</code></td><td>0.033</td><td>25,116,307</td><td>82.95&times;</td><td>0.077</td><td>0.233</td><td>2.547</td><td>+64.5%</td><td>752.8</td><td>313.3</td><td>311.5</td><td>625.3</td></tr>
      <tr class="standalone"><td>CUDA</td><td><code>pattern-c-standalone</code></td><td>0.002</td><td>386,005,783</td><td>1274.80&times;</td><td>0.007</td><td>0.039</td><td>0.004</td><td>+99.9%</td><td>17.2</td><td>0.2</td><td>10.2</td><td>8.9</td></tr>
      <tr><td>CPU</td><td><code>python</code></td><td>2.489</td><td>329,113</td><td>1.00&times;</td><td>3.305</td><td>76.338</td><td>6.939</td><td>+0.0%</td><td>749.9</td><td>429.8</td><td>262.1</td><td>677.9</td></tr>
      <tr><td>CPU</td><td><code>rust-live-cdylib</code></td><td>1.504</td><td>544,822</td><td>1.66&times;</td><td>0.031</td><td>53.226</td><td>5.495</td><td>+20.8%</td><td>729.8</td><td>358.2</td><td>260.3</td><td>604.4</td></tr>
      <tr class="highlight"><td>CPU</td><td><code>pattern-c-trainer</code></td><td>0.010</td><td>86,025,399</td><td>261.39&times;</td><td>0.039</td><td>0.112</td><td>2.543</td><td>+63.4%</td><td>630.5</td><td>284.0</td><td>235.2</td><td>505.6</td></tr>
      <tr class="standalone"><td>CPU</td><td><code>pattern-c-standalone</code></td><td>0.003</td><td>281,971,418</td><td>856.76&times;</td><td>0.010</td><td>0.059</td><td>0.005</td><td>+99.9%</td><td>16.9</td><td>0.2</td><td>10.2</td><td>8.9</td></tr>
    </tbody>
  </table>
</div>

<div class="table-block">
  <div class="table-title">Table IV. Concurrent 4-Rank DDP Simulation (B=8/rank, T=512, 200 batches/rank = 3,276,800 agg. tok, shuffle_seed=42)</div>
  <table>
    <thead>
      <tr><th>Device</th><th>Mode (4&times; Concurrent Ranks)</th><th>Node Wall (s)</th><th>Agg tok/s</th><th>Worst-Rank P99 (ms)</th><th>Total Node CPU (s)</th><th>Sum PSS (MB)</th><th>Sum RssAnon (MB)</th></tr>
    </thead>
    <tbody>
      <tr><td>CUDA</td><td><code>python</code></td><td>12.072</td><td>271,436</td><td>392.142</td><td>36.123</td><td>2,365.8</td><td>1,789.3</td></tr>
      <tr class="highlight"><td>CUDA</td><td><code>pattern-c-trainer</code></td><td>0.130</td><td>25,137,509</td><td>3.260</td><td>13.907</td><td>1,831.7</td><td>1,253.2</td></tr>
      <tr class="standalone"><td>CUDA</td><td><code>pattern-c-standalone</code></td><td>0.008</td><td>405,544,554</td><td>0.297</td><td>0.025</td><td>43.7</td><td>0.8</td></tr>
      <tr><td>CPU</td><td><code>python</code></td><td>11.775</td><td>278,284</td><td>406.093</td><td>35.383</td><td>1,994.2</td><td>1,740.3</td></tr>
      <tr class="highlight"><td>CPU</td><td><code>pattern-c-trainer</code></td><td>0.038</td><td>86,644,279</td><td>4.145</td><td>12.964</td><td>1,377.7</td><td>1,136.0</td></tr>
      <tr class="standalone"><td>CPU</td><td><code>pattern-c-standalone</code></td><td>0.008</td><td>427,111,575</td><td>0.331</td><td>0.024</td><td>49.5</td><td>0.8</td></tr>
    </tbody>
  </table>
</div>

<div class="figure-block">
  {lat_svg}
  <div class="fig-caption"><b>Figure 2. Multi-Rank Tail Latency &amp; End-to-End Step Acceleration.</b> Left: Eliminating live decompression/BPE removes the 392.142&nbsp;ms worst-rank P99 straggler tail across 4 concurrent ranks. Right: On an actual 20-step <code>nanochat.gpt.GPT</code> CUDA run (Table&nbsp;V), average step time drops by 38.1% solely from eliminating data stalls.</div>
</div>

<div class="table-block">
  <div class="table-title">Table V. 20-Step <code>nanochat.gpt.GPT</code> CUDA Training Loop (Tesla T4, B=4, T=512, 4L/4H/128D, buffer_size=1000)</div>
  <table>
    <thead>
      <tr><th>Data Pipeline Mode</th><th>Avg Step Time (ms)</th><th>Step Speedup</th><th>Data Fetch P50 (ms)</th><th>Data Fetch P99 (ms)</th><th>Tail Stall Red.</th><th>Final Loss</th></tr>
    </thead>
    <tbody>
      <tr><td><code>python</code> (original)</td><td>125.22</td><td>1.00&times;</td><td>3.303</td><td>444.283</td><td>1.0&times;</td><td>9.8051</td></tr>
      <tr class="highlight"><td><code>pattern-c-trainer</code> (<code>int32</code> pinned)</td><td>77.45</td><td>1.62&times; (&minus;38.1%)</td><td>0.216</td><td>0.619</td><td>717.7&times; lower</td><td>9.8051</td></tr>
    </tbody>
  </table>
</div>

<div class="figure-block">
  {mem_svg}
  <div class="fig-caption"><b>Figure 3. Shared Page Cache &amp; Private Heap Isolation (4-Rank CPU DDP).</b> Dropping PyArrow, Tiktoken, and RustBPE saves 604.3&nbsp;MB of unshared <code>RssAnon</code> across 4 workers; the standalone Rust data core consumes just 0.8&nbsp;MB private heap across all 4 ranks combined (0.2&nbsp;MB/rank).</div>
</div>

<h2>6. Trade-offs, Library Decoupling &amp; Threats to Validity</h2>
<h3>6.1 Safe Removal of pyarrow, tiktoken, and rustbpe</h3>
<p>Code auditing of <code>scripts/base_train.py</code> confirms that each library plays a distinct role across training lifecycle stages:</p>
<ul>
  <li><b><code>pyarrow</code> &amp; <code>rustbpe</code> (100% removable from trainer):</b> Used solely during dataset ingestion and offline tokenizer training. Once Stage&nbsp;1 outputs <code>.tok.bin/.tok.idx</code>, GPU trainers never read Parquet or build BPE vocabularies.</li>
  <li><b><code>tiktoken</code> (conditional on inline eval):</b> Neither the training loop nor validation bits-per-byte (<code>evaluate_bpb</code>) requires a tokenizer&mdash;only integer <code>vocab_size</code> and a pre-saved 1D <code>token_bytes</code> tensor. Only inline text generation (<code>--sample-every</code>) or prompt-based benchmark tasks (<code>--core-metric-every</code>) need encode/decode support, which production clusters either decouple into standalone checkpoint-eval jobs or lazy-import exclusively on <code>rank&nbsp;0</code>.</li>
</ul>

<h3>6.2 Storage Expansion vs. Flexibility</h3>
<p>Pre-tokenized <code>u16</code> streams trade compressed Parquet storage for zero-decompression <code>mmap</code> access (3.08&nbsp;MB synthetic zstd Parquet &rarr; 30.04&nbsp;MB raw tokens; ~1.5&ndash;2.5&times; on diverse natural web crawls). Replacing the tokenizer requires re-running Stage&nbsp;1 (at ~2.5M&nbsp;tok/s per 2&nbsp;vCPUs, scaling linearly across CPU nodes), whereas sequence length <code>T</code>, batch size <code>B</code>, DDP world size, and epoch shuffle seeds remain dynamically configurable at zero Stage&nbsp;1 cost.</p>

<h3>6.3 Threats to Validity</h3>
<p>Our 4-rank concurrent experiment simulates multi-rank host/PCIe contention across four OS processes sharing one Tesla&nbsp;T4 rather than four dedicated H100s connected via NVLink/NCCL. While absolute wall times scale with node CPU core count and NVMe vs. RAM page cache, the mechanisms validated&mdash;elimination of Python GIL/heap duplication, kernel page-cache sharing measured by <code>PSS</code>, removal of live BPE/zstd P99 stalls, and 4&times; lower PCIe HtoD payload&mdash;directly transfer to multi-GPU server nodes.</p>

<h2>7. Conclusion</h2>
<p>Porting only Python hot loops into in-process Rust FFI fails to cure multi-GPU pretraining bottlenecks when Parquet decompression, live BPE tokenization, and data-library memory bloat remain coupled to trainer ranks. Decoupling tokenization once offline into <code>.tok.bin/.tok.idx</code> shards and feeding GPUs via shared read-only Rust <code>mmap</code>, <i>O</i>(1)-RAM Feistel sharding, and double-buffered <code>int32</code> pinned memory delivers 82.95&times; feeder throughput, cuts 4-rank P99 tail stalls by 120.3&times;, eliminates 604&nbsp;MB of private worker heap, and speeds end-to-end Tesla&nbsp;T4 <code>GPT</code> steps by 38.1% while guaranteeing 0.0 gradient divergence against the Python Oracle.</p>

<h2>References</h2>
<ol class="ref-list">
  <li>Anthropic Engineering, <i>Migrating Our API to Rust: Lessons in Performance, Checkpointing, and Golden Oracle Verification</i>, Nov. 25, 2026.</li>
  <li>A. Karpathy, <code>karpathy/nanochat</code>, GitHub repository, 2025&ndash;2026 (<code>nanochat/dataloader.py</code>, <code>nanochat/gpt.py</code>, <code>scripts/base_train.py</code>).</li>
  <li>Repository artifacts: <code>rust_dataloader/src/pretok.rs</code>, <code>nanochat/fast_dataloader.py</code>, <code>tests/test_pretok_pipeline.py</code>, <code>bench/bench_multirank_pattern_c.py</code>.</li>
</ol>

</div>
</body>
</html>
"""


# =============================================================================
# 2. STUDENT HANDBOOK HTML (Illustrated Single-Column Learning Guide)
# =============================================================================

def svg_student_packing_toy() -> str:
    return """
<svg viewBox="0 0 760 215" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <rect x="4" y="4" width="752" height="207" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="18" y="25" font-size="11.5" font-weight="700" fill="#0f172a">Worked Example: Packing 4 Documents into Row Length T+1 = 9 (Model Input T = 8)</text>

  <!-- Buffer docs -->
  <text x="18" y="48" font-size="9.5" font-weight="700" fill="#334155">1. Tokenized Document Buffer (each starts with &lt;BOS&gt;):</text>
  <rect x="18" y="56" width="142" height="26" rx="4" fill="#dbeafe" stroke="#3b82f6"/>
  <text x="89" y="73" text-anchor="middle" font-size="9" font-weight="600" fill="#1e3a8a">Doc A (len=5): [BOS,12,8,9,4]</text>

  <rect x="170" y="56" width="112" height="26" rx="4" fill="#dcfce7" stroke="#16a34a"/>
  <text x="226" y="73" text-anchor="middle" font-size="9" font-weight="600" fill="#14532d">Doc B (len=3): [BOS,7,2]</text>

  <rect x="292" y="56" width="160" height="26" rx="4" fill="#fef3c7" stroke="#d97706"/>
  <text x="372" y="73" text-anchor="middle" font-size="9" font-weight="600" fill="#78350f">Doc C (len=6): [BOS,1,5,3,8,6]</text>

  <rect x="462" y="56" width="140" height="26" rx="4" fill="#f3e8ff" stroke="#9333ea"/>
  <text x="532" y="73" text-anchor="middle" font-size="9" font-weight="600" fill="#581c87">Doc D (len=4): [BOS,11,15,2]</text>

  <!-- Packing decision steps -->
  <text x="18" y="106" font-size="9.5" font-weight="700" fill="#334155">2. Best-Fit Row Assembly (Target capacity = 9 tokens):</text>
  <rect x="18" y="114" width="724" height="32" rx="4" fill="#ffffff" stroke="#94a3b8"/>
  <!-- 6 tokens filled by Doc C (largest <= 9) -->
  <rect x="20" y="116" width="468" height="28" rx="3" fill="#fef3c7" stroke="#d97706"/>
  <text x="254" y="134" text-anchor="middle" font-size="9.5" font-weight="700" fill="#78350f">Step 1: Largest doc &le; 9 is Doc C (len=6) &rarr; remaining = 3</text>
  <!-- 3 tokens filled by Doc B (exact fit = 3) -->
  <rect x="490" y="116" width="250" height="28" rx="3" fill="#dcfce7" stroke="#16a34a"/>
  <text x="615" y="134" text-anchor="middle" font-size="9.5" font-weight="700" fill="#14532d">Step 2: Exact fit for remaining=3 is Doc B (100% full!)</text>

  <!-- Inputs vs Targets slice -->
  <text x="18" y="168" font-size="9.5" font-weight="700" fill="#334155">3. Why row length is T+1 = 9: Shifted Next-Token Prediction Pair</text>
  <rect x="18" y="176" width="352" height="24" rx="4" fill="#e0f2fe" stroke="#0284c7"/>
  <text x="194" y="192" text-anchor="middle" font-size="9" font-weight="700" fill="#0c4a6e">inputs = row[:, :-1] (len 8): [BOS, 1, 5, 3, 8, 6, BOS, 7]</text>
  <rect x="382" y="176" width="360" height="24" rx="4" fill="#fae8ff" stroke="#a21caf"/>
  <text x="562" y="192" text-anchor="middle" font-size="9" font-weight="700" fill="#701a75">targets = row[:, 1:] (len 8): [1, 5, 3, 8, 6, BOS, 7, 2]</text>
</svg>
"""


def svg_student_binary_and_mmap() -> str:
    return """
<svg viewBox="0 0 760 225" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <!-- Top half: Binary shard layout -->
  <rect x="4" y="4" width="752" height="100" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="16" y="23" font-size="11" font-weight="700" fill="#0f172a">Stage 1 Binary Formats (.tok.idx + .tok.bin) for O(1) Random Document Lookup</text>

  <rect x="16" y="33" width="210" height="28" rx="4" fill="#e0e7ff" stroke="#4f46e5"/>
  <text x="121" y="46" text-anchor="middle" font-size="9" font-weight="700" fill="#312e81">.tok.idx Header (32 B)</text>
  <text x="121" y="56" text-anchor="middle" font-size="7.8" fill="#3730a3">NCTOKIDX | ver | num_rgs | docs | toks</text>

  <rect x="232" y="33" width="512" height="28" rx="4" fill="#eef2ff" stroke="#6366f1"/>
  <text x="488" y="46" text-anchor="middle" font-size="9" font-weight="700" fill="#312e81">u64 Offsets Array [0, end_0, end_1, ..., end_N] (8 bytes per doc)</text>
  <text x="488" y="56" text-anchor="middle" font-size="7.8" fill="#4338ca">Doc i location = offsets[i] .. offsets[i+1]  (zero scanning needed!)</text>

  <rect x="16" y="68" width="210" height="28" rx="4" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="121" y="81" text-anchor="middle" font-size="9" font-weight="700" fill="#134e4a">.tok.bin Header (32 B)</text>
  <text x="121" y="91" text-anchor="middle" font-size="7.8" fill="#115e59">NCTOKBIN | ver | dtype=2B | bos | vocab</text>

  <rect x="232" y="68" width="512" height="28" rx="4" fill="#f0fdfa" stroke="#14b8a6"/>
  <text x="488" y="81" text-anchor="middle" font-size="9" font-weight="700" fill="#134e4a">Flat Contiguous Token Stream (u16 = 2 bytes/token for vocab &le; 65,536)</text>
  <text x="488" y="91" text-anchor="middle" font-size="7.8" fill="#0f766e">[BOS, t1, t2, ...] [BOS, t1, ...] &mdash; directly mmapped by all GPUs</text>

  <!-- Bottom half: Shared page cache across 4 GPUs vs Python -->
  <rect x="4" y="114" width="368" height="106" rx="8" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="188" y="133" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b">Python: 4 Separate Heaps (Duplicated RAM)</text>
  <rect x="18" y="143" width="78" height="36" rx="4" fill="#ffffff" stroke="#ef4444"/>
  <text x="57" y="159" text-anchor="middle" font-size="8.5" font-weight="700" fill="#7f1d1d">Rank 0 Heap</text>
  <text x="57" y="171" text-anchor="middle" font-size="7.8" fill="#991b1b">~435 MB anon</text>
  <rect x="104" y="143" width="78" height="36" rx="4" fill="#ffffff" stroke="#ef4444"/>
  <text x="143" y="159" text-anchor="middle" font-size="8.5" font-weight="700" fill="#7f1d1d">Rank 1 Heap</text>
  <text x="143" y="171" text-anchor="middle" font-size="7.8" fill="#991b1b">~435 MB anon</text>
  <rect x="190" y="143" width="78" height="36" rx="4" fill="#ffffff" stroke="#ef4444"/>
  <text x="229" y="159" text-anchor="middle" font-size="8.5" font-weight="700" fill="#7f1d1d">Rank 2 Heap</text>
  <text x="229" y="171" text-anchor="middle" font-size="7.8" fill="#991b1b">~435 MB anon</text>
  <rect x="276" y="143" width="78" height="36" rx="4" fill="#ffffff" stroke="#ef4444"/>
  <text x="315" y="159" text-anchor="middle" font-size="8.5" font-weight="700" fill="#7f1d1d">Rank 3 Heap</text>
  <text x="315" y="171" text-anchor="middle" font-size="7.8" fill="#991b1b">~435 MB anon</text>
  <text x="188" y="203" text-anchor="middle" font-size="9" font-weight="700" fill="#991b1b">Total Sum RssAnon: 1,740.3 MB (unshareable!)</text>

  <rect x="386" y="114" width="370" height="106" rx="8" fill="#f0fdfa" stroke="#2dd4bf"/>
  <text x="571" y="133" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">Pattern C: 1 Shared Kernel Page Cache</text>
  <rect x="400" y="142" width="342" height="28" rx="4" fill="#0f766e"/>
  <text x="571" y="159" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">Linux OS Read-Only Page Cache (PSS splits cost 4 ways!)</text>
  <rect x="400" y="176" width="78" height="24" rx="4" fill="#ffffff" stroke="#0d9488"/>
  <text x="439" y="191" text-anchor="middle" font-size="8.5" font-weight="600" fill="#134e4a">Rank 0 GPU</text>
  <rect x="488" y="176" width="78" height="24" rx="4" fill="#ffffff" stroke="#0d9488"/>
  <text x="527" y="191" text-anchor="middle" font-size="8.5" font-weight="600" fill="#134e4a">Rank 1 GPU</text>
  <rect x="576" y="176" width="78" height="24" rx="4" fill="#ffffff" stroke="#0d9488"/>
  <text x="615" y="191" text-anchor="middle" font-size="8.5" font-weight="600" fill="#134e4a">Rank 2 GPU</text>
  <rect x="664" y="176" width="78" height="24" rx="4" fill="#ffffff" stroke="#0d9488"/>
  <text x="703" y="191" text-anchor="middle" font-size="8.5" font-weight="600" fill="#134e4a">Rank 3 GPU</text>
  <text x="571" y="213" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">Data Core Heap (Standalone): only 0.2 MB per rank!</text>
</svg>
"""


def svg_student_double_buffer_and_int32() -> str:
    return """
<svg viewBox="0 0 760 190" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <rect x="4" y="4" width="370" height="182" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="189" y="24" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Double-Buffered Pin Memory + CUDA Event Sync</text>

  <rect x="20" y="38" width="155" height="58" rx="6" fill="#dbeafe" stroke="#2563eb"/>
  <text x="97" y="56" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">Host Slot 0 (Pinned)</text>
  <text x="97" y="70" text-anchor="middle" font-size="8.2" fill="#1e40af">Step t: Rust writes batch</text>
  <text x="97" y="83" text-anchor="middle" font-size="8.2" fill="#1e40af">Wait event[0] before reuse</text>

  <rect x="200" y="38" width="155" height="58" rx="6" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="277" y="56" text-anchor="middle" font-size="9.5" font-weight="700" fill="#134e4a">Host Slot 1 (Pinned)</text>
  <text x="277" y="70" text-anchor="middle" font-size="8.2" fill="#0f766e">Step t: PCIe DMA to GPU</text>
  <text x="277" y="83" text-anchor="middle" font-size="8.2" fill="#0f766e">Records event[1] after copy</text>

  <rect x="44" y="114" width="290" height="56" rx="6" fill="#0f172a"/>
  <text x="189" y="135" text-anchor="middle" font-size="9.5" font-weight="700" fill="#38bdf8">GPU Persistent Contiguous Buffers</text>
  <text x="189" y="150" text-anchor="middle" font-size="8.5" fill="#e2e8f0">_gpu_inputs (int32) &amp; _gpu_targets (int64)</text>
  <text x="189" y="162" text-anchor="middle" font-size="8" fill="#94a3b8">No overwrite race + safe .view(-1) in gpt.py!</text>

  <!-- Right half: 4x PCIe reduction -->
  <rect x="386" y="4" width="370" height="182" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="571" y="24" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Why int32 [B, T+1] Cuts PCIe Traffic by 4x</text>

  <text x="402" y="50" font-size="9" font-weight="700" fill="#991b1b">Original nanochat: int64 [2, B, T] = 16 bytes/token</text>
  <rect x="402" y="58" width="160" height="24" rx="3" fill="#fee2e2" stroke="#dc2626"/>
  <text x="482" y="74" text-anchor="middle" font-size="8.5" font-weight="600" fill="#991b1b">inputs (int64 = 8B)</text>
  <rect x="568" y="58" width="160" height="24" rx="3" fill="#fecaca" stroke="#dc2626"/>
  <text x="648" y="74" text-anchor="middle" font-size="8.5" font-weight="600" fill="#991b1b">targets duplicate (8B)</text>

  <text x="402" y="108" font-size="9" font-weight="700" fill="#0f766e">Pattern C: int32 [B, T+1] &approx; 4 bytes/token (4.0x smaller)</text>
  <rect x="402" y="116" width="84" height="24" rx="3" fill="#0d9488"/>
  <text x="444" y="132" text-anchor="middle" font-size="8.5" font-weight="700" fill="#ffffff">1 copy (4B)</text>
  <text x="496" y="132" font-size="8.5" fill="#1e293b">&rarr; Slice on GPU &amp; cast targets to int64</text>

  <rect x="402" y="150" width="336" height="26" rx="4" fill="#fef3c7" stroke="#f59e0b"/>
  <text x="570" y="166" text-anchor="middle" font-size="8.5" font-weight="700" fill="#78350f">Verified on Tesla T4: Loss diff = 0.0 | Gradient diff = 0.0</text>
</svg>
"""


def svg_nccl_straggler() -> str:
    return """
<svg viewBox="0 0 760 148" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <rect x="4" y="4" width="752" height="140" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="18" y="23" font-size="11" font-weight="700" fill="#0f172a">Why 1 Slow Python Dataloader Rank Stalls an Entire 8-GPU DDP Cluster (NCCL Barrier)</text>

  <!-- Ranks 0..7 -->
  <text x="18" y="47" font-size="8.8" font-weight="600" fill="#334155">GPU 0</text>
  <rect x="64" y="36" width="90" height="14" rx="2" fill="#0ea5e9"/>
  <rect x="156" y="36" width="380" height="14" rx="2" fill="#e2e8f0" stroke="#cbd5e1" stroke-dasharray="3,2"/>
  <text x="346" y="46" text-anchor="middle" font-size="8" fill="#64748b">Idle waiting for Rank 5...</text>

  <text x="18" y="65" font-size="8.8" font-weight="600" fill="#334155">GPU 1..4</text>
  <rect x="64" y="54" width="96" height="14" rx="2" fill="#0ea5e9"/>
  <rect x="162" y="54" width="374" height="14" rx="2" fill="#e2e8f0" stroke="#cbd5e1" stroke-dasharray="3,2"/>
  <text x="349" y="64" text-anchor="middle" font-size="8" fill="#64748b">Idle waiting at NCCL AllReduce...</text>

  <text x="18" y="83" font-size="8.8" font-weight="700" fill="#991b1b">GPU 5 (Lag)</text>
  <rect x="64" y="72" width="368" height="14" rx="2" fill="#dc2626"/>
  <text x="248" y="82" text-anchor="middle" font-size="8" font-weight="700" fill="#ffffff">Parquet zstd + live BPE stall (392.1 ms P99!)</text>
  <rect x="434" y="72" width="102" height="14" rx="2" fill="#0ea5e9"/>

  <text x="18" y="101" font-size="8.8" font-weight="600" fill="#334155">GPU 6..7</text>
  <rect x="64" y="90" width="92" height="14" rx="2" fill="#0ea5e9"/>
  <rect x="158" y="90" width="378" height="14" rx="2" fill="#e2e8f0" stroke="#cbd5e1" stroke-dasharray="3,2"/>
  <text x="347" y="100" text-anchor="middle" font-size="8" fill="#64748b">Compute done, waiting at barrier...</text>

  <!-- Barrier Wall -->
  <rect x="542" y="34" width="14" height="72" rx="2" fill="#0f172a"/>
  <text x="564" y="63" font-size="9" font-weight="700" fill="#0f172a">NCCL AllReduce Barrier</text>
  <text x="564" y="77" font-size="8.3" fill="#475569">Everyone blocks until the</text>
  <text x="564" y="89" font-size="8.3" fill="#991b1b" font-weight="600">slowest rank finishes step!</text>

  <rect x="18" y="114" width="724" height="22" rx="4" fill="#ccfbf1" stroke="#0d9488"/>
  <text x="380" y="129" text-anchor="middle" font-size="8.8" font-weight="700" fill="#134e4a">Pattern C drops Worst-Rank P99 from 392.1 ms &rarr; 3.26 ms (120&times; faster), eliminating cluster-wide barrier stalls!</text>
</svg>
"""


def build_student_guide_html() -> str:
    nccl_svg = svg_nccl_straggler()
    arch_svg = svg_architecture_comparison()
    toy_svg = svg_student_packing_toy()
    mmap_svg = svg_student_binary_and_mmap()
    dma_svg = svg_student_double_buffer_and_int32()
    lat_svg = svg_latency_and_step_chart()
    mem_svg = svg_memory_footprint_chart()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Student Study Guide: Inside Fast Multi-GPU LLM Pretraining Data Pipelines with Rust</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 16mm 17mm 16mm;
    @bottom-center {{
      content: "Rust Multi-GPU Pretraining Data Pipeline — Student Handbook | Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 10pt;
    line-height: 1.5;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .hero-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
    color: #ffffff;
    padding: 18pt 20pt;
    border-radius: 10px;
    margin-bottom: 14pt;
  }}
  .hero-tag {{
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #99f6e4;
    font-weight: 700;
    margin-bottom: 4pt;
  }}
  .hero-banner h1 {{
    font-size: 19pt;
    line-height: 1.2;
    margin: 0 0 6pt 0;
    color: #ffffff;
  }}
  .hero-sub {{
    font-size: 9.8pt;
    color: #e2e8f0;
    margin: 0;
  }}
  h2.chapter {{
    font-size: 13pt;
    color: #0f172a;
    border-left: 5px solid #0d9488;
    padding: 3pt 0 3pt 9pt;
    background: #f0fdfa;
    margin: 14pt 0 7pt 0;
    border-radius: 0 5px 5px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #0f766e;
    margin: 9pt 0 4pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 7pt 0; }}
  ul, ol {{ margin: 3pt 0 8pt 18pt; padding: 0; }}
  li {{ margin-bottom: 3.5pt; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 1pt 3.5pt;
    border-radius: 3px;
    color: #0f172a;
  }}
  .callout {{
    border-radius: 7px;
    padding: 9pt 12pt;
    margin: 8pt 0;
    break-inside: avoid;
    font-size: 9.4pt;
  }}
  .callout-title {{
    font-weight: 700;
    font-size: 9.6pt;
    margin-bottom: 3pt;
  }}
  .c-analogy {{ background: #ecfdf5; border-left: 4px solid #10b981; color: #064e3b; }}
  .c-key {{ background: #eff6ff; border-left: 4px solid #3b82f6; color: #1e3a8a; }}
  .c-bug {{ background: #fffbeb; border-left: 4px solid #f59e0b; color: #78350f; }}
  .c-qa {{ background: #faf5ff; border-left: 4px solid #8b5cf6; color: #4c1d95; }}

  .diagram-card {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8pt;
    background: #ffffff;
    margin: 9pt 0;
    break-inside: avoid;
  }}
  .diagram-cap {{
    font-size: 8.6pt;
    color: #475569;
    margin-top: 4pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    margin: 7pt 0 10pt 0;
    break-inside: avoid;
  }}
  th, td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 4.5pt 6pt;
    text-align: left;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
  }}
  td.num, th.num {{ text-align: right; }}
  tr.win {{ background: #f0fdfa; font-weight: 700; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
    margin: 7pt 0;
    break-inside: avoid;
  }}
  .card {{
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 8pt 10pt;
    background: #f8fafc;
    font-size: 9.2pt;
  }}
  .card h4 {{
    margin: 0 0 4pt 0;
    font-size: 9.8pt;
    color: #0f172a;
  }}
  .quiz-box {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 10pt 12pt;
    background: #f8fafc;
    break-inside: avoid;
    margin: 8pt 0;
  }}
  .answers {{
    font-size: 8.8pt;
    color: #334155;
    background: #f1f5f9;
    padding: 7pt 10pt;
    border-radius: 6px;
    margin-top: 6pt;
  }}
</style>
</head>
<body>

<div class="hero-banner">
  <div class="hero-tag">Illustrated Systems Handbook &bull; CS / ML Engineering Edition</div>
  <h1>Inside Fast Multi-GPU LLM Pretraining Data Pipelines with Rust</h1>
  <p class="hero-sub">A step-by-step student guide from slow Python Parquet readers to shared memory-mapped Rust binary shards, CUDA pinned DMA, and Golden Oracle testing &mdash; grounded in real Google Colab Tesla&nbsp;T4 experiments on <code>karpathy/nanochat</code>.</p>
</div>

<div class="callout c-key">
  <div class="callout-title">What You Will Learn in This Guide</div>
  <ul>
    <li>Why an expensive GPU (or 8 GPUs in DDP) can stall waiting on a single slow Python CPU worker.</li>
    <li>How LLM pretraining turns raw Parquet text files into 100%-full sequences via BPE tokenization and BOS-aligned Best-Fit Packing.</li>
    <li>Why putting Rust only behind Python FFI solves only half the problem&mdash;and why a <code>/dev/shm</code> daemon design failed architectural review.</li>
    <li>Four practical OS &amp; GPU systems tricks (shared <code>mmap</code>, O(1)-RAM Feistel shuffle, double-buffered pinned DMA, and <code>int32</code> transfer) plus how we caught a real stride bug on Tesla&nbsp;T4.</li>
  </ul>
</div>

<h2 class="chapter">Chapter 1: Why Would a Fast GPU Wait for Python?</h2>
<p>Imagine training an LLM across 8 GPUs using PyTorch Distributed Data Parallel (DDP). Each GPU finishes its forward and backward matrix multiplications quickly&mdash;and then <strong>all 8 GPUs must stop and wait at a shared barrier (NCCL AllReduce)</strong> so they can average gradients before taking the next optimizer step.</p>

<div class="callout c-analogy">
  <div class="callout-title">Analogy: 8 Michelin Chefs vs. 8 Sous-Chefs Unzipping Recipes</div>
  Suppose you hire 8 ultra-fast Michelin chefs (your GPUs), and assign each chef a sous-chef (a Python dataloader process) who reads compressed zip files off disk, translates ingredients word-by-word (BPE tokenization), and cuts them into identical-sized trays (Best-Fit Packing). Even if 7 chefs finish cooking early, dinner cannot leave the kitchen until <em>Sous-Chef #5 stops pausing to unzip a new folder</em>. In our Colab experiment, Python's worst-rank 99th-percentile stall hit <strong>392.1&nbsp;ms</strong> (and <strong>444.3&nbsp;ms</strong> during real training)!
</div>

<p>Because Python runs one Global Interpreter Lock (GIL) per process and allocates millions of heap objects (each token inside a Python <code>list[int]</code> consumes ~28 bytes as a boxed <code>PyLongObject</code> vs. 2&ndash;4 bytes in Rust), doing heavy I/O and tokenization inside every trainer process wastes hundreds of megabytes of private RAM and spikes tail latency right at DDP synchronization points.</p>

<div class="diagram-card">
  {nccl_svg}
  <div class="diagram-cap"><b>Figure 1.1: The Straggler Problem in DDP Training.</b> Because GPUs synchronize gradients every step, cluster speed follows the worst-rank P99 latency across ranks&mdash;not the fastest rank.</div>
</div>

<h2 class="chapter">Chapter 2: How LLM Pretraining Data Packing Works</h2>
<p>Before feeding text into a Transformer (like <code>nanochat.gpt.GPT</code>), raw datasets pass through four conceptual stages:</p>
<ol>
  <li><b>Parquet Streaming:</b> Training text is stored compressed (zstd) on disk inside Apache Parquet row groups.</li>
  <li><b>BPE Tokenization + BOS Prepend:</b> Every document is broken into subword integer IDs (e.g., GPT-2 vocab <code>0..50256</code>) and prefixed with a Beginning-Of-Sequence (<code>BOS</code>) token so the model clearly sees document boundaries.</li>
  <li><b>Deterministic Shuffling:</b> Documents are reordered pseudo-randomly per epoch to avoid topical bias.</li>
  <li><b>BOS-Aligned Best-Fit Packing:</b> Instead of wasting compute on <code>&lt;PAD&gt;</code> tokens, multiple documents are packed tightly into fixed rows of length <code>T + 1</code>. For any remaining space in a row, the loader scans a buffer (e.g., 1,000 docs) to pick the <strong>largest document that fits completely</strong>. If none fit, it crops the shortest document to fill the gap&mdash;achieving 100% token utilization.</li>
</ol>

<div class="diagram-card">
  {toy_svg}
  <div class="diagram-cap"><b>Figure 2.1: Hand-Traceable Example (<code>T = 8, row_capacity = 9</code>).</b> Packing picks Doc&nbsp;C (6) then exact-fitting Doc&nbsp;B (3). Slicing <code>row[:, :-1]</code> vs <code>row[:, 1:]</code> creates aligned input-target pairs so the model learns to predict every next token.</div>
</div>

<h2 class="chapter">Chapter 3: The Architecture Journey (Phase 1 &rarr; Pattern C)</h2>
<p>Inspired by Anthropic's Nov&nbsp;2026 report on migrating Python services to Rust, we tested three architectures side-by-side rather than guessing:</p>

<div class="diagram-card">
  {arch_svg}
  <div class="diagram-cap"><b>Figure 3.1: From Python to Live Rust FFI to Pattern C.</b> Compare Row&nbsp;A (everything repeated live inside Python), Row&nbsp;B (Phase&nbsp;1 live Rust behind <code>ctypes</code>), and Row&nbsp;C (two-stage decoupled pipeline).</div>
</div>

<div class="grid-2">
  <div class="card">
    <h4>Lesson from Phase 1: Why Live Rust FFI Was Not Enough</h4>
    <p>In Phase&nbsp;1 (<code>rust-live-cdylib</code>), Rust already read Parquet, ran Rayon BPE, and packed batches in <code>O(log N)</code> via a <code>BTreeMap</code>. Loop speed doubled (<strong>2.07&times;</strong> on CPU), yet Peak RSS barely moved (<strong>722&nbsp;MB vs 736&nbsp;MB</strong>) and CUDA P99 latency was still <strong>95.7&nbsp;ms</strong>! Why? PyTorch + PyArrow + Tiktoken stayed loaded in Python (~574&nbsp;MB), and every rank still paused intermittently to decompress &amp; tokenize live text.</p>
  </div>
  <div class="card">
    <h4>Why We Rejected a <code>/dev/shm</code> Daemon Design</h4>
    <p>Could a separate background Rust daemon write batches into <code>/dev/shm</code> shared RAM and notify Python over pipes? Design review killed that idea: (1) <code>/dev/shm</code> is pageable <code>tmpfs</code> (not CUDA pinned memory), forcing extra copies; (2) without cross-process GPU events, the daemon could overwrite a batch mid-DMA; (3) Docker limits <code>/dev/shm</code> to 64&nbsp;MB by default; and (4) killed workers leak stale segments.</p>
  </div>
</div>

<h2 class="chapter">Chapter 4: Four Systems Tricks Inside Pattern C</h2>
<p><b>Pattern C</b> solves all of those problems with a clean split: tokenize Parquet <strong>once offline</strong> (<code>pretokenize</code>), then run a tiny in-process Rust library inside each GPU trainer that uses four classic systems engineering techniques:</p>

<div class="diagram-card">
  {mmap_svg}
  <div class="diagram-cap"><b>Figure 4.1: Binary Shards + OS Page-Cache Sharing.</b> Stage&nbsp;1 creates <code>.tok.bin</code> (2-byte <code>u16</code> tokens) + <code>.tok.idx</code> (exact <code>u64</code> doc offsets). All 4 GPUs map them read-only so Linux shares one physical copy in RAM!</div>
</div>

<h3>Trick 1: Understanding Peak RSS vs. RssAnon vs. PSS on Linux</h3>
<p>Many students look only at "RSS" (Resident Set Size) in <code>htop</code> and get misled in multi-GPU training! Linux splits memory cleanly inside <code>/proc/&lt;pid&gt;/status</code> and <code>/proc/&lt;pid&gt;/smaps_rollup</code>:</p>
<ul>
  <li><b><code>RssAnon</code> (Anonymous / Private Heap):</b> Memory allocated by a process itself (Python objects, C++ Arrow arrays). <strong>Cannot be shared</strong>&mdash;4 GPUs pay this cost 4&times;!</li>
  <li><b><code>RssFile</code> (File-Backed Mappings):</b> Memory-mapped files and shared libraries. When read-only, Linux lets all processes share the exact same physical RAM frames.</li>
  <li><b><code>PSS</code> (Proportional Set Size):</b> The fair share! If 4 GPUs share a 100&nbsp;MB <code>mmap</code> shard, each rank's <code>PSS</code> counts only 25&nbsp;MB, whereas private heap counts 100%.</li>
</ul>

<h3>Trick 2: O(1)-RAM Feistel Permutation for Disjoint Multi-GPU Sharding</h3>
<p>Suppose your corpus has 100 million documents and you want to shuffle them differently on Epoch&nbsp;1, Epoch&nbsp;2, etc., while guaranteeing <b>no two GPUs ever train on the same document</b>. Building a shuffled array of 100M <code>u64</code> indices costs 800&nbsp;MB per rank!</p>
<p>Instead, <code>FeistelPerm</code> uses a 4-round cycle-walking <b>Feistel network</b> (like a miniature block cipher). Rank <code>r</code> asks: "What is document <code>perm(k * world_size + r)</code>?" Because a Feistel cipher is a mathematical <em>bijection</em> (1-to-1 reversible mapping), every global slot maps to a unique document in just <strong>~64 bytes of state</strong>&mdash;zero index array needed!</p>

<div class="diagram-card">
  {dma_svg}
  <div class="diagram-cap"><b>Figure 4.2: Overlapping CPU Packing &amp; PCIe DMA safely (Left) while Cutting PCIe Bandwidth 4&times; (Right).</b></div>
</div>

<h3>Trick 3 &amp; Trick 4: Pinned Double-Buffering + Single <code>int32</code> HtoD</h3>
<ul>
  <li><b>Double-Buffered <code>pin_memory</code> + <code>CUDA Event</code>:</b> While the GPU reads Host Slot&nbsp;1 over PCIe DMA (<code>non_blocking=True</code>), Rust prepares the next batch into Host Slot&nbsp;0. Before overwriting any slot, Python checks <code>_slot_events[s].synchronize()</code> so DMA never races.</li>
  <li><b>4&times; Smaller PCIe Transfer:</b> PyTorch's <code>nn.Embedding</code> accepts <code>int32</code> natively! Sending 1 combined <code>int32 [B, T+1]</code> buffer (4 bytes/token) instead of separate <code>int64 [2, B, T]</code> inputs + targets (16 bytes/token) cuts host-to-GPU bytes by ~4&times;.</li>
</ul>

<h2 class="chapter">Chapter 5: Golden Oracle Verification &amp; A Real Bug We Caught</h2>
<p>How can you prove a complete systems rewrite in Rust produces the <em>exact same math</em> as the original Python code? Anthropic recommends <strong>Golden Oracle Testing</strong>: keep the old Python dataloader running in CI as the "Oracle" (ground truth), feed both loaders the same unshuffled dataset, and assert <strong>0 token mismatches</strong> across every element.</p>

<div class="callout c-bug">
  <div class="callout-title">Real Bug Case Study Caught on Colab Tesla T4!</div>
  Even after passing 4 out of 5 tests, Test #5 (<code>test_cuda_int32_vs_int64_gpt_parity</code>) crashed inside <code>nanochat/gpt.py:520</code> on <code>int64</code> mode with:<br/>
  <code>RuntimeError: view size is not compatible with input tensor's size and stride</code><br/>
  <b>Why did that happen?</b> In <code>fast_dataloader.py</code>, we sliced <code>inputs = self._gpu_row[:, :-1]</code> and <code>targets = self._gpu_row[:, 1:]</code>. Slicing columns out of a <code>[B, T+1]</code> tensor skips 1 element at the end of every row&mdash;creating a <strong>non-contiguous strided tensor</strong>! In <code>int32</code> mode, calling <code>.long()</code> quietly allocated a fresh contiguous copy, hiding the bug. In <code>int64</code> mode, no copy occurred, so PyTorch's <code>targets.view(-1)</code> inside cross-entropy crashed!<br/>
  <b>The Fix:</b> Pre-allocate persistent contiguous GPU tensors <code>_gpu_inputs</code> and <code>_gpu_targets</code> and copy slices into them cleanly&mdash;giving zero per-step GPU allocator churn and <strong>0.0 loss &amp; gradient diff</strong>!
</div>

<h2 class="chapter">Chapter 6: Real Colab T4 Benchmark Results &amp; Trade-Offs</h2>
<p>Tests ran on Google Colab (Tesla&nbsp;T4 15.4&nbsp;GB VRAM, 2 vCPU, 12&nbsp;GiB RAM) using 4 Parquet test shards (16,384 docs, 15.68M tokens). Stage&nbsp;1 <code>pretokenize</code> converted 3.08&nbsp;MB Parquet into 30.04&nbsp;MB binary shards in <b>6.30&nbsp;s</b> (<b>2.49M tokens/sec</b>).</p>

<table>
  <thead>
    <tr><th>Scenario (B=8, T=512, 200 batches)</th><th>Mode</th><th class="num">Wall (s)</th><th class="num">Throughput (tok/s)</th><th class="num">P99 / Worst-Rank P99</th><th class="num">Node CPU (s)</th><th class="num">Sum RssAnon / PSS</th></tr>
  </thead>
  <tbody>
    <tr><td>Single-Rank (CUDA)</td><td><code>python</code></td><td class="num">2.705</td><td class="num">302,798</td><td class="num">77.514 ms</td><td class="num">7.175</td><td class="num">442.0 / 773.6 MB</td></tr>
    <tr><td>Single-Rank (CUDA)</td><td><code>rust-live-cdylib</code></td><td class="num">2.732</td><td class="num">299,800</td><td class="num">95.666 ms</td><td class="num">5.753</td><td class="num">370.2 / 700.3 MB</td></tr>
    <tr class="win"><td>Single-Rank (CUDA)</td><td><code>pattern-c-trainer</code></td><td class="num">0.033</td><td class="num">25,116,307 (82.95&times;)</td><td class="num">0.233 ms</td><td class="num">2.547</td><td class="num">313.3 / 625.3 MB</td></tr>
    <tr><td>4-Rank DDP (CUDA)</td><td><code>python</code></td><td class="num">12.072</td><td class="num">271,436</td><td class="num">392.142 ms</td><td class="num">36.123</td><td class="num">1789.3 / 2365.8 MB</td></tr>
    <tr class="win"><td>4-Rank DDP (CUDA)</td><td><code>pattern-c-trainer</code></td><td class="num">0.130</td><td class="num">25,137,509 (92.6&times;)</td><td class="num">3.260 ms (120&times; better)</td><td class="num">13.907</td><td class="num">1253.2 / 1831.7 MB</td></tr>
    <tr class="win"><td>4-Rank DDP (CPU pure Rust)</td><td><code>pattern-c-standalone</code></td><td class="num">0.008</td><td class="num">427,111,575</td><td class="num">0.331 ms</td><td class="num">0.024</td><td class="num">0.8 / 49.5 MB</td></tr>
  </tbody>
</table>

<div class="diagram-card">
  {lat_svg}
  <div class="diagram-cap"><b>Figure 6.1: Tail-Latency Collapse (Left) &amp; Real 20-Step GPT Training Speedup on Tesla T4 (Right).</b></div>
</div>

<div class="diagram-card">
  {mem_svg}
  <div class="diagram-cap"><b>Figure 6.2: Why Dropping Data Libraries Saves ~604 MB Private Heap Across 4 DDP Ranks.</b></div>
</div>

<div class="callout c-qa">
  <div class="callout-title">Student FAQ: Is It Really Safe to Remove pyarrow, tiktoken, and rustbpe?</div>
  <ul>
    <li><b><code>pyarrow</code> &amp; <code>rustbpe</code>: Yes, 100% safe to exclude from GPU trainers!</b> PyArrow is only for reading Parquet files and RustBPE is only for training new tokenizers. Stage&nbsp;1 handles that once offline.</li>
    <li><b>What about <code>tiktoken</code>?</b> Checking <code>scripts/base_train.py</code> shows that the main training loop and <code>evaluate_bpb</code> validation only need integer token IDs, <code>vocab_size</code>, and a <code>token_bytes</code> table&mdash;no live tokenizer! Only optional inline prompt sampling (<code>--sample-every</code>) or text eval tasks need decode/encode, which real clusters either run offline from checkpoints or lazy-load only on <code>rank 0</code>.</li>
    <li><b>What is the catch (trade-off)?</b> (1) Storing raw <code>u16</code> binary shards uses more disk than zstd-compressed Parquet (though still affordable on modern NVMe clusters). (2) If you change your tokenizer vocabulary, you must re-run Stage&nbsp;1 <code>pretokenize</code>&mdash;whereas changing context length <code>T</code>, batch size <code>B</code>, or GPU count <code>world_size</code> needs zero re-tokenization!</li>
  </ul>
</div>

<h2 class="chapter">Chapter 7: Quick Glossary &amp; Self-Check Questions</h2>
<table>
  <thead>
    <tr><th style="width:24%;">Term</th><th>Plain-English Definition</th></tr>
  </thead>
  <tbody>
    <tr><td><b>DDP / NCCL</b></td><td>Distributed Data Parallel: runs multiple GPU processes that synchronize gradients every step via NCCL collectives.</td></tr>
    <tr><td><b>P99 Latency</b></td><td>99th-percentile time (slowest 1% of batches). Determines multi-GPU stall time more than average (P50) speed.</td></tr>
    <tr><td><b>BOS-Aligned Packing</b></td><td>Filling each training row to 100% capacity with documents starting with a Beginning-Of-Sequence token.</td></tr>
    <tr><td><b><code>mmap</code> (Memory Map)</b></td><td>Lets processes read a disk file via array indexing while the OS kernel caches pages and shares them read-only.</td></tr>
    <tr><td><b>RssAnon vs. PSS</b></td><td><code>RssAnon</code> is private unshared heap; <code>PSS</code> divides shared pages fairly across all processes using them.</td></tr>
    <tr><td><b>Feistel Permutation</b></td><td>A reversible block-cipher trick to shuffle <i>N</i> items across <i>W</i> ranks with zero conflicts using O(1) RAM.</td></tr>
    <tr><td><b>Pinned Memory</b></td><td>Host RAM locked against OS swapping so the GPU's DMA engine can copy tensors directly over PCIe.</td></tr>
    <tr><td><b><code>torch.cuda.Event</code></b></td><td>A lightweight GPU stream marker used to confirm an async PCIe copy finished before overwriting host memory.</td></tr>
    <tr><td><b>Strided / Contiguous</b></td><td>A contiguous tensor sits unbroken in memory; slicing columns skips gaps, breaking zero-copy <code>.view(-1)</code>.</td></tr>
    <tr><td><b><code>.tok.bin / .tok.idx</code></b></td><td>Immutable offline token stream (<code>u16</code>/<code>u32</code>) paired with a <code>u64</code> document offset table for <i>O</i>(1) slicing.</td></tr>
    <tr><td><b>PCIe HtoD DMA</b></td><td>Direct Memory Access copying batches from host RAM to GPU VRAM; <code>int32 [B, T+1]</code> cuts bandwidth 4&times;.</td></tr>
    <tr><td><b>Golden Oracle Test</b></td><td>Verifying a fast rewrite by asserting bit-for-bit identical outputs against the trusted original implementation.</td></tr>
  </tbody>
</table>

<div class="callout c-key">
  <div class="callout-title">Codebase Map: Where to Read Every Component in <code>nanochat/</code></div>
  <ul>
    <li><b>Stage 1 &amp; Stage 2 Rust Core:</b> <code>rust_dataloader/src/pretok.rs</code> (formats, <code>FeistelPerm</code>, <code>PretokDataLoader</code>, snapshots) + <code>src/bin/pretokenize.rs</code>.</li>
    <li><b>Zero-Bloat PyTorch Consumer:</b> <code>nanochat/fast_dataloader.py</code> (<code>ctypes</code>, double-buffered <code>pin_memory</code>, CUDA event sync).</li>
    <li><b>Verification &amp; Multi-Rank Benchmarks:</b> <code>tests/test_pretok_pipeline.py</code> (5 parity checks) + <code>bench/bench_multirank_pattern_c.py</code>.</li>
  </ul>
</div>

<div class="quiz-box">
  <strong>Self-Check Quiz (Test Your Understanding):</strong>
  <ol>
    <li>Why did doubling loop speed in Phase&nbsp;1 (<code>rust-live-cdylib</code>) barely lower Peak RSS inside Python?</li>
    <li>Suppose your model switches from sequence length <code>T = 512</code> to <code>T = 2048</code>. Do you have to re-run Stage&nbsp;1 <code>pretokenize</code>?</li>
    <li>Why does Linux <code>PSS</code> drop significantly under Pattern&nbsp;C when running 4 concurrent DDP ranks?</li>
    <li>What happens if Rust overwrites a <code>pin_memory</code> host buffer immediately after calling <code>tensor.copy_(host, non_blocking=True)</code> without synchronizing a <code>CUDA Event</code>?</li>
    <li>Which specific library in <code>scripts/base_train.py</code> might still be needed lazily on Rank&nbsp;0 if <code>--sample-every</code> is enabled?</li>
  </ol>
  <div class="answers">
    <b>Answer Key:</b> (1) PyTorch, PyArrow, Tiktoken, and CUDA baseline runtimes (~574&ndash;736&nbsp;MB) dominate process memory while Python stays loaded. (2) No! Stage&nbsp;1 stores raw document boundaries in <code>.tok.idx</code>; Stage&nbsp;2 packs dynamically for any <code>T</code>. (3) Linux maps the same physical OS page-cache frames across all ranks and divides shared pages by 4 in PSS. (4) Data race / silent batch corruption while GPU DMA is still reading the buffer. (5) <code>tiktoken</code> (for encoding prompt text and decoding generated tokens; training itself does not need it).
  </div>
</div>

</body>
</html>
"""


def verify_pdf(path: str, expected_tokens: list[str], min_pages: int) -> tuple[int, float]:
    reader = PdfReader(path)
    num_pages = len(reader.pages)
    size_kb = os.path.getsize(path) / 1024.0
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    missing = [tok for tok in expected_tokens if tok not in full_text]
    assert num_pages >= min_pages, f"{path} too short: {num_pages} pages (< {min_pages})"
    assert not missing, f"{path} missing expected tokens: {missing}"
    return num_pages, size_kb


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    browser = find_browser()
    print(f"Using headless browser: {browser}")

    render_html_to_pdf(browser, build_research_paper_html(), PAPER_PDF, "paper")
    p_pages, p_kb = verify_pdf(
        PAPER_PDF,
        expected_tokens=["Pattern C", "25,116,307", "392.142", "3.260", "125.22", "77.45", "56a95567ba5494f8", "9.8051"],
        min_pages=4,
    )
    print(f"Verified Research Paper PDF: {PAPER_PDF} ({p_pages} pages, {p_kb:.1f} KB)")

    render_html_to_pdf(browser, build_student_guide_html(), GUIDE_PDF, "guide")
    g_pages, g_kb = verify_pdf(
        GUIDE_PDF,
        expected_tokens=["Michelin", "Feistel", "RssAnon", "392.142", "3.260", "Golden Oracle", "pyarrow", "Answer Key"],
        min_pages=5,
    )
    print(f"Verified Student Guide PDF:  {GUIDE_PDF} ({g_pages} pages, {g_kb:.1f} KB)")


if __name__ == "__main__":
    main()
