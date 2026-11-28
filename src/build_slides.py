"""Build 8-slide 16:9 widescreen PDF defense deck and 5-7 min oral defense script from logged results."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml


def _img_data_uri(img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _find_chrome() -> Optional[Path]:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def html_to_pdf(html_path: Path, pdf_path: Path) -> bool:
    browser = _find_chrome()
    if browser is None:
        print("[WARN] Neither Chrome nor Edge found for PDF export.")
        return False
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode == 0 and pdf_path.exists():
        print(f"Exported PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KiB)")
        return True
    print(f"[WARN] Headless PDF export returned code {res.returncode}: {res.stderr[:300]}")
    return False


def build_slides(repo_root: Path, results_dir: Path, figures_dir: Path, slides_dir: Path) -> None:
    slides_dir.mkdir(parents=True, exist_ok=True)
    with open(repo_root / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(results_dir / "system_and_dataset_info.json", "r", encoding="utf-8") as f:
        sys_info = json.load(f)
    with open(results_dir / "hpo_statistical_tests.json", "r", encoding="utf-8") as f:
        stats_res = json.load(f)
    with open(results_dir / "final_test_summary.json", "r", encoding="utf-8") as f:
        test_summ = json.load(f)

    df_kkt = pd.read_csv(results_dir / "sensitivity_kkt_budget.csv")

    bm = stats_res["by_method"]
    pw_err = next(x for x in stats_res["pairwise_error"] if x["comparison"] == "GP-CEI vs RandomSearch")
    pw_fr = next(x for x in stats_res["pairwise_feas_rate"] if x["comparison"] == "GP-CEI vs RandomSearch")
    fried_err = stats_res["friedman_error"]

    w = test_summ["GP-CEI Optimal (Winner)"]
    w_cfg = w["config"]
    b_def = test_summ["Baseline-Default (Unconstrained)"]
    b_cmp = test_summ["Baseline-Compact (Heuristic)"]
    knee = test_summ["NSGA-II Balanced Knee"]
    tiny = test_summ["Ultra-Tiny Edge (<=14 KiB)"]
    rs_best = test_summ["RandomSearch Best Feasible"]
    size_red = (1.0 - w["model_size_kb"] / b_def["model_size_kb"]) * 100.0
    f1_gain = (w["test_macro_f1_mean"] - b_cmp["test_macro_f1_mean"]) * 100.0

    fig1 = _img_data_uri(figures_dir / "fig1_pipeline_architecture.png")
    fig3 = _img_data_uri(figures_dir / "fig3_convergence_comparison.png")
    fig4 = _img_data_uri(figures_dir / "fig4_pareto_front.png")
    fig5 = _img_data_uri(figures_dir / "fig5_kkt_sensitivity_ablation.png")
    fig6 = _img_data_uri(figures_dir / "fig6_final_test_evaluation.png")

    hpo_rows_html = ""
    for m_name in ["RandomSearch", "NSGA-II", "GP-CEI"]:
        m = bm[m_name]
        hl = ' class="hl-row"' if m_name == "GP-CEI" else ""
        hpo_rows_html += f"""
        <tr{hl}>
          <td><b>{m_name}</b></td>
          <td>{m['best_val_macro_f1_mean']*100:.2f}% &plusmn; {m['best_val_macro_f1_std']*100:.2f}%</td>
          <td>{m['final_norm_hv_mean']:.4f} &plusmn; {m['final_norm_hv_std']:.4f}</td>
          <td>{100*m['feasibility_rate_mean']:.1f}% &plusmn; {100*m['feasibility_rate_std']:.1f}%</td>
          <td>{m['ttff_mean']:.2f}</td>
          <td>{m['wall_time_sec_mean']:.1f}s</td>
        </tr>"""

    test_rows_html = ""
    for lbl in [
        "Baseline-Default (Unconstrained)",
        "Baseline-Compact (Heuristic)",
        "RandomSearch Best Feasible",
        "Ultra-Tiny Edge (<=14 KiB)",
        "NSGA-II Balanced Knee",
        "GP-CEI Optimal (Winner)",
    ]:
        s = test_summ[lbl]
        c = s["config"]
        hl = ' class="hl-row"' if lbl == "GP-CEI Optimal (Winner)" else ""
        badge = (
            '<span class="badge-fail">VI PHẠM g1</span>'
            if not s["g1_feasible"]
            else (
                '<span class="badge-ok">KHẢ THI 100%</span>'
                if s["test_feasibility_rate"] >= 0.999
                else f'<span class="badge-warn">{100*s["test_feasibility_rate"]:.0f}%</span>'
            )
        )
        test_rows_html += f"""
        <tr{hl}>
          <td><b>{lbl}</b></td>
          <td>{c['h1']}-{c['h2']} ({c['optimizer']})</td>
          <td>{s['n_params']:,} ({s['model_size_kb']:.1f} KiB)</td>
          <td><b>{s['test_macro_f1_mean']*100:.2f}%</b> &plusmn; {s['test_macro_f1_std']*100:.2f}%</td>
          <td>{s['gen_gap_mean']*100:.2f}%</td>
          <td>{s['latency_p50_ms_mean']:.4f} ms</td>
          <td>{badge}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<title>Slide Bảo Vệ BTL — Nhập Môn Tối Ưu Hóa (VLU)</title>
<style>
  @page {{ size: 13.333in 7.5in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1B2631; color: #1C2833; }}
  .slide {{
    width: 13.333in; height: 7.5in;
    background: #FFFFFF;
    page-break-after: always;
    position: relative;
    overflow: hidden;
    padding: 0.42in 0.55in 0.42in 0.55in;
    display: flex; flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .cover {{
    background: linear-gradient(135deg, #0B2545 0%, #133C55 58%, #16697A 100%);
    color: #FFFFFF; justify-content: center; padding: 0.75in 0.9in;
  }}
  .cover .univ {{ font-size: 16pt; letter-spacing: 1.2px; color: #76D7C4; font-weight: 700; text-transform: uppercase; margin-bottom: 14px; }}
  .cover h1 {{ font-size: 32pt; line-height: 1.2; font-weight: 800; margin-bottom: 18px; color: #FFFFFF; }}
  .cover .sub {{ font-size: 15.5pt; color: #D6EAF8; margin-bottom: 34px; line-height: 1.4; }}
  .cover .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px 30px; background: rgba(255,255,255,0.09); padding: 20px 26px; border-radius: 10px; border-left: 5px solid #76D7C4; font-size: 12.5pt; }}
  .cover .meta-grid div b {{ color: #76D7C4; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 3px solid #0F4C81; padding-bottom: 8px; margin-bottom: 16px; }}
  .hdr h2 {{ font-size: 21pt; color: #0F4C81; font-weight: 800; }}
  .hdr .tag {{ font-size: 10pt; font-weight: 700; color: #117A65; background: #E8F8F5; padding: 4px 12px; border-radius: 14px; border: 1px solid #A3E4D7; }}
  .ftr {{ position: absolute; bottom: 0.22in; left: 0.55in; right: 0.55in; display: flex; justify-content: space-between; font-size: 9pt; color: #7F8C8D; border-top: 1px solid #E5E8E8; padding-top: 5px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; flex: 1; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 20px; flex: 1; }}
  .card {{ background: #F8FAFC; border: 1px solid #D5DBDB; border-radius: 9px; padding: 14px 18px; }}
  .card h3 {{ font-size: 13pt; color: #0F4C81; margin-bottom: 8px; border-left: 4px solid #16A085; padding-left: 8px; }}
  .card ul {{ padding-left: 18px; font-size: 11.2pt; line-height: 1.5; }}
  .card li {{ margin-bottom: 5px; }}
  .eq-box {{ background: #EBF5FB; border-left: 4px solid #0F4C81; padding: 10px 14px; border-radius: 6px; font-family: 'Cambria Math', 'Consolas', monospace; font-size: 11pt; margin: 7px 0; line-height: 1.48; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 14px; }}
  .kpi {{ background: linear-gradient(180deg, #F8FAFC 0%, #EBF5FB 100%); border: 1px solid #AED6F1; border-radius: 9px; padding: 12px 14px; text-align: center; }}
  .kpi .val {{ font-size: 21pt; font-weight: 800; color: #0F4C81; }}
  .kpi .lbl {{ font-size: 9.5pt; color: #34495E; margin-top: 3px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10.2pt; margin-top: 6px; }}
  th {{ background: #0F4C81; color: #FFFFFF; padding: 7px 8px; text-align: left; font-weight: 700; }}
  td {{ padding: 6.5px 8px; border-bottom: 1px solid #E5E8E8; }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
  tr.hl-row {{ background: #E8F8F5 !important; font-weight: 600; }}
  .img-wrap {{ display: flex; align-items: center; justify-content: center; flex: 1; }}
  .img-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; border: 1px solid #E5E8E8; }}
  .badge-ok {{ background: #D4EFDF; color: #145A32; padding: 2px 7px; border-radius: 10px; font-size: 8.4pt; font-weight: 700; white-space: nowrap; display: inline-block; }}
  .badge-fail {{ background: #FADBD8; color: #922B21; padding: 2px 7px; border-radius: 10px; font-size: 8.4pt; font-weight: 700; white-space: nowrap; display: inline-block; }}
  .badge-warn {{ background: #FCF3CF; color: #7D6608; padding: 2px 7px; border-radius: 10px; font-size: 8.4pt; font-weight: 700; white-space: nowrap; display: inline-block; }}
  .callout {{ background: #FEF9E7; border-left: 4px solid #D4AC0D; padding: 9px 13px; border-radius: 6px; font-size: 10.5pt; margin-top: 8px; line-height: 1.45; }}
</style>
</head>
<body>

<!-- SLIDE 1: COVER -->
<section class="slide cover">
  <div class="univ">Trường Đại học Văn Lang • Khoa Công nghệ Thông tin • Chuyên ngành Trí tuệ Nhân tạo</div>
  <h1>Tối Ưu Hóa Đa Mục Tiêu Có Ràng Buộc<br/>Cho Mạng Nơ-Ron Gọn Nhẹ (Compact MLP)<br/>Trên Thiết Bị Biên</h1>
  <div class="sub">SVTH: <b>Nguyễn Hữu Đồng</b> — MSSV: <b>247402010087</b> • Bài tập lớn Cá nhân — <b>Nhập môn Tối ưu hóa</b><br/>Constrained Multi-Objective Optimization (GP-CEI &amp; NSGA-II) on UCI Handwritten Digits</div>
  <div class="meta-grid">
    <div><b>Dữ liệu chuẩn (+0.25đ):</b> UCI Digits (1,797 mẫu, 64 đặc trưng, 10 lớp, DOI: 10.24432/C50P49)</div>
    <div><b>Ngân sách &amp; Thống kê:</b> 10 seed × 32 CV evals = 960 lần chạy 5-Fold CV</div>
    <div><b>Thuật toán chính:</b> Two-Phase Log-CEI (ARD Matérn-5/2 GP) &amp; Constrained NSGA-II</div>
    <div><b>GitHub Portfolio:</b> github.com/huudong2204-source/mlp-constrained-multiobjective-optimization</div>
  </div>
</section>

<!-- SLIDE 2: PROBLEM & PIPELINE -->
<section class="slide">
  <div class="hdr">
    <h2>1. Đặt Vấn Đề &amp; Quy Trình Thực Nghiệm Không Rò Rỉ Dữ Liệu</h2>
    <span class="tag">Bài toán → Mô hình hóa → Quyết định</span>
  </div>
  <div class="grid-2" style="flex: 0 0 auto; margin-bottom: 12px;">
    <div class="card">
      <h3>Bối cảnh thực tế (Edge AI Deployment)</h3>
      <ul>
        <li>Triển khai bộ phân loại chữ số viết tay (OCR công tơ thông minh / máy chia thư) lên vi điều khiển biên giới hạn <b>SRAM &le; 32.0 KiB (8,192 tham số FP32)</b>.</li>
        <li>Mô hình mặc định <code>128–64</code> (<code>17,226</code> tham số = <b>67.3 KiB</b>) vượt gấp đôi bộ nhớ; mô hình gọn thủ công <code>64–32</code> lại kém tối ưu về độ chính xác &amp; quá khớp.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Cam kết Khoa học &amp; Tái lập 100%</h3>
      <ul>
        <li><b>Zero Test Leakage:</b> Tách phân tầng 80% Dev (1,437) / 20% Test khóa (360, <code>seed=42</code>). <code>StandardScaler</code> chỉ fit trong từng fold huấn luyện.</li>
        <li><b>Kiểm soát Dropout &amp; Zero-Var Pixels:</b> Đánh giá <code>Acc_train</code> &amp; <code>Acc_val</code> ở <code>model.eval()</code>; kiểm toán 3 pixel biên phương sai 0 (<code>0, 32, 39</code>).</li>
      </ul>
    </div>
  </div>
  <div class="img-wrap" style="max-height: 3.35in;">
    <img src="{fig1}" alt="Pipeline Architecture" />
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 2 / 8</span></div>
</section>

<!-- SLIDE 3: MATHEMATICAL FORMULATION -->
<section class="slide">
  <div class="hdr">
    <h2>2. Mô Hình Hóa Toán Học Bài Toán Tối Ưu</h2>
    <span class="tag">x, f(x), g<sub>i</sub>(x) &le; 0 &amp; Chứng minh Đa cộng tuyến</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Biến quyết định x &isin; &Omega; (7 chiều hỗn hợp)</h3>
      <div class="eq-box">
        x = (h<sub>1</sub>, h<sub>2</sub>, p<sub>drop</sub>, &eta;, &lambda;<sub>wd</sub>, B, opt)<br/>
        • h<sub>1</sub> &isin; {{16, 24, 32, 48, 64, 96, 128, 192, 256}}<br/>
        • h<sub>2</sub> &isin; {{0, 16, 24, 32, 48, 64, 96, 128}} (h<sub>2</sub>=0 &rArr; 1 lớp ẩn)<br/>
        • p<sub>drop</sub> &isin; [0, 0.5], &eta; &isin; [5&times;10<sup>-4</sup>, 8&times;10<sup>-2</sup>] (log)<br/>
        • &lambda;<sub>wd</sub> &isin; [10<sup>-6</sup>, 10<sup>-2</sup>] (log), B &isin; {{64, 128, 256}}, opt &isin; {{SGD+M, AdamW}}
      </div>
      <h3>Công thức giải tích đóng (&delta; = I[h<sub>2</sub> &gt; 0])</h3>
      <div class="eq-box">
        P(h<sub>1</sub>, h<sub>2</sub>) = (75 &minus; 10&delta;)h<sub>1</sub> + h<sub>1</sub>h<sub>2</sub> + 11h<sub>2</sub> + 10<br/>
        C<sub>MAC</sub>(h<sub>1</sub>, h<sub>2</sub>) = (74 &minus; 10&delta;)h<sub>1</sub> + h<sub>1</sub>h<sub>2</sub> + 10h<sub>2</sub><br/>
        <b>Đẳng thức cộng tuyến:</b> P &minus; C<sub>MAC</sub> &equiv; h<sub>1</sub> + h<sub>2</sub> + 10 &rArr; Corr &gt; 0.999
      </div>
      <p style="font-size: 9.8pt; color: #34495E; margin-top: 4px;">&rarr; Chỉ cần tối ưu <b>2 mục tiêu không dư thừa</b> (Error &amp; Size KiB) thay vì 3 mục tiêu suy biến hạng!</p>
    </div>
    <div class="card">
      <h3>Hàm mục tiêu &amp; 3 Ràng buộc Bất đẳng thức</h3>
      <div class="eq-box">
        <b>Đơn mục tiêu có ràng buộc:</b>  min<sub>x&isin;&Omega;</sub> f<sub>1</sub>(x) = 1 &minus; Macro-F1<sub>CV</sub>(x)<br/>
        <b>Đa mục tiêu Pareto:</b>  min<sub>x&isin;&Omega;</sub> F(x) = ( f<sub>1</sub>(x), &nbsp; f<sub>2</sub>(x) = 4P(x)/1024 KiB )
      </div>
      <ul>
        <li><b>g<sub>1</sub>(x) = P(x) &minus; 8,192 &le; 0</b> <i>(White-box SRAM &le; 32.0 KiB)</i>: Chính xác <b>37/72 (51.4%)</b> kiến trúc khả thi — cho phép GP-CEI lọc miền khả thi tức thì.</li>
        <li><b>g<sub>2</sub>(x) = L<sub>p50</sub>(x) &minus; 0.12 &le; 0</b> <i>(Đo phần cứng thực tế)</i>: Độ trễ trung vị batch-32 CPU &le; 0.12 ms (300 lần đo warm-up), bắt chi phí phân phối lớp sâu (&delta;).</li>
        <li><b>g<sub>3</sub>(x) = (Acc<sub>train</sub> &minus; Acc<sub>val</sub>) &minus; 0.030 &le; 0</b> <i>(Black-box quá khớp)</i>: Khống chế khoảng cách tổng quát hóa &le; 3.0%, loại trừ các nghiệm overfit.</li>
      </ul>
      <div class="callout">
        <b>Thiết kế mã hóa GP 8 chiều:</b> Tách riêng biến chỉ báo độ sâu z<sub>&delta;</sub> = I[h<sub>2</sub>&gt;0] khỏi log độ rộng h<sub>2</sub> giúp nhân ARD Matérn-5/2 không bị gián đoạn tại h<sub>2</sub>=0.
      </div>
    </div>
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 3 / 8</span></div>
</section>

<!-- SLIDE 4: OPTIMIZATION METHODS -->
<section class="slide">
  <div class="hdr">
    <h2>3. Baseline Công Bằng &amp; Các Phương Pháp Tối Ưu Chính</h2>
    <span class="tag">Cùng ngân sách 32 đánh giá 5-Fold CV &times; 10 Seeds</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Nhóm Baseline làm mốc so sánh</h3>
      <ul>
        <li><b>Baseline-Default (128–64, AdamW):</b> Cấu hình MLP chuẩn sách giáo khoa (17,226 params = 67.3 KiB). Đạt độ chính xác cao nhưng <b>vi phạm ràng buộc g<sub>1</sub></b>.</li>
        <li><b>Baseline-Compact (64–32, AdamW):</b> Kiến trúc gọn thủ công hợp lý (6,570 params = 25.7 KiB), kiểm chứng giới hạn của chọn tham số cảm tính.</li>
        <li><b>Khảo sát 4 Optimizer Học sâu:</b> So sánh đường cong mất mát 50 epoch giữa <code>SGD+Momentum</code>, <code>RMSProp</code>, <code>Adam</code> và <code>AdamW</code>.</li>
        <li><b>RandomSearch (32 evals &times; 10 seeds):</b> Lấy mẫu đồng nhất / log-uniform trên toàn &Omega;.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Hai Phương Pháp Tối Ưu Chính (Tự cài minh bạch)</h3>
      <ul>
        <li><b>1. Constrained Bayesian Optimization (<code>GP-CEI</code>):</b>
          <br/>• Khởi tạo Latin Hypercube (8 điểm) + 24 vòng thu nhận tuần tự.
          <br/>• 3 mô hình GP <code>ARD Matérn-5/2 + WhiteKernel</code> cho <i>f<sub>1</sub>, g<sub>2</sub>, g<sub>3</sub></i> + mặt nạ cứng white-box <i>g<sub>1</sub>(x) &le; 0</i>.
          <br/>• Hàm thu nhận <b>Two-Phase Log-CEI</b> (Gardner 2014; Ament 2023): tự phục hồi tính khả thi khi F<sub>t</sub>=&empty; và tránh tràn số float64.</li>
        <li><b>2. Constrained Multi-Objective <code>NSGA-II</code> (Deb 2002):</b>
          <br/>• Quần thể 8 &times; 4 thế hệ = 32 evals (và 16 &times; 5 = 80 evals vẽ biên Pareto).
          <br/>• Nguyên lý <b>Constraint-Domination chuẩn hóa</b>, SBX (&eta;<sub>c</sub>=15), Ordinal Creep (&plusmn;1 bước), hash-cache tránh đánh giá trùng.</li>
      </ul>
    </div>
  </div>
  <div class="callout" style="margin-top: 12px;">
    <b>Vì sao chạy đúng S = 10 seed ngẫu nhiên khớp cặp?</b> Với S = 5, giá trị p tối thiểu của kiểm định Wilcoxon 2 phía là 2/2<sup>5</sup> = 0.0625 &gt; 0.05 (không thể chứng minh ý nghĩa thống kê!). Với <b>S = 10 seed</b>, p<sub>min</sub> = 2/2<sup>10</sup> = 0.00195 &lt; 0.01 — đảm bảo đầy đủ năng lực thống kê cho Friedman + Wilcoxon (hiệu chỉnh Holm–Bonferroni) + Cliff's &delta;.
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 4 / 8</span></div>
</section>

<!-- SLIDE 5: CONVERGENCE & STATISTICAL BENCHMARK -->
<section class="slide">
  <div class="hdr">
    <h2>4. Kết Quả Hội Tụ, Khả Thi &amp; Kiểm Định Thống Kê (10 Seeds)</h2>
    <span class="tag">960 đánh giá 5-Fold CV thực tế</span>
  </div>
  <table style="margin-bottom: 10px;">
    <thead>
      <tr>
        <th>Phương pháp (Budget = 32)</th>
        <th>Best Feasible CV F1 (Mean &plusmn; SD)</th>
        <th>Final Norm. HV (Mean &plusmn; SD)</th>
        <th>Tỷ lệ Khả thi (All g<sub>i</sub> &le; 0)</th>
        <th>Avg. TTFF</th>
        <th>Wall Time</th>
      </tr>
    </thead>
    <tbody>{hpo_rows_html}</tbody>
  </table>
  <div class="img-wrap" style="max-height: 3.65in;">
    <img src="{fig3}" alt="Convergence Comparison" />
  </div>
  <div class="callout" style="margin-top: 6px; font-size: 9.8pt;">
    <b>Kiểm định thống kê (S = 10):</b> Omnibus Friedman (Error): &chi;<sup>2</sup> = {fried_err["friedman_stat"]:.2f}, <b>p = {fried_err["friedman_pvalue"]:.4g}</b>. Wilcoxon bắt cặp <b>GP-CEI vs. RandomSearch</b>: chênh lệch sai số = <b>{pw_err["mean_diff_a_minus_b"]*100:+.3f}%</b> (Holm-p = <b>{pw_err["wilcoxon_holm_pvalue"]:.4g}</b>, Cliff's &delta; = {pw_err["cliffs_delta"]:+.2f}); tỷ lệ khả thi tăng <b>{pw_fr["mean_diff_a_minus_b"]*100:+.1f}%</b> (Holm-p = <b>{pw_fr["wilcoxon_holm_pvalue"]:.4g}</b>).
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 5 / 8</span></div>
</section>

<!-- SLIDE 6: PARETO FRONTIER -->
<section class="slide">
  <div class="hdr">
    <h2>5. Phân Tích Biên Pareto Đa Mục Tiêu (Độ Chính Xác vs. Bộ Nhớ)</h2>
    <span class="tag">Dominated vs. Non-Dominated &amp; 3 Kịch Bản Triển Khai</span>
  </div>
  <div class="img-wrap" style="max-height: 4.35in;">
    <img src="{fig4}" alt="Pareto Front" />
  </div>
  <div class="kpi-row" style="margin-top: 10px; margin-bottom: 0; grid-template-columns: repeat(3, 1fr);">
    <div class="kpi">
      <div class="val" style="font-size: 14pt; color: #8E44AD;">Kịch bản A: Ultra-Tiny MCU</div>
      <div class="lbl">{tiny["config"]["h1"]}-{tiny["config"]["h2"]} • {tiny["model_size_kb"]:.1f} KiB • Test F1: {tiny["test_macro_f1_mean"]*100:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="val" style="font-size: 14pt; color: #D95F02;">Kịch bản B: Balanced Knee</div>
      <div class="lbl">{knee["config"]["h1"]}-{knee["config"]["h2"]} • {knee["model_size_kb"]:.1f} KiB • Test F1: {knee["test_macro_f1_mean"]*100:.2f}%</div>
    </div>
    <div class="kpi" style="border-color: #0F4C81;">
      <div class="val" style="font-size: 14pt; color: #0F4C81;">Kịch bản C: GP-CEI Winner ★</div>
      <div class="lbl">{w_cfg["h1"]}-{w_cfg["h2"]} • {w["model_size_kb"]:.1f} KiB • Test F1: {w["test_macro_f1_mean"]*100:.2f}%</div>
    </div>
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 6 / 8</span></div>
</section>

<!-- SLIDE 7: KKT SHADOW PRICE & SENSITIVITY -->
<section class="slide">
  <div class="hdr">
    <h2>6. Phân Tích Độ Nhạy KKT: Giá Bóng &amp; Độ Lỏng Bổ Sung</h2>
    <span class="tag">Shadow Price (&Delta;F1 / &Delta;KiB) &amp; Complementary Slackness</span>
  </div>
  <div class="img-wrap" style="max-height: 4.15in;">
    <img src="{fig5}" alt="KKT Sensitivity" />
  </div>
  <div class="grid-2" style="flex: 0 0 auto; margin-top: 10px;">
    <div class="card" style="padding: 10px 14px;">
      <h3>Quy luật Lợi suất Giảm dần (Marginal Shadow Price)</h3>
      <p style="font-size: 10pt; line-height: 1.42;">Mở rộng SRAM từ <b>9.8 KiB &rarr; 32.0 KiB</b> mang lại mức tăng F1 cận biên rõ rệt, nhưng vượt quá ngưỡng <b>32.0 KiB (8,192 tham số)</b>, giá bóng &lambda;&#770;<sub>mem</sub> tiến gần <b>0</b> (&lt; 0.01% F1/KiB) &rarr; xác nhận ngưỡng 32 KiB là điểm tối ưu kinh tế phần cứng!</p>
    </div>
    <div class="card" style="padding: 10px 14px;">
      <h3>Độ lỏng bổ sung thực nghiệm (&lambda;<sub>i</sub> g<sub>i</sub>(x*) = 0)</h3>
      <p style="font-size: 10pt; line-height: 1.42;">Ở ngân sách nhỏ (&le; 6,500 tham số), <b>g<sub>1</sub> (bộ nhớ)</b> là ràng buộc thắt nút (binding); khi nới lỏng P<sub>max</sub> &ge; 12,000, g<sub>1</sub> trở nên lỏng (slack) còn <b>g<sub>3</sub> (quá khớp &Delta;<sub>max</sub>)</b> chuyển sang trạng thái binding, buộc thuật toán tăng Dropout &amp; Weight Decay.</p>
    </div>
  </div>
  <div class="ftr"><span>VLU — Nhập môn Tối ưu hóa (BTL Cá nhân)</span><span>Slide 7 / 8</span></div>
</section>

<!-- SLIDE 8: HELD-OUT TEST & FINAL DECISION -->
<section class="slide">
  <div class="hdr">
    <h2>7. Kiểm Chứng Tập Test Khóa (360 Mẫu) &amp; Quyết Định Cuối Cùng</h2>
    <span class="tag">Đánh giá 1 lần duy nhất • 10 Seed huấn luyện độc lập</span>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="val">{w["test_macro_f1_mean"]*100:.2f}%</div><div class="lbl">Test Macro-F1 Winner (10 Seeds)</div></div>
    <div class="kpi"><div class="val">&minus;{size_red:.1f}%</div><div class="lbl">Giảm bộ nhớ vs. Baseline-Default</div></div>
    <div class="kpi"><div class="val">{f1_gain:+.2f}%</div><div class="lbl">Tăng F1 vs. Baseline-Compact</div></div>
    <div class="kpi"><div class="val">{w["model_size_kb"]:.1f} KiB</div><div class="lbl">{w["n_params"]:,} params • Lat {w["latency_p50_ms_mean"]:.3f}ms</div></div>
  </div>
  <div class="grid-2-wide" style="align-items: center;">
    <div>
      <table style="font-size: 9.2pt;">
        <thead>
          <tr><th>Cấu hình</th><th>Kiến trúc</th><th>Size</th><th>Test F1</th><th>Gap</th><th>Lat</th><th>Trạng thái</th></tr>
        </thead>
        <tbody>{test_rows_html}</tbody>
      </table>
      <div class="callout" style="font-size: 9.6pt; margin-top: 10px;">
        <b>Quyết định triển khai:</b> Chọn <b>GP-CEI Optimal</b> (<code>h1={w_cfg["h1"]}, h2={w_cfg["h2"]}, drop={w_cfg["dropout"]:.3f}, lr={w_cfg["lr"]:.4f}, wd={w_cfg["weight_decay"]:.5f}, B={w_cfg["batch_size"]}, {w_cfg["optimizer"]}</code>) — thỏa <b>100% ràng buộc</b>, đạt chất lượng tương đương/vượt mô hình lớn gấp đôi bộ nhớ.<br/>
        <b>Live Demo (20s):</b> <code>python -m src.run_experiments --demo</code>
      </div>
    </div>
    <div class="img-wrap" style="max-height: 3.45in;">
      <img src="{fig6}" alt="Held-Out Test Evaluation" />
    </div>
  </div>
  <div class="ftr"><span>GitHub: github.com/huudong2204-source/mlp-constrained-multiobjective-optimization (Release v1.0)</span><span>Slide 8 / 8</span></div>
</section>

</body>
</html>
"""
    html_path = slides_dir / "Slide_Bao_Ve_BTL_Toi_Uu_Hoa.html"
    pdf_path = slides_dir / "Slide_Bao_Ve_BTL_Toi_Uu_Hoa.pdf"
    html_path.write_text(html, encoding="utf-8")
    html_to_pdf(html_path, pdf_path)

    # Also write the 5-7 minute defense script & Q&A prep guide
    script_md = f"""# KỊCH BẢN THUYẾT TRÌNH & BẢO VỆ BÀI TẬP LỚN (5 – 7 PHÚT)
**Đề tài:** Tối ưu hóa đa mục tiêu có ràng buộc cho mạng nơ-ron gọn nhẹ (Compact PyTorch MLP) trên thiết bị biên  
**Repository:** `https://github.com/huudong2204-source/mlp-constrained-multiobjective-optimization`

---

## Phần A: Phân bổ thời gian 6 phút (Kèm Live Demo)

| Thời gian | Slide | Trọng tâm trình bày (Nói ngắn gọn, nhấn mạnh Tối ưu hóa) |
|---|---|---|
| **0:00 – 0:40** | Slide 1–2 | Giới thiệu bối cảnh triển khai Edge AI (giới hạn SRAM $\\le 32.0$ KiB = 8.192 tham số FP32) trên bộ benchmark công khai **UCI Digits** (1.797 mẫu, DOI `10.24432/C50P49`). Nhấn mạnh quy trình **không rò rỉ dữ liệu** (tập Test 360 mẫu bị khóa hoàn toàn). |
| **0:40 – 1:45** | Slide 3 | Trình bày **Mô hình hóa Toán học**: 7 biến quyết định $x = (h_1, h_2, p_{{\\text{{drop}}}}, \\eta, \\lambda_{{\\text{{wd}}}}, B, \\text{{opt}})$, công thức đóng $P(h_1, h_2)$ và đẳng thức cộng tuyến $P - C_{{\\text{{MAC}}}} \\equiv h_1+h_2+10$, 2 hàm mục tiêu $(f_1, f_2)$ và 3 ràng buộc $g_1$ (bộ nhớ white-box), $g_2$ (độ trễ CPU đo thực tế), $g_3$ (quá khớp $\\le 3.0\\%$). |
| **1:45 – 2:35** | Slide 4 | Giải thích nguyên lý **GP-CEI** (mã hóa GP 8 chiều tách biến chỉ báo độ sâu $z_\\delta$, ARD Matérn-5/2 + WhiteKernel, Two-Phase Log-CEI, khai thác mặt nạ cứng $g_1$) và **NSGA-II** (Deb's constraint-domination chuẩn hóa, SBX, ordinal creep, hash-cache) đặt cạnh **RandomSearch** và 2 Baseline ở cùng ngân sách 32 đánh giá × 10 seed. |
| **2:35 – 3:45** | Slide 5–6 | Đọc nhanh số liệu hội tụ & kiểm định thống kê 10 seed (Friedman $p={fried_err["friedman_pvalue"]:.4g}$, Wilcoxon GP-CEI vs. RandomSearch) và chỉ vào **Biên Pareto** với 3 kịch bản triển khai (Ultra-Tiny, Knee Point, GP-CEI Winner). |
| **3:45 – 4:30** | Slide 7–8 | Nhấn mạnh phát hiện **Giá bóng KKT** (vượt 32 KiB lợi suất tiệm cận 0) & **Kết quả tập Test khóa**: Winner `{w_cfg["h1"]}-{w_cfg["h2"]}` đạt **`{w["test_macro_f1_mean"]*100:.2f}% ± {w["test_macro_f1_std"]*100:.2f}%`** Test Macro-F1, **giảm `{size_red:.1f}%` bộ nhớ** so với Baseline-Default và thỏa 100% ràng buộc. |
| **4:30 – 6:00** | **Live Demo** | Mở terminal tại thư mục repo, chạy `pytest -v` (3/3 PASS kiểm chứng công thức & zero-leakage) và `python -m src.run_experiments --demo` (~20 giây) cho giảng viên thấy trực tiếp vòng lặp tối ưu, kiểm tra $g_1, g_2, g_3$, và log CSV/JSON sinh ra tại chỗ! |

---

## Phần B: 8 Câu hỏi Phản biện Thường gặp của Giảng viên & Cách trả lời Ghi điểm 10/10

1. **Hỏi: Tại sao lại chọn 10 seed thay vì 3 hoặc 5 seed?**
   - *Đáp:* Với kiểm định phi tham số Wilcoxon signed-rank 2 phía, giá trị $p$ nhỏ nhất có thể là $2 / 2^S$. Khi $S=5$, $p_{{\\min}} = 0.0625 > 0.05$ nên về mặt toán học không bao giờ đạt ý nghĩa thống kê ở mức $\\alpha=0.05$. Chạy đúng $S=10$ seed cho $p_{{\\min}} = 0.00195 < 0.01$, đảm bảo độ tin cậy thống kê thực sự.
2. **Hỏi: Tại sao không đưa cả Params và MACs làm 2 mục tiêu riêng biệt?**
   - *Đáp:* Với MLP dày đặc không chia sẻ trọng số, ta chứng minh được đẳng thức $P(h_1, h_2) - C_{{\\text{{MAC}}}}(h_1, h_2) \\equiv h_1 + h_2 + 10$, khiến hệ số tương quan $> 0.999$. Đưa cả hai vào hàm mục tiêu sẽ tạo bài toán suy biến hạng và làm sai lệch crowding distance trong NSGA-II. Thay vào đó, nhóm giữ 2 mục tiêu trực giao (Error vs. Size KiB) và dùng $g_2$ (độ trễ CPU thực tế) để bắt chi phí phân phối lớp sâu.
3. **Hỏi: GP-CEI có gian lận không khi dùng mặt nạ cứng $P(x) \\le 8{{,}}192$?**
   - *Đáp:* Không ạ — đây là kỹ thuật chuẩn trong tối ưu hóa gọi là **Grey-Box Optimization (Khai thác ràng buộc giải tích đã biết)**. Vì $P(h_1, h_2)$ có công thức đóng $\\mathcal{{O}}(1)$ tính trước khi huấn luyện, dùng GP để xấp xỉ $g_1$ là thừa thãi và kém hiệu quả. Trong khi đó, hai ràng buộc hộp đen $g_2$ (độ trễ) và $g_3$ (quá khớp) vẫn được mô hình hóa hoàn toàn bằng GP độc lập.
4. **Hỏi: Nếu ở các vòng đầu GP-CEI chưa tìm được điểm khả thi nào thì công thức EI tính thế nào?**
   - *Đáp:* Em áp dụng **Two-Phase Log-CEI**: khi tập khả thi $\\mathcal{{F}}_t = \\emptyset$ (Phase I), thuật toán không đưa điểm bất khả thi vào EI mà chuyển sang cực đại hóa $\\sum \\log \\Phi(-\\mu_{{g_i}}/\\sigma_{{g_i}})$ (tối đa xác suất khả thi). Ngay khi có điểm khả thi đầu tiên, thuật toán chuyển sang Phase II tính $\\log\\text{{EI}} + \\sum \\log\\text{{PoF}}_i$ bằng thang log để chống tràn số float64.
5. **Hỏi: Tại sao phải tách biến chỉ báo độ sâu $z_\\delta = \\mathbb{{I}}[h_2 > 0]$ khi mã hóa vào GP?**
   - *Đáp:* Vì $h_2 = 0$ đại diện cho mạng 1 lớp ẩn (thay đổi tô-pô kiến trúc), khác hoàn toàn với $h_2 = 16$ (mạng 2 lớp ẩn). Nếu ghép chung vào một trục số thực, khoảng cách Euclid trong nhân Matérn-5/2 bị sai lệch tại biên 0. Tách $z_\\delta \\in \\{{0, 1\\}}$ khỏi $\\log_2(h_2)$ bảo toàn tính trơn cục bộ của hàm thay thế.
6. **Hỏi: Làm sao đảm bảo không có data leakage từ tập Test?**
   - *Đáp:* Trong `src/data_utils.py`, tập Test 360 mẫu được tách 1 lần duy nhất ngay đầu (`stratify=y, random_state=42`). Toàn bộ `StandardScaler` chỉ `fit` trên từng tập train fold của 5-Fold CV. Mọi quá trình tối ưu (`RandomSearch`, `GP-CEI`, `NSGA-II`), chọn nghiệm Pareto và Knee Point chỉ nhìn thấy CV trên tập Dev. Tập Test chỉ được gọi duy nhất ở Bước 6 cuối cùng.
7. **Hỏi: Đo `gen_gap` bằng accuracy chạy trong vòng lặp train có đúng không?**
   - *Đáp:* Sai nếu đo ở `model.train()`, vì khi Dropout cao (0.4–0.5) độ chính xác trên tập train bị kéo tụt giả tạo, làm `gen_gap` âm giả. Trong `src/models.py`, cả `train_acc` và `val_acc` đều được đo nhất quán ở chế độ `model.eval()` với `torch.inference_mode()`.
8. **Hỏi: Kết luận cuối cùng chọn nghiệm nào và trong điều kiện nào cần đổi nghiệm?**
   - *Đáp:* Với thiết bị biên chuẩn 32 KiB SRAM, em chọn **GP-CEI Optimal** (`{w_cfg["h1"]}-{w_cfg["h2"]}`, `{w["model_size_kb"]:.1f}` KiB, Test F1 `{w["test_macro_f1_mean"]*100:.2f}%`, thỏa 100% ràng buộc). Nếu triển khai lên vi điều khiển siêu nhỏ dưới 14 KiB SRAM, có thể chuyển ngay sang điểm Pareto **Ultra-Tiny** (`{tiny["config"]["h1"]}-{tiny["config"]["h2"]}`, `{tiny["model_size_kb"]:.1f}` KiB) mà không phải chạy lại tối ưu!
"""
    (slides_dir / "Kich_Ban_Thuyet_Trinh_5_7_Phut.md").write_text(script_md, encoding="utf-8")
    print(f"Generated defense slides & script in: {slides_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--figures-dir", type=str, default=None)
    parser.add_argument("--slides-dir", type=str, default=None)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    build_slides(
        repo_root=repo_root,
        results_dir=Path(args.results_dir) if args.results_dir else (repo_root / "results"),
        figures_dir=Path(args.figures_dir) if args.figures_dir else (repo_root / "figures"),
        slides_dir=Path(args.slides_dir) if args.slides_dir else (repo_root / "slides"),
    )


if __name__ == "__main__":
    main()
