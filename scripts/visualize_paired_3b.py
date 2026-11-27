"""Presentation figures from the frozen paired study; no inference or data edits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tools/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np

METHODS = ("one_shot", "blind_revision", "feedback", "numeric_unit", "numeric_secant")
NAMES = {"one_shot": "3B One-shot", "blind_revision": "3B 측정 없는 재수정",
         "feedback": "3B DSP Feedback", "numeric_unit": "수치 Unit-step", "numeric_secant": "수치 Secant"}
COLORS = {"one_shot": "#4361EE", "blind_revision": "#9A60B4", "feedback": "#F18F01",
          "numeric_unit": "#43AA8B", "numeric_secant": "#16836B"}
CORE = ("one_shot", "feedback", "numeric_secant")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/feedback/paired_3b")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/figures/paired_3b")
    args = parser.parse_args()
    source, out = args.input, args.output
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((source / "results.json").read_text(encoding="utf-8"))
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    n = len(records)
    assert n == 36
    for method in METHODS:
        values = [abs(r["results"][method]["final_error_db"]) for r in records]
        assert abs(np.mean(values) - summary[method]["mae_db"]) < 1e-10
        assert sum(r["results"][method]["success"] for r in records) == summary[method]["successes"]
    font = Path("C:/Windows/Fonts/malgun.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 13,
                         "axes.titlesize": 16, "axes.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "path", "figure.facecolor": "white"})
    note = "합성 신호 36개 · 동일 3B 초기 예측 공유 · 코너 150/6000 Hz 고정 · 최대 추가 보정 3회 · 성공: 오차 ±0.5 dB 이내"
    manifest = []
    pdf = PdfPages(out / "발표용_그래프_모음.pdf")

    def save(fig, name: str, caption: str) -> None:
        fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
        fig.savefig(out / f"{name}.svg", facecolor="white")
        fig.savefig(out / f"{name}.pdf", facecolor="white")
        pdf.savefig(fig)
        manifest.append({"file": name, "caption": caption})
        plt.close(fig)

    def compare(methods, name, title, include_dots=False):
        fig, axes = plt.subplots(1, 2, figsize=(16, 9))
        fig.subplots_adjust(left=.075, right=.97, bottom=.23, top=.77, wspace=.25)
        fig.text(.065, .93, title, fontsize=25, weight="bold", color="#183153")
        reduction = 100 * (1 - summary["feedback"]["mae_db"] / summary["one_shot"]["mae_db"])
        fig.text(.065, .865, f"DSP Feedback으로 평균 목표 오차 {reduction:.1f}% 감소  |  목표 달성 2/36 → 24/36", fontsize=18, color=COLORS["feedback"])
        labels = [NAMES[m].replace(" ", "\n", 1) for m in methods]
        rng = np.random.default_rng(7)
        for i, method in enumerate(methods):
            m = summary[method]
            axes[0].bar(i, m["mae_db"], color=COLORS[method], width=.6, alpha=.85)
            axes[0].text(i, m["mae_db"] + .06, f"{m['mae_db']:.3f} dB", ha="center", fontsize=14, weight="bold")
            if include_dots:
                errors = [abs(r["results"][method]["final_error_db"]) for r in records]
                axes[0].scatter(i + rng.uniform(-.18, .18, n), errors, s=17, color="#183153", alpha=.45, zorder=3)
            axes[1].bar(i, m["success_pct"], color=COLORS[method], width=.6)
            axes[1].text(i, m["success_pct"] + 2, f"{m['success_pct']:.1f}%\n({m['successes']}/36)", ha="center", fontsize=14, weight="bold")
        axes[0].set(ylabel="평균 절대 목표 오차 (dB)", title="낮을수록 목표 변화량에 가까움", xticks=range(len(methods)), xticklabels=labels, ylim=(0, None))
        axes[1].set(ylabel="성공률 (%)", title="실제 대역 에너지 변화로 판정", xticks=range(len(methods)), xticklabels=labels, ylim=(0, 119))
        for ax in axes:
            ax.yaxis.grid(True, alpha=.15)
            ax.set_axisbelow(True)
        fig.text(.065, .09, note, fontsize=11, color="#526175")
        fig.text(.065, .055, "실제 음악의 음질 평가가 아님. 수치 Secant가 가장 정확했으며, LLM의 보정값 생성과 수식 계산은 별도 조건이다.", fontsize=11, color="#526175")
        save(fig, name, title + ("; 점은 36개 개별 사례, 막대는 평균." if include_dots else ""))

    compare(CORE, "01_핵심_비교", "같은 3B: 한 번 예측 vs DSP 피드백 vs 수치 보정")
    compare(METHODS, "02_전체_조건_비교", "단순 재호출과 실제 DSP 피드백을 구분한 비교", include_dots=True)

    fig, ax = plt.subplots(figsize=(12, 14))
    fig.subplots_adjust(left=.22, right=.87, top=.91, bottom=.08)
    values = np.array([[abs(r["results"][m]["final_error_db"]) for m in METHODS] for r in records])
    image = ax.imshow(values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=float(values.max()))
    for row, record in enumerate(records):
        for col, method in enumerate(METHODS):
            ax.text(col, row, f"{values[row,col]:.2f}", va="center", ha="center", fontsize=8,
                    color="white" if values[row,col] > values.max() * .64 else "#183153")
            if record["results"][method]["success"]:
                ax.add_patch(Rectangle((col-.49, row-.47), .98, .94, fill=False, edgecolor="#16836B", linewidth=1.2))
    ax.set(xticks=range(5), xticklabels=[NAMES[m].replace(" ", "\n", 1) for m in METHODS],
           yticks=range(n), yticklabels=[f"{r['case']['id'][-2:]}  {r['case']['band']} {r['case']['target_db']:+g} dB" for r in records])
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=8)
    for boundary in (5.5, 11.5, 17.5, 23.5, 29.5):
        ax.axhline(boundary, color="#526175", linewidth=.8)
    fig.colorbar(image, ax=ax, fraction=.035, pad=.03, label="절대 목표 오차 (dB)")
    fig.suptitle("전체 36개 사례의 최종 오차", fontsize=23, weight="bold", y=.97)
    fig.text(.22, .94, "각 칸의 숫자: 절대오차 · 초록 테두리: 성공 · 실패 사례도 모두 포함", fontsize=11)
    fig.text(.22, .025, "행은 사전 고정 순서이며, 6개 신호 계열을 가로선으로 구분했다.", fontsize=10)
    save(fig, "03_모든_사례", "전체 36개 × 5조건의 endpoint 오차. 사후 제외 없음.")

    # Descriptive first-match rules; these examples never change aggregate metrics.
    selections = [
        ("성공", next(r for r in records if r["case"]["band"] == "low" and not r["results"]["one_shot"]["success"] and r["results"]["feedback"]["success"])),
        ("실패", next(r for r in records if r["case"]["band"] == "high" and not r["results"]["feedback"]["success"])),
        ("큰_게인_이동", next(r for r in records if any(abs(s["params"]["gain_db"] - r["results"]["one_shot"]["steps"][0]["params"]["gain_db"]) >= 10 for s in r["results"]["feedback"]["steps"][1:]))),
    ]
    for index, (kind, record) in enumerate(selections, 4):
        case = record["case"]
        fig, axes = plt.subplots(1, 2, figsize=(16, 9))
        fig.subplots_adjust(left=.075, right=.97, top=.77, bottom=.2, wspace=.25)
        title = f"{case['id']} · {'저역' if case['band']=='low' else '고역'} 실제 에너지 {case['target_db']:+g} dB 목표"
        fig.text(.065, .93, title, fontsize=25, weight="bold", color="#183153")
        fig.text(.065, .865, f"{case['profile']} 합성 신호  |  코너 {record['results']['one_shot']['steps'][0]['params']['freq_hz']:g} Hz 고정", fontsize=16)
        axes[0].axhspan(case["target_db"]-.5, case["target_db"]+.5, color="#16836B", alpha=.12, label="성공 허용 범위 ±0.5 dB")
        axes[0].axhline(case["target_db"], color="#16836B", linestyle="--", linewidth=1.2)
        for method in CORE:
            steps = record["results"][method]["steps"]
            if method == "one_shot":
                axes[0].axhline(steps[0]["delta_db"], color=COLORS[method], linestyle=":", linewidth=2, label="One-shot 초기 결과 (추가 처리 없음)")
                axes[1].axhline(steps[0]["params"]["gain_db"], color=COLORS[method], linestyle=":", linewidth=2, label=NAMES[method])
            else:
                x = [s["stage"] for s in steps]
                for ax, y in ((axes[0], [s["delta_db"] for s in steps]), (axes[1], [s["params"]["gain_db"] for s in steps])):
                    ax.plot(x, y, "o-", color=COLORS[method], linewidth=2.3, markersize=7, label=NAMES[method])
                    for xx, yy in zip(x, y):
                        offset = (-10, -19) if method == "feedback" else (10, 10)
                        ax.annotate(f"{yy:.2f}", (xx, yy), xytext=offset, textcoords="offset points", ha="center", fontsize=10, color=COLORS[method])
        axes[0].set(ylabel="측정된 실제 대역 에너지 변화 (dB)", title="목표에 맞았는가? — 실제 소리의 측정값")
        axes[1].set(ylabel="EQ gain 파라미터 (dB)", title="무엇을 조정했는가? — 실제 적용한 노브 값")
        for ax in axes:
            ax.set(xlabel="추가 보정 단계 (0 = 공유한 3B 초기 예측)", xticks=range(4), xlim=(-.12, 3.12))
            ax.grid(alpha=.15)
            ax.legend(fontsize=10, loc="best")
        fig.text(.065, .09, "선이 끝난 지점이 실제 종료 단계다. 조기 성공 후의 값을 추가 실행한 것처럼 이어 그리지 않았다.", fontsize=11, color="#526175")
        fig.text(.065, .055, "표시 사례는 설명용 사후 선택이며, 전체 평균에는 모든 36개 사례가 포함된다. EQ gain과 실제 대역 변화량은 서로 다르다.", fontsize=11, color="#526175")
        save(fig, f"{index:02d}_{kind}_{case['id']}", title + f"; 설명용 {kind} 사례.")
    pdf.close()
    for filename in ("summary.csv", "cases.csv", "traces.csv", "audit.json", "plan.json", "model.json"):
        shutil.copyfile(source / filename, out / filename)
    (out / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    guide = "# 발표용 그림 사용 안내\n\n" + "\n".join(f"- [{m['file']}.png]({m['file']}.png): {m['caption']}" for m in manifest)
    guide += ("\n\nPNG: 300 dpi, 슬라이드 삽입용. SVG/PDF: 벡터 확대용. 한글 글꼴을 SVG path 및 PDF subset으로 보존했다.\n"
              "\n01은 핵심 3조건, 02는 빠짐없는 전체 5조건 비교다. 03에는 실패를 포함한 36개 사례가 모두 있다.\n"
              "\n04~06은 설명용으로 첫 저역 신규 성공, 첫 고역 실패, 첫 10 dB 이상 gain 이동 사례를 선택했다. 평균 집계에서 사례를 제외하지 않았다.\n"
              "\n점은 각 사례, 막대는 평균이다. 성공률은 평균오차로 판정하지 않고 개별 사례의 ±0.5 dB 기준으로 계산했다.\n"
              "\n주의: 고정 코너의 합성 신호 실험이다. 음악적 음질 개선 또는 Secant 대비 LLM 우위를 뜻하지 않는다.\n"
              "\nsource: data/feedback/paired_3b/results.json, summary.json. 원시 표와 audit/plan/model을 함께 포함했다.\n")
    (out / "README.md").write_text(guide, encoding="utf-8")
    archive = out.parent / "paired_3b_발표용_시각자료.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in out.iterdir():
            if path.is_file():
                package.write(path, arcname=path.name)
    print(json.dumps({"figures": len(manifest), "output": str(out), "archive": str(archive)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
