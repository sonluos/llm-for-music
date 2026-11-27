"""Build an A1 research poster from the recorded paired 3B experiment."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.tools/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np


def main():
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                         'pdf.fonttype': 42, 'font.size': 23})
    source = ROOT / 'data/feedback/paired_3b'
    summary = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    records = json.loads((source / 'results.json').read_text(encoding='utf-8'))
    assert len(records) == 36
    for method, row in summary.items():
        assert sum(r['results'][method]['success'] for r in records) == row['successes']
        assert np.isclose(np.mean([abs(r['results'][method]['final_error_db']) for r in records]), row['mae_db'])
    navy, gray, orange, green = '#183153', '#526175', '#E98700', '#16836B'
    fig = plt.figure(figsize=(594/25.4, 841/25.4), facecolor='white')

    def text(x, y, value, size=23, color=navy, weight='normal', **kw):
        return fig.text(x, y, value, fontsize=size, color=color, weight=weight,
                        va='top', linespacing=kw.pop('linespacing', 1.55), **kw)

    def box(x, y, w, h, title):
        fig.patches.append(Rectangle((x, y), w, h, transform=fig.transFigure,
                                     fc='#F8FAFC', ec='#CAD3DF', lw=1.2, zorder=-2))
        fig.patches.append(Rectangle((x, y+h-.025), w, .025, transform=fig.transFigure,
                                     fc=navy, ec='none', zorder=-1))
        text(x+.012, y+h-.004, title, 26, 'white', 'bold')

    text(.04, .974, '고려대학교  |  응용수리과학부', 24, weight='bold')
    text(.96, .974, '학술제 2026 · 2026.11.30', 23, ha='right')
    text(.5, .947, '자연어 기반 음향 효과 제어', 48, weight='bold', ha='center')
    text(.5, .919, 'DSP 피드백을 이용한 LLM의 반복적 EQ 파라미터 보정', 30, ha='center')
    text(.5, .897, 'Natural Language–Based Audio Effects Control with DSP Feedback', 24, gray, ha='center')
    text(.5, .877, '손우진 · 고려대학교 응용수리과학부', 25, weight='bold', ha='center')
    fig.patches.append(Rectangle((.04,.811),.92,.048,transform=fig.transFigure,fc='#FFF3DD',ec='none',zorder=-1))
    reduction = 100*(1-summary['feedback']['mae_db']/summary['one_shot']['mae_db'])
    text(.5,.852,f'동일 3B 초기 예측에서, DSP 피드백으로 평균 목표 오차 {reduction:.1f}% 감소',30,orange,'bold',ha='center')
    text(.5,.831,'목표 달성 2/36 → 24/36  |  수치 Secant: 36/36으로 가장 정확',25,navy,ha='center')

    box(.04,.605,.35,.192,'01. 연구 목적 · 실험 설정')
    text(.053,.762,'처리 결과를 측정해 LLM에 제공하면\n한 번만 예측할 때보다 목표에 가까워지는가?',24,weight='bold')
    text(.053,.720,'• 모델: Qwen2.5-3B-Instruct, greedy 추론\n• 합성 신호 6계열 × 목표 6종 = 36사례\n• 44.1 kHz · 모노 · 1–1.5초 · 고정 seed\n• Low 목표: -5 / -2 / +2 / +5 dB\n• High 목표: -4 / +4 dB\n• Shelf 코너: Low 150 / High 6000 Hz\n• gain 범위: -24~+24 dB\n• GPU: RTX 5090 · FP16 · 실험일 2026.11.03',21)

    box(.405,.605,.555,.192,'02. 제안 방법 · 공정한 비교')
    nodes=[(.425,'자연어 명령\n+ 원본 특징'),(.597,'동일 3B\nEQ JSON'),(.769,'원본에 EQ\n적용 · 측정')]
    for x,label in nodes:
        fig.patches.append(Rectangle((x,.720),.15,.045,transform=fig.transFigure,fc='#E9EDF7',ec='#A1AEC0',zorder=-1))
        text(x+.075,.755,label,23,ha='center')
    for x1,x2 in [(.575,.593),(.747,.765)]:
        fig.add_artist(FancyArrowPatch((x1,.741),(x2,.741),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=23,color=navy,lw=2))
    fig.add_artist(FancyArrowPatch((.846,.718),(.672,.718),connectionstyle='arc3,rad=-.38',transform=fig.transFigure,arrowstyle='-|>',mutation_scale=22,color=orange,lw=2.5))
    text(.69,.697,'実測'.replace('実測','실측 변화량 · 오차 · 이력 → LLM 재예측'),21,orange,ha='center')
    text(.42,.674,'• 초기 예측은 사례당 실제 3B 호출 1회, 모든 조건이 공유\n• 최대 추가 보정 3회; 허용 오차 도달 시 조기 종료\n• 매번 원본에 새 EQ 적용; 누적 처리·자동 정규화 없음\n• JSON·파라미터 범위·클리핑 검사; 마지막 결과로 판정',21)

    box(.04,.507,.92,.086,'03. 평가 기준: EQ gain과 실제 에너지 변화는 다르다')
    text(.055,.561,'ΔdB = 10 log10(E처리 / E원본)     |     error = 목표 ΔdB - 측정 ΔdB',28,weight='bold')
    text(.055,.540,'E는 동일 FFT 조건의 절대 대역 에너지. Low [20,250), Mid [250,4000), High [4000,20000) Hz.',21)
    text(.055,.523,'성공: 유효 출력·측정·클리핑 검사 통과 + |error| ≤ 0.5 dB.  실패 사례도 전체 36개에 포함.',21)

    box(.04,.257,.92,.238,'04. 실험 결과 · 같은 초기값에서 비교')
    core=['one_shot','feedback','numeric_secant']
    colors=['#4361EE',orange,green]
    names=['3B\nOne-shot','3B\nDSP Feedback','수치\nSecant']
    for rect,key,ylabel,title in [([.095,.353,.35,.092],'mae_db','평균 절대 목표 오차 (dB)','평균 목표 오차 ↓'),([.575,.353,.33,.092],'success_pct','성공률 (%)','목표 달성률 ↑')]:
        ax=fig.add_axes(rect)
        vals=[summary[m][key] for m in core]
        ax.bar(range(3), vals, color=colors, width=.57)
        ax.set_xticks(range(3),names,fontsize=20)
        ax.set_ylabel(ylabel,fontsize=21)
        ax.set_title(title,fontsize=25,pad=22)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,1.85 if key=='mae_db' else 122)
        ax.tick_params(labelsize=19)
        ax.yaxis.grid(alpha=.15); ax.set_axisbelow(True)
        for i,v in enumerate(vals):
            label=f'{v:.3f}' if key=='mae_db' else f'{v:.1f}%\n({summary[core[i]]["successes"]}/36)'
            ax.text(i,v+(.045 if key=='mae_db' else 2),label,ha='center',va='bottom',fontsize=22,weight='bold',linespacing=1.1)
    ax=fig.add_axes([.062,.268,.877,.052]); ax.axis('off')
    allmethods=['one_shot','blind_revision','feedback','numeric_unit','numeric_secant']
    labels=['3B One-shot','3B 측정 없는 재수정','3B DSP Feedback','수치 Unit-step','수치 Secant']
    cells=[[label,f'{summary[m]["mae_db"]:.3f}',f'{summary[m]["successes"]}/36',f'{summary[m]["corrections"]:.2f}',f'{summary[m]["seconds"]:.3f}'] for m,label in zip(allmethods,labels)]
    table=ax.table(cellText=cells,colLabels=['조건','MAE (dB)','성공','평균 추가 보정','시간 (초/사례)'],cellLoc='center',colWidths=[.35,.15,.14,.18,.18],bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(18)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#D3DCE6');cell.set_linewidth(.5)
        if row==0: cell.set_facecolor('#E4EAF3');cell.set_text_props(weight='bold')
        elif row==3: cell.set_facecolor('#FFF3DD')

    box(.04,.104,.48,.141,'05. 보정 사례 · 실제 대역 변화량')
    ax=fig.add_axes([.102,.143,.375,.059])
    rec=next(r for r in records if r['case']['id']=='paired-03')
    ax.axhspan(4.5,5.5,color=green,alpha=.12)
    ax.axhline(5,color=green,ls='--',lw=1.3)
    for m,c in [('feedback',orange),('numeric_secant',green)]:
        steps=rec['results'][m]['steps']
        ax.plot([s['stage'] for s in steps],[s['delta_db'] for s in steps],'o-',c=c,lw=2.5,label='3B Feedback' if m=='feedback' else '수치 Secant')
    ax.set(xticks=[0,1],xlabel='추가 보정 횟수',ylabel='실제 변화 (dB)',ylim=(3.6,5.65))
    ax.tick_params(labelsize=18);ax.xaxis.label.set_size(19);ax.yaxis.label.set_size(19)
    ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower right',fontsize=16)
    text(.055,.211,'저역 +5 dB 목표: gain +5 → +6, 실제 변화 +3.828 → +4.645 dB',19)
    text(.055,.122,'paired-03: 오차 1.172 → 0.355 dB, 1회 보정 후 성공.\n설명용 사후 선택 사례이며 평균에는 전체 36개를 포함.',17,linespacing=1.25)

    box(.535,.104,.425,.141,'06. 해석 · 한계 · 향후 연구')
    text(.549,.212,'측정 피드백은 이번 조건에서 유효했다.',23,weight='bold')
    text(.549,.195,'• 측정 없는 반복은 개선 없음; 피드백 34사례 개선\n• 피드백 실패 12/36: 최대 3회 후 목표 미달\n• 수치 Secant가 더 정확하고 추가 추론 비용 없음\n• 시간은 초기 LLM 포함, 모델 로드 시간 제외',18,linespacing=1.3)
    text(.549,.151,'한계: 합성 신호·고정 코너·단일 초기 프롬프트.\n초기 모델은 36/36에서 gain = 요청 dB를 출력.\n실제 음악 음질·주관적 선호·일반적 우위는 미검증.\n향후: 실제 음악, 복수 프롬프트·seed, 다중 대역 제어.',18,linespacing=1.25)

    text(.04,.084,'결론  |  실제 DSP 결과를 받은 3B는 One-shot보다 목표 오차를 줄였지만,',26,weight='bold')
    text(.04,.066,'              이번 단일 gain 제어에서는 수치 보정이 정확도·처리 시간에서 더 우수했다.',26,weight='bold')
    text(.04,.042,'자료: data/feedback/paired_3b/{plan,results,summary,audit}.json  ·  전체 36사례 / 원시 JSON·CSV 보존',17,gray)
    text(.04,.030,'기반 모델: Qwen2.5-3B-Instruct  |  Python · PyTorch · Transformers · Biquad EQ · FFT',17,gray)
    text(.04,.018,'코드: https://github.com/sonluos/llm-for-music  |  보고서: reports/feedback-paired-3b.md',17,gray)
    out=ROOT/'poster'/'자연어 기반 음향 효과 제어 연구 포스터_실험결과 반영'
    fig.savefig(out.with_suffix('.pdf'),metadata={'Title':'자연어 기반 음향 효과 제어 — DSP 피드백 실험 결과','Author':'손우진','Subject':'Paired Qwen2.5-3B DSP feedback study; 36 synthetic cases'})
    fig.savefig(out.with_suffix('.png'),dpi=150)
    plt.close(fig)
    print(json.dumps({'pdf':str(out.with_suffix('.pdf')),'preview':str(out.with_suffix('.png')),'size':'A1 portrait, 594 x 841 mm'},ensure_ascii=True))


if __name__=='__main__':
    main()
