# DSP Feedback Loop 구현 및 비교 실험 보고서

- 실행일: 2026-11-02
- 발표 목표: 2026-11-30 학술제 구두 발표
- 저장소 기반: master / e3580a5. 이번 변경은 커밋·푸시하지 않았다.
- 결과: **실제 LLM-DSP 폐루프를 구현하고 6개 Smoke Test 및 36개 전체 평가를 실행했다. LLM Feedback의 평균 목표 오차는 소폭 감소했지만 성공률은 One-shot과 같았고, 단순 수치 보정보다 성능과 시간이 불리했다.**
- 기존 로컬 변경인 reports/2026-10-31-presentation-brief.md는 보존했다.

## 1. Research Objective

자연어 명령과 원본 오디오 특징으로 EQ를 한 번 예측하는 방식에 비해, 실제 DSP 처리 결과와 목표 오차를 반복적으로 제공받는 LLM이 더 정확한 대역 에너지 변화를 만들어내는지 평가한다.

검증 대상은 합성 오디오의 정량적 제어 목표다. 음질 개선, 음악적 취향, 전문가 대비 우위, 모든 음악/LLM으로의 일반화는 평가하지 않았다. 이전의 정답 EQ 숫자를 그대로 지시에 넣었던 12개 벤치마크와는 별도 실험이다. 이번 지시는 “저음을 3dB 줄여줘”와 같은 **측정할 에너지 변화 목표**만 요청하며, 정답 EQ 코너 주파수·게인 조합을 제공하지 않는다.

## 2. Proposed Method

### 2.1 기존 코드 분석과 재사용

기존 features.band_energy의 FFT 및 반개구간 bin 선택 규칙, proposed_model.build_user_content의 원본 특징·지시 프롬프트 구성, baseline_model의 실제 Qwen 추론·JSON 추출·스키마 검증, apply_effect.apply_predicted_effect의 EQ dispatcher를 재사용했다. 기존 EQ의 biquad와 TorchAudio lfilter를 그대로 실행한다.

기존 preprocess의 resample/mono/normalize 기능은 유지한다. 이번 데이터는 처음부터 지정 rate의 모노로 생성하므로 전처리나 결과 정규화는 추가하지 않았다. 기존 benchmark.py, studio.py, LoRA 학습·추론 경로와 UI 디자인을 변경하지 않았다.

### 2.2 측정 정의

모든 사례에서 대역 경계를 고정했다. 하한 포함, 상한 제외다.

| 대역 | 범위 |
|---|---|
| Low | [20, 250) Hz |
| Mid | [250, 4000) Hz |
| High | [4000, 20000) Hz |

같은 길이 N의 전체 신호에 대해 별도의 window 없이 rectangular FFT를 계산한다.

~~~text
E_band(x) = (2 / N²) × Σ_band |rFFT(x)|²
delta_db = 10 × log10(E_band(y) / E_band(x))
error_db = target_db - delta_db
~~~

선택한 대역은 DC와 Nyquist bin을 제외하므로 2/N² 스케일로 해당 대역의 절대 평균제곱 기여량을 얻는다. 원본/처리 신호에 같은 고정 스케일이 적용되어 변화량은 원시 FFT 대역 제곱합 비율과 같다. **전체 에너지에 대한 상대 비율이 아니다.** 기존 정규화 특징의 energy_frac는 원본 LLM 입력에만 쓰이며 목표 오차 계산에는 쓰이지 않는다.

파형과 측정은 float64를 사용한다. EQ 계수 설계는 기존 float32 코드를 재사용한 뒤 파형 dtype으로 변환된다. 시작 transient를 포함한 전체 길이를 측정하며 crop, 출력 gain compensation, 음량 정규화, EQ 누적 적용을 하지 않는다.

원본 목표 대역 에너지가 max(1e-12, 분석한 세 대역 에너지 합 × 1e-8) 이하면 측정 불안정 사례로 별도 실패 처리한다. 처리 후 목표 에너지가 1e-12 이하여도 dB를 임의의 epsilon으로 채우지 않고 실패로 기록한다. 보조 대역이 기준 이하인 경우 변화량은 None으로 남긴다. 입력/출력 peak ≥ 1이면 clipping 실패로 처리하며 감쇠하여 성공으로 바꾸지 않는다.

### 2.3 폐루프와 주요 API

~~~mermaid
flowchart TD
    X[원본 신호 x + 자연어 명령 + 목표] --> F[원본 특징 추출]
    F --> P[LLM 초기 파라미터 JSON]
    P --> V[스키마 및 범위 검사]
    V --> D[원본 x에 EQ 한 번 적용]
    D --> M[실제 절대 대역 에너지 변화 측정]
    M --> S{오차 ±0.5 dB 이내?}
    S -- 예 --> E[성공 종료]
    S -- 아니오 --> L{보정 3회 소진?}
    L -- 예 --> Z[목표 미달 기록]
    L -- 아니오 --> B[현재 파라미터 + DSP 변화량 + 오차 + 이력]
    B --> Q[LLM이 새 전체 JSON 생성]
    Q --> V
~~~

- EnergyTarget: 목표 대역과 실제 에너지 변화 dB. 효과 종류 low_shelf/high_shelf를 결정한다.
- FeedbackConfig: 최대 보정 3회, 허용 오차 0.5 dB, proposal별 추가 재시도 1회 등을 설정한다.
- absolute_band_energies: 기존 FFT 기반 band_energy를 재사용하여 절대 에너지로 환산한다.
- measure_candidate: 원본에 후보 EQ를 적용하고 대역 변화, signed error, peak, 대역 외 변화를 측정한다.
- run_one_shot: 원본 특징과 명령에 측정 목표·출력 제약을 덧붙여 실제 LLM 초기 출력을 생성하고 DSP를 실행한다.
- build_feedback_prompt: 원래 명령, 원본 특징, 직전 파라미터, 측정 변화량, 목표, signed error, 전체 이전 단계 요약을 포함한다.
- run_feedback: 전달받은 One-shot 결과를 복사하여 초기 출력을 재사용하고 실제 LLM의 수정 출력을 평가한다.
- FeedbackResult: 단계별 결과, 원시 모델 응답, validation 실패, DSP 시도, 소요 시간과 종료 원인을 보존한다.

각 proposal은 처음 시도 + 재시도 1회까지만 허용한다. 모델이 잘못된 JSON/효과/범위를 출력하면 검사 오류를 전달하지만, Python이 그 값을 고쳐서 유효 출력으로 만들지는 않는다. 재시도 후에도 무효면 실패로 종료한다.

최대 보정 3회는 **초기 1회에 추가되는 수**이므로 경로당 DSP 평가 예산은 최대 4회다. 오차가 허용 범위에 들어오면 즉시 종료한다. 후보는 항상 원본에 적용하며 직전 출력에 중첩하지 않는다. 최종 endpoint는 마지막 측정 상태다. 과거 최적 후보를 몰래 선택하지 않는다. 마지막 proposal이 무효이면 직전 측정값을 진단용 오차로 남기되 실행 결과는 실패다.

### 2.4 비교 모델과 공정성

| 모델 | 초기값 | 보정 |
|---|---|---|
| A — One-shot | 실제 LLM 출력 | 없음 |
| B — LLM Feedback | A의 동일 JSON·동일 측정 결과 | 실제 DSP 피드백을 읽은 Qwen이 새 JSON 생성 |
| C — Deterministic | A의 동일 JSON·동일 측정 결과 | gain_new = clip(gain_old + error_db, -24, 24) |

초기 모델 호출은 사례마다 한 번만 실행하며 A/B/C에 그 결과를 공유한다. C의 **보정**에는 LLM을 호출하지 않는다. B는 gain과 freq_hz를 바꿀 수 있고, C는 초기 freq_hz를 고정하고 gain만 수정한다. C는 별도 표기된 단순 제어기이며 B의 출력에 수치 보정을 섞지 않는다.

허용 효과는 목표에 대응하는 shelf 하나, gain 범위는 [-24,24] dB, 코너 주파수는 기존 스키마의 [20,20000] Hz이고 Nyquist 미만이어야 한다. 두 보정 방식에 같은 최대 DSP 평가 예산과 종료 기준을 적용한다. 실제 수행 횟수는 조기 종료·실패에 따라 다르다.

이번 연구는 목표 제어 절차를 비교하므로 structured EnergyTarget을 실험 설정에서 제공한다. 자유로운 한국어 지시에서 목표를 스스로 추출하는 능력은 별도 평가하지 않는다.

## 3. Experimental Setup

### 3.1 데이터와 사전 고정

- seed: 20261102.
- 44,100 Hz, 모노, 1.0/1.25/1.5초의 합성 파형.
- 저역 우세 / 중역 우세 / 고역 우세 / 균형 / 저역 경계 부근 / 고역 경계 부근의 6개 계열.
- 계열마다 low -3, -6, +3, +6 dB 및 high -3, +3 dB의 6조건.
- 총 36개이며 모든 파형의 주파수·위상·진폭 비율·noise seed를 다르게 생성했다.
- 신호 합성에 고정 scale 0.35를 사용하고 표준편차 0.0015의 잡음을 추가한다. 후보 출력은 재정규화하지 않는다.
- 정답 EQ gain/frequency를 모델에 제공하지 않는다.
- model inference 전에 manifest.json에 전체 사례와 목표, 설정, system prompt, 코드 hash를 기록했다.
- Smoke는 전체 manifest에서 각 계열의 정해 둔 한 사례씩 총 6개를 선택했다. 전체 결과는 36개 전부이며 실패를 제외하거나 사후 유리한 사례를 골라 집계하지 않았다.

Smoke 실행 후 DSP 실패 시도의 기록·횟수 집계를 보강하고 코드 hash 기록을 추가했다. 데이터·목표·모델 프롬프트·제어 규칙은 바꾸지 않았다. Smoke의 6개 사례는 전체 실험에 포함되므로 합쳐서 42개의 독립 평가라고 부르지 않는다.

### 3.2 실행 환경

- 모델: Qwen/Qwen2.5-0.5B-Instruct.
- 모델 revision: 7ae557604adf67be50417f59c2c2f167def9a775.
- 추가 학습 없음. 기존 adapter를 사용하지 않은 frozen 기반 모델이다.
- greedy decoding, max_new_tokens=128. 원시 prompt/response와 retry를 모두 저장했다.
- Python 3.11.18, Torch 2.8.0+cpu, Transformers 4.57.6.
- 실제 device: cpu, CPU threads=4.
- Windows build: Windows-10-10.0.26200-SP0; processor 식별: Intel64 Family 6 Model 198 Stepping 2, GenuineIntel.
- 요청문은 RTX 3080 Ti 환경을 언급했지만 실제 사전 점검에는 RTX 5090이 표시되었으며 다른 프로세스가 사용 중이었다. 기존 CPU PyTorch 환경을 그대로 사용했고 GPU 환경·다른 작업을 변경하지 않았다. 아래 시간은 GPU 추론 시간이 아니다.
- 모델 로딩 1.990초는 사례별 시간에서 제외하고 별도 기록했다.
- 전체 실험 wall time 794.62초: 공유 초기 추론, 보정, 원시 데이터·오디오 저장을 포함하고 최종 그래프 생성은 제외한다.

### 3.3 실행 명령

PowerShell에서 저장소 루트를 기준으로 실행했다.

~~~powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:HF_HOME=Join-Path (Get-Location) '.tools\huggingface'
$env:HF_HUB_OFFLINE='1'

.venv311\Scripts\python.exe -m pytest -q
.venv311\Scripts\python.exe -m pytest -m integration -q

.venv311\Scripts\python.exe -u scripts\benchmark_feedback.py --smoke --output data\feedback\smoke
.venv311\Scripts\python.exe -u scripts\benchmark_feedback.py --output data\feedback\experiment
.venv311\Scripts\python.exe scripts\analyze_feedback.py
.venv311\Scripts\python.exe scripts\audit_feedback.py
~~~

동일 경로의 기존 manifest를 덮어쓰지 않으므로 재실행은 새 --output 경로를 지정한다. analyze/audit에도 같은 --output을 넘긴다.

### 3.4 테스트·독립 검산

- 최종 기본 테스트: **199 passed**, 13 integration deselected.
- 최종 실제 모델 통합 테스트: **13 passed**, 기본 199 deselected.
- 새 일반 테스트 18개는 알려진 사인파의 절대 에너지, scale 변화의 power dB, gain과 대역 변화의 차이, 원본 재적용, 동일 초기값, 조기 종료, retry 상한, 무효 효과/범위, clipping, 작은 에너지, DSP 예외 기록과 budget, 고정 데이터 및 실패 분모를 검증한다.
- 추가된 실제 Qwen 통합 테스트는 통제한 초기 후보 뒤에 실제 모델이 측정 피드백을 받는지 확인한다. 성능 향상을 테스트의 통과 조건으로 강제하지 않았다.
- 실험 사후 NumPy FFT로 저장된 **266개 단계**의 변화량·오차를 독립 검산했다. 여기에는 각 모델 기록에 복제된 공유 초기 상태도 포함된다.
- 사례별 A/B/C의 초기 상태·호출 기록이 동일함을 검증했다.
- 실제 feedback prompt **103개**에 직전 측정치와 파라미터가 정확히 들어 있음을 대조했다.
- manifest에 저장한 실행 소스 hash를 대조했다.
- WAV **144개** 재로드, rate·길이·유한한 수치 확인. 저장된 처리 단계의 최대 peak는 약 0.681576으로 clipping 사례는 없었다.
- PNG **8개** 형식·크기 확인. 주요 그래프를 직접 시각 검토했다.
- TorchAudio API 변경 예고와 PEFT 기존 config 관련 warning은 있었으나 테스트 실패는 없었다.
- 이번 실행은 UI/Logic/Reverb 확장 실험을 포함하지 않는다.

## 4. Experimental Results

### 4.1 전체 36개 사례

오차는 목표 dB와 실제 측정 dB의 절대 차이다. 표준편차는 모집단 방식(ddof=0)으로 계산했다.

| 모델 | MAE (dB) | 중앙값 (dB) | 표준편차 (dB) | 성공 | 실패율 | 평균 추가 DSP 보정 횟수 |
|---|---:|---:|---:|---:|---:|---:|
| A — One-shot | 16.499 | 19.499968 | 10.989 | 1/36 (2.78%) | 97.22% | 0.000 |
| B — LLM Feedback | 16.416 | 18.000014 | 10.966 | 1/36 (2.78%) | 97.22% | 2.750 |
| C — Deterministic | 0.998 | 0.000068 | 1.411 | 24/36 (66.67%) | 33.33% | 1.639 |

모든 방식에서 측정 가능한 endpoint는 36/36개였다. B의 두 무효 수정 사례는 마지막 정상 측정값을 MAE에 포함하되 성공으로 세지 않았다. 일반적으로 초기 측정 자체가 불가능하면 MAE에서 제외하고 coverage를 별도 표시하며, 성공률·실패율의 분모에서는 제외하지 않는다.

B는 A보다 평균 절대오차가 **0.083334 dB (0.505%) 감소**했다. 그러나 새롭게 성공한 사례는 없었고, 성공한 1개는 초기 One-shot에서 이미 성공한 case-31이었다. 따라서 성공률 개선을 관찰하지 못했다.

B의 최종 오차가 A보다 0.1 dB 이상 줄어든 사례는 1개, 0.1 dB 이상 악화한 사례는 0개, 나머지 35개는 0.1 dB 미만 차이다. 원시 집계의 improved_cases=2는 1e-6 dB 기준이며, 그중 case-25의 약 0.0000118 dB 변화는 실질적인 개선으로 해석하지 않는다. 0.1 dB 구분은 사후 설명용이며 사전 정의된 성공 기준은 ±0.5 dB다.

### 4.2 시간과 평가 예산

단위는 열 이름과 같다. 모든 모델의 total은 공유 초기 비용을 각 방식의 독립 실행 비용처럼 포함한다. 실제 초기 추론을 세 번 수행한 것은 아니다.

| 모델 | 초기 LLM (seconds) | 추가 feedback LLM (seconds) | 누적 DSP+측정 (ms) | 전체 처리 (seconds/case) |
|---|---:|---:|---:|---:|
| A — One-shot | 4.191 | 0.000 | 4.239 | 4.204 |
| B — LLM Feedback | 4.191 | 17.801 | 16.596 | 22.017 |
| C — Deterministic | 4.191 | 0.000 | 9.856 | 4.210 |

B의 평균 추가 처리 비용은 A 대비 17.813초이며, C의 추가 비용은 약 5.706 ms다. 원본 특징 구성과 loop overhead는 total에 포함된다. 표의 DSP 시간은 후보 적용·대역 측정을 묶은 값이다. 파일 저장과 그래프 생성은 사례별 total에 포함되지 않는다.

평균 DSP 평가 수(초기 포함)는 A 1.000, B 3.750, C 2.639였다. B는 case-31의 조기 성공과 두 proposal 실패로 평균 추가 보정 횟수가 3보다 작았다.

### 4.3 대역별 결과와 대역 외 변화

대역 외 변화는 목표가 아닌 두 대역의 절대 변화 dB 평균을 사례별 계산한 뒤 평균했다. 작은 에너지로 측정 불가능한 보조 대역은 제외한다. 이번 36개에서는 세 대역 모두 측정 가능했다.

| 목표 대역 | 모델 | 사례 수 | MAE (dB) | 성공률 | 대역 외 평균 절대 변화 (dB) |
|---|---|---:|---:|---:|---:|
| low | A — One-shot | 24 | 23.249989 | 4.17% | 23.236027 |
| low | B — LLM Feedback | 24 | 23.124988 | 4.17% | 23.111299 |
| low | C — Deterministic | 24 | 0.000047 | 100.00% | 4.499146 |
| high | A — One-shot | 12 | 2.998506 | 0.00% | 0.000077 |
| high | B — LLM Feedback | 12 | 2.998506 | 0.00% | 0.000077 |
| high | C — Deterministic | 12 | 2.993208 | 0.00% | 0.000054 |

C는 low 목표 24개 전부를 달성했지만 high 12개에서는 모두 실패했다. 또한 low에서 대역 외 변화가 평균 약 4.499 dB로 남았다. **목표 대역을 맞췄다는 사실이 나머지 소리를 보존했다는 뜻은 아니다.**

기존 endpoint에 성공 threshold만 ±0.25/0.5/1.0 dB로 바꾸어 재분류한 결과, A/B는 모두 2.78%, C는 모두 66.67%였다. 다른 tolerance로 폐루프를 다시 실행한 결과는 아니다.

### 4.4 실패·부분 성공 분석

1. **초기 경계값 편중:** 36개 전부 freq_hz=20000을 출력했다. low 23개와 high 12개는 gain=-24 dB, low 1개는 gain=-6 dB였다. 초기 predictor가 적절한 corner/gain을 고르는 데 실패한 문제가 크다.
2. **피드백 정체:** 유효한 B 수정에서도 코너 주파수는 전부 20000 Hz에 머물렀다. 대부분 gain도 같은 값 또는 거의 같은 값으로 반복됐다.
3. **부분 개선 — case-12:** low 목표 -3 dB에서 초기 gain=-24, delta≈-24.000034, error≈+21.000034였다. B가 gain=-21로 바꾸어 error≈+18.000021로 줄였지만 이후 같은 값을 반복했다. 개선은 있었지만 목표에 도달하지 못했다.
4. **범위 위반 — case-20/26:** 각 사례에서 gain=-26 dB를 처음 시도와 재시도 모두 출력했다. JSON 문법은 유효했지만 범위 검증에서 거절했다. 총 4개 무효 proposal, 2개 운영 실패 사례다. 값 clamp나 정답 대체로 통과시키지 않았다.
5. **B 종료 원인:** 목표 초기 달성 1개, 최대 보정 소진 33개, 무효 수정 출력 2개.
6. **C 성공 — case-00:** low 목표 -3 dB에서 gain=-24 → 약 -3.000006으로 한 번 보정하여 실제 대역 오차를 약 0.000006 dB로 줄였다.
7. **C 실패 — case-04:** high 목표 -3 dB인데 코너 20000 Hz에서 실제 변화는 약 -0.018148 dB였다. gain=-24가 이미 하한이므로 단위 오차 보정은 다시 -24로 제한되었다. C는 코너를 바꾸지 않아 해결하지 못했다.
8. **초기 성공 — case-31:** low 목표 -6 dB에서 처음부터 약 -5.999989 dB를 측정했다. A/B/C 모두 성공하며 B/C 추가 보정은 0회다.

가령 -24 dB low shelf의 코너가 20 kHz이면 Low뿐 아니라 Mid/High의 상당 부분도 바뀐다. C의 낮은 low-target 오차와 큰 대역 외 변화는 이런 초기 구조의 결과다. 모델이 왜 특정 숫자를 출력했는지는 원시 응답만으로 내부 인지 과정을 단정하지 않는다.

### 4.5 시각자료와 원시 결과

| 자료 | 파일 |
|---|---|
| 목표 오차 비교, mean·SD·개별 점 | [error_comparison.png](../data/feedback/experiment/figures/error_comparison.png) |
| 모든 사례의 단계별 오차 | [error_trajectories.png](../data/feedback/experiment/figures/error_trajectories.png) |
| 모든 사례의 단계별 EQ gain | [gain_trajectories.png](../data/feedback/experiment/figures/gain_trajectories.png) |
| 사례별 최종 오차 heatmap | [case_errors.png](../data/feedback/experiment/figures/case_errors.png) |
| 성공률·처리 시간 | [success_time.png](../data/feedback/experiment/figures/success_time.png) |
| 원본·최종 후보 스펙트럼 | [spectra.png](../data/feedback/experiment/figures/spectra.png) |
| 실제 EQ impulse response의 주파수 응답 | [eq_responses.png](../data/feedback/experiment/figures/eq_responses.png) |
| 성공·부분 개선·실패 개별 과정 | [case_studies.png](../data/feedback/experiment/figures/case_studies.png) |

case_studies는 사후 설명용으로 “첫 C 성공, 첫 B 0.1 dB 이상 개선, 첫 C 실패” 규칙을 적용하여 case-00/12/04를 선택했다. 어떤 사례도 전체 집계에서 제외하지 않았다. One-shot 가로선은 초기 결과를 보여주는 reference이며 추가 DSP 평가를 한 것처럼 표시한 것이 아니다.

원시 데이터는 [data/feedback/experiment](../data/feedback/experiment/)에 있다.

- manifest.json: 생성 조건·목표·설정·system prompt·코드 hash.
- results.json: 원시 LLM prompt/response/retry, 모든 단계, 파라미터, 에너지, 시간, 실패 원인.
- cases.csv: 36사례 × 3모델 = 108행의 최종 비교.
- traces.csv: 모든 단계의 dB 변화·오차·gain/frequency·peak.
- summary.json/csv: 집계.
- metadata.json: 실제 환경, revision, 시간, manifest hash.
- analysis.json: 대역별 분석·초기값 분포·사례 선택 규칙.
- audit.json: 독립 NumPy FFT·초기값·prompt·산출물 검산 결과.
- audio/: 원본 및 각 방식의 마지막 측정 후보 FLOAT WAV. 실패한 수정 proposal 대신 직전 측정 상태를 저장한 경우에도 실패 상태는 유지된다.

Manifest SHA256: 702208702d191e4312e7d8df995acd190cfca62d569fcb154634658bb6f61f94

## 5. Discussion

### 연구 질문에 대한 답

실제 DSP 측정값을 LLM으로 되돌리는 폐루프는 구현되었으며, 실제 모델이 피드백을 읽고 수정 JSON을 생성했다. 그러나 **이번 Qwen 0.5B·프롬프트·3회 예산에서는 안정적인 목표 추적을 달성하지 못했다.** 평균 오차는 약 0.083 dB만 감소했고 성공률은 같았으며, 약 17.8초의 추가 추론 비용이 들었다.

C는 low에서 훨씬 좋은 제어 결과와 작은 보정 비용을 보였다. 이는 이 정량 목표의 일부가 단순 수치 피드백으로 잘 해결될 수 있음을 보여준다. LLM이 수치 제어기보다 추가적인 이점을 준다는 주장을 뒷받침하지 않는다.

다만 C도 high에서 실패했고 대역 외 변화가 컸다. 따라서 “C가 좋은 믹싱을 수행했다”는 결론도 맞지 않는다. 코너 주파수와 대역 외 보존을 함께 다루는 후속 비교가 필요하다.

최대 보정 횟수에 도달한 것을 수렴이라고 부르지 않는다. 출력이 정체하거나 일시적으로 좋아졌다 나빠지는 경우도 남겼다. 이번 결과를 개선시키기 위해 사후 유리한 사례만 선택하거나 성공률 분모를 바꾸지 않았다.

### 추가·수정 파일과 연결 방법

| 구분 | 파일 | 역할 |
|---|---|---|
| 추가 | src/llm_music/feedback.py | 측정, 실제 LLM 폐루프, 독립 수치 제어기, 이력·실패 기록 |
| 추가 | scripts/benchmark_feedback.py | 6/36 사례 생성·사전 manifest·paired 실행·CSV/JSON/WAV·7개 기본 그래프 |
| 추가 | scripts/analyze_feedback.py | 대역별·실패 분석과 8번째 사례 연구 그래프 |
| 추가 | scripts/audit_feedback.py | NumPy FFT 및 실제 feedback 내용·동일 초기값·산출물 검산 |
| 추가 | tests/test_feedback.py | 측정·루프·예외·실제 모델 통합 테스트 |
| 추가 | tests/test_benchmark_feedback.py | 사례 생성 고정·다양성·실패 분모 검증 |
| 추가 | reports/feedback-experiment.md | 본 보고서 |
| 수정 | src/llm_music/baseline_model.py | effect가 list/dict 등일 때 검증 함수가 TypeError 대신 False를 반환하도록 string 검사 |
| 수정 | README.md | API·실험·검산 재현 안내 |
| 수정 | .gitignore | 재생성 가능한 data/feedback/ 산출물 제외 |

기존 호출부는 바꿀 필요가 없다. 새 API를 사용할 때 원본 mono Tensor와 sample_rate, 자연어 명령, EnergyTarget을 전달한다.

~~~python
from llm_music.feedback import EnergyTarget, FeedbackConfig, run_one_shot, run_feedback

config = FeedbackConfig(max_corrections=3, tolerance_db=0.5, max_retries=1)
initial = run_one_shot(x, 44100, "저음을 3dB 줄여줘", EnergyTarget("low", -3), config)
feedback = run_feedback(x, 44100, initial)
numeric = run_feedback(x, 44100, initial, method="deterministic")

# 실제 출력이 필요하면 마지막 측정 후보를 원본에 적용한다.
# failure_reason/success를 반드시 함께 확인한다.
if feedback.steps:
    from llm_music.apply_effect import apply_predicted_effect
    y = apply_predicted_effect(x, 44100, feedback.steps[-1]["params"])
~~~

실제 기준 모델을 바꾸거나 기존 LoRA adapter를 실험하려면 generate_fn을 교체할 수 있다. 이번 결과는 그런 추가 실험을 포함하지 않는다. UI, Reverb, Logic/DAW 코드 확장은 하지 않았다.

## 6. Limitations

1. **모델·프롬프트 범위:** 작은 frozen Qwen 한 개, 고정된 프롬프트 하나의 결과다. 초기 출력이 주파수 상한에 편중되었다. 모든 LLM feedback 방법이 실패한다는 일반 결론은 아니다.
2. **데이터 범위:** 합성 신호 36개, 6개 계열, 한 seed다. 예측용 학습 데이터셋을 만든 실험이 아니며 여러 seed 재현·실제 음악 평가는 남았다.
3. **목표의 단순화:** 대역·목표 dB를 structured metadata로 제공했다. 한국어 의미 해석의 정확도를 따로 측정하지 않는다.
4. **제어 자유도 차이:** B는 corner+gain, C는 gain만 변경한다. 같은 DSP 평가 상한을 썼지만 완전히 같은 최적화 공간은 아니다.
5. **초기값 퇴화:** 거의 모든 초기 gain=-24/corner=20k였다. 저역 목표는 C가 전체 레벨을 바꾸는 것처럼 쉽게 맞추는 반면, 고역 목표는 고정 corner 때문에 조절 여지가 작았다.
6. **대역 외 목적 미포함:** 대역 외 변화는 측정했지만 성공 판정의 추가 제약으로 두지는 않았다. 다른 대역까지 바뀐 성공 사례를 음악적 성공으로 해석하지 않는다.
7. **시간 범위:** CPU wall-clock 한 번의 관측이며 외부 시스템 부하를 완전히 통제한 GPU 성능 벤치마크가 아니다. smoke는 통합 테스트와 일부 동시 실행되었으므로 시간 비교는 단독 수행한 전체 36개 실행 값을 사용한다.
8. **수치 및 신호 조건:** 고정 FFT 대역과 전체 길이, filter 시작 transient를 포함했다. 저역 에너지가 적거나 실제 음악의 시간 변화가 큰 경우를 별도 검증해야 한다.
9. **통계:** 표준편차·중앙값·paired 사례를 제공했으나 유의성 검정과 신뢰구간을 산출하지 않았다. 작은 평균 감소를 유의미한 연구 우위라고 주장하지 않는다.
10. **분석 선택:** 0.1 dB 설명 구분과 사례 연구 그림은 사후 분석이다. 주 지표는 사전 고정한 ±0.5 dB 성공률과 마지막 상태 오차다.
11. **재현 저장 범위:** 코드와 보고서는 작업 트리에 있고 생성 WAV·원시 JSON·그래프는 .gitignore된 로컬 data/feedback/에 있다. 자동 커밋·푸시는 하지 않았으므로 공유 시 필요한 산출물은 별도로 포함해야 한다.

## 7. Conclusion & Future Work

### 완료

- EQ 측정과 실제 LLM feedback을 연결한 폐루프 구현.
- 동일한 초기 예측을 공유하는 One-shot/B/C 비교.
- JSON·범위·작은 에너지·클리핑·재시도·최대 횟수·조기 종료 처리.
- 기본 199개 및 실제 모델 통합 13개 테스트 통과.
- Smoke 6개 및 전체 36개 사례의 실제 추론·DSP 실행.
- 단계별 원시 결과, CSV/JSON, WAV 144개, PNG 8개 저장.
- 실제 prompt 103개 및 NumPy FFT 266단계 대조.
- 개선이 작고 수치 보정보다 불리했던 결과와 원인 보고.

### 미완료·후속 과제

- 여러 seed 반복, 실제 음악·청취 평가, 통계적 불확실성 평가.
- 더 큰 모델 또는 명확한 측정 피드백 예제로 학습한 모델.
- 프롬프트 단순화·feedback history 구성 ablation. 새 조건은 별도 manifest로 실험하고 현재 결과를 덮어쓰지 않아야 한다.
- corner 주파수 선택을 안정화한 초기 예측과 그 조건에서의 재비교.
- gain과 corner를 함께 조정하는 결정론적 수치 최적화 기준선.
- 목표 대역 오차와 대역 외 변화·peak를 함께 고려하는 다목적 평가.
- 필요할 경우 더 긴 보정 예산과 초기값 민감도 실험.
- UI·Reverb·DAW 연동은 요청 범위에서 제외하여 미구현으로 남겼다.

**발표용 결론:** “실제 DSP 피드백을 LLM에 제공하는 반복 EQ 제어 시스템을 구현하고, 동일 초기값의 합성 신호 36사례로 평가했다. 현재 0.5B 모델 설정에서는 평균 오차 감소가 작고 성공률 개선이 없었으며, 단순 수치 보정이 더 높은 목표 달성률과 낮은 보정 비용을 보였다. 따라서 LLM의 추가 이점을 주장하려면 초기 파라미터 선택과 수치 추론, 대역 외 보존에 대한 후속 검증이 필요하다.”
