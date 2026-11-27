# LLM DSP Feedback 통제 후속 실험

기준일: 2026-11-02. 기존 실패 결과는 reports/feedback-experiment.md에 그대로 보존했다. 이번에는 초기값·프롬프트·모델 규모·독립 시험을 순서대로 검증했다. 커밋·푸시는 하지 않았다.

**핵심 결과:** 3B의 측정 피드백 제어는 독립 시험 36개에서 단순 초기 설정 대비 평균 오차를 **1.517 → 0.883 dB (41.8% 감소)**로 줄였고, 성공을 **2/36 → 24/36**으로 늘렸다. 그러나 수치 Unit-step은 29/36, Secant는 36/36으로 더 좋았다.

**비교 기준의 주의점:** 이번 초기 설정은 “고정 코너에 요청 dB를 그대로 gain으로 설정”하는 통제 조건이다. 원래의 자유로운 LLM One-shot 예측과 동일하지 않다. 따라서 이 결과를 원래 시스템의 LLM One-shot 대비 3B Feedback의 우위로 표현해서는 안 된다.

## 1. Research Objective

이전 실험에서 Qwen 0.5B가 모든 코너를 20 kHz로 고르고 대부분 gain=-24 dB를 출력하여 목표 추적에 실패했다. 피드백 알고리즘 이전의 초기 선택 오류와, 실제 피드백을 읽고 gain을 보정하는 능력을 분리하는 것이 후속 실험의 목적이다.

다음 네 단계를 실행했다.

1. 코너와 초기 gain을 통제하여 gain 보정만 비교.
2. 같은 조건에서 피드백 프롬프트를 짧게 변경.
3. 같은 짧은 프롬프트에 Qwen 3B를 적용.
4. 개발에서 설정을 선택·고정한 뒤 다른 신호·목표값의 독립 시험 실행.

데이터 분리는 누출을 막기 위해 1단계 실행 전에 완료했다. 4단계에서는 고정된 설정을 독립 자료에서 평가했다.

이 연구가 측정하는 것은 합성 신호의 정량적 제어 능력이다. 실제 음악의 음질, 취향, 전문가의 믹싱 능력은 평가하지 않았다.

## 2. Proposed Method

### 공통 통제 조건

- Low Shelf 코너: 150 Hz.
- High Shelf 코너: 6000 Hz.
- 초기 gain: 사용자가 요청한 목표 dB와 같은 값.
- 초기 설정은 Python이 만드는 단순 feed-forward 기준선이며 최적 정답 gain이 아니다.
- 모델은 gain만 바꿀 수 있다. 코너·효과를 바꾸면 무효 proposal로 처리한다.
- 각 방식은 같은 파형과 초기 DSP 측정 결과를 그대로 공유한다.
- 최대 추가 보정 3회, 목표 허용 오차 ±0.5 dB.
- proposal당 추가 재시도 1회.
- 매번 원본에 새 EQ를 한 번 적용하며 누적 EQ·출력 정규화·자동 gain 보정을 하지 않는다.
- 기존 feedback.py의 에너지 계산, DSP 실행, schema/range 검증, peak/작은 에너지 검사, 단계별 기록을 재사용했다.

측정 대역은 Low [20,250), Mid [250,4000), High [4000,20000) Hz로 고정했다. 전체 기록의 rectangular FFT를 사용한다.

~~~text
E_band = (2/N²) × Σ_band |rFFT(x)|²
delta_db = 10 × log10(E_band(processed) / E_band(original))
error_db = target_db - delta_db
~~~

전체 에너지에 대한 비율이 아닌 절대 대역 에너지다. DSP와 분석은 float64, 기존 biquad 계수는 float32 설계 후 파형 dtype으로 변환한다. peak ≥ 1, 불충분한 대역 에너지, 무효 출력은 성공으로 처리하지 않는다.

### 프롬프트 비교

**긴 프롬프트:** 원본 특징, 원래 명령, 목표, 직전 파라미터·오차·대역 변화와 전체 이력을 포함하는 이전 구조에 고정 코너 제약을 추가했다.

**짧은 프롬프트:** 원래 명령, 목표 변화량, 현재 gain, 실제 변화량, signed error, 이전 gain/측정 쌍과 고정 코너 제약을 전달한다. 숫자는 소수점 셋째 자리로 표시하되 실제 평가값은 반올림하지 않는다. 오차 부호에 맞게 현재 gain을 조정하라는 지침만 주며, Python이 다음 gain이나 산술 정답을 계산하여 넣지 않는다.

짧은 프롬프트는 원본 특징 텍스트 제거·숫자 형식 단순화·이력 표현 변경을 함께 포함한다. 순수한 프롬프트 길이만의 인과효과를 분리한 실험은 아니다.

### 비교 조건

| 조건 | 동작 |
|---|---|
| 초기 설정 | 요청 dB를 gain에 넣고 1회 DSP, 모델 호출 없음 |
| 0.5B 긴 피드백 | 기존 긴 구조로 실제 Qwen 0.5B가 수정 JSON 생성 |
| 0.5B 짧은 피드백 | 같은 0.5B, 짧은 구조 |
| 3B 짧은 피드백 | 같은 짧은 구조, Qwen 3B |
| 수치 Unit-step | gain_new = clip(gain + error, -24,24) |
| 수치 Secant | 두 측정에서 변화량/gain 기울기를 추정한 뒤 error/slope로 보정 |

Secant는 첫 보정에 Unit-step을 사용한다. 이후 유효한 두 측정의 기울기가 0.05보다 크고 gain 차이가 충분하면 그 기울기를 사용하며, 아니면 단위 기울기로 되돌아간다. 두 수치 제어기는 LLM 조건과 별도로 표기한다. 동일한 gain 범위·고정 코너·DSP 예산·종료 기준을 사용한다.

LLM의 원시 JSON gain은 그대로 사용했다. 고정 코너 위반 등을 Python이 바꿔서 통과시키지 않았다. 실제 모델 응답과 적용된 proposal이 동일함을 사후 대조했다.

## 3. Experimental Setup

### 개발과 시험의 분리

| 항목 | 개발 | 독립 시험 |
|---|---|---|
| 사례 수 | 12 | 36 |
| 신호 계열 | bass, mid, treble, balanced, low_edge, high_edge | 같은 6계열의 다른 합성 파형 |
| 목표 크기 | Low/High ±3 dB | Low ±2/±5 dB, High ±4 dB |
| 생성 seed | 20261103 기반 | 20271119 기반 |
| 문구 | “저음을 3dB 줄여줘” 등 | “저역 대역 에너지를 5dB 감소시켜줘” 등 |
| 용도 | 모델·프롬프트 선택 | 고정한 설정의 최종 평가 |

- 모든 파형은 44.1 kHz 모노, 1–1.5초.
- 주파수·위상·진폭 비율·잡음을 달리했으며 개발/시험의 파형 hash와 noise seed, 목표값은 서로 겹치지 않는다.
- 목표와 모든 사례 생성 조건을 추론 전에 study-plan.json으로 저장했다.
- 개발 성공률 우선, 동률이면 MAE 우선, 다시 동률이면 variant 이름 순으로 선택하도록 규칙을 고정했다.
- 개발에서 선택된 primary는 large_compact였다.
- freeze.json을 만든 뒤에만 시험을 실행하도록 코드에서 강제했다.
- 유리한 모델만 보고하지 않기 위해 시험에서는 사전 지정한 세 LLM 조건을 모두 평가했다.
- 어떤 시험 사례도 제거하지 않았다. 총 48개의 서로 다른 사례에 6조건을 적용한 것이며, 288개의 독립 음원을 사용했다는 의미는 아니다.

이번에는 별도의 LoRA 학습을 하지 않았다. “개발”은 설정 선택을 뜻한다. pretrained 모델에 시험 정답 gain을 학습시키지 않았다. EnergyTarget은 실험 설정으로 제공하므로 자연어에서 목표를 추출하는 능력은 별도 평가하지 않는다.

### 환경

- 기존 .venv311 CPU 환경 보존.
- 별도 .venv-feedback-gpu 환경에 PyTorch/TorchAudio 2.8.0+cu128, 동일 잠금 의존성 설치.
- [PyTorch 공식 설치표](https://pytorch.org/get-started/previous-versions/)의 CUDA 12.8 index 사용.
- GPU: 실제 감지된 NVIDIA RTX 5090. 다른 프로세스를 중단하거나 GPU 설정을 바꾸지 않았다.
- 모델 추론: float16, greedy, max_new_tokens=96.
- 오디오 DSP·에너지 분석: CPU float64.
- 0.5B revision: 7ae557604adf67be50417f59c2c2f167def9a775.
- 3B revision: aa8e72537993ba99e69dfaafa59ed015b17504d1.
- GPU가 다른 작업과 공유되어 부하가 크게 변했다. 시간은 관측치이며 통제된 GPU 속도 벤치마크가 아니다.

### 실행 순서

HF_HOME과 오프라인 모델 cache 설정 후 다음을 순서대로 실행했다.

~~~powershell
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase prepare
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase controlled
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase compact
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase larger
.venv311\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase freeze
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_controlled.py --phase heldout
.venv311\Scripts\python.exe scripts\analyze_feedback_controlled.py
~~~

기본 root는 data/feedback/controlled_study다. 재실행은 새 --root를 사용한다. 기존 raw JSON을 덮어쓰지 않도록 했다.

## 4. Experimental Results

### 4.1 개발 12개 — 단계별 결과

| 조건 | MAE dB | 중앙값 dB | 성공 ±0.5 dB | 평균 추가 보정 | 관측 seconds/case |
|---|---:|---:|---:|---:|---:|
| 요청 dB 그대로 초기 설정 | 1.257 | 1.036 | 0/12 (0.0%) | 0.00 | 0.009 |
| 0.5B + 긴 피드백 | 3.090 | 3.102 | 0/12 (0.0%) | 3.00 | 2.805 |
| 0.5B + 짧은 피드백 | 1.904 | 2.035 | 0/12 (0.0%) | 3.00 | 2.216 |
| 3B + 짧은 피드백 | 0.748 | 0.289 | 7/12 (58.3%) | 1.92 | 10.455 |
| 수치 Unit-step | 0.442 | 0.342 | 10/12 (83.3%) | 1.50 | 0.014 |
| 수치 Secant | 0.247 | 0.254 | 12/12 (100.0%) | 1.33 | 0.013 |

1단계에서 초기 선택 문제를 제거해도 0.5B 긴 프롬프트는 보정 전보다 나빴다.
2단계 짧은 프롬프트는 긴 구조보다 오차를 줄였지만 초기 기준선보다 나빴다.
3단계 3B는 초기 설정 대비 개발 MAE를 약 40.5% 줄이고 성공을 0/12 → 7/12로 늘렸다.
수치 방법은 각각 10/12, 12/12로 더 좋았다.

이 결과를 보고 3B를 primary로 고정한 뒤 시험을 시작했다. 시험 수치를 보고 프롬프트나 선택 규칙을 바꾸지 않았다.

### 4.2 독립 시험 36개 — 최종 결과

| 조건 | MAE dB | 중앙값 dB | 성공 ±0.5 dB | 평균 추가 보정 | 관측 seconds/case |
|---|---:|---:|---:|---:|---:|
| 요청 dB 그대로 초기 설정 | 1.517 | 1.328 | 2/36 (5.6%) | 0.00 | 0.007 |
| 0.5B + 긴 피드백 | 3.472 | 3.217 | 2/36 (5.6%) | 2.83 | 15.564 |
| 0.5B + 짧은 피드백 | 2.127 | 1.686 | 2/36 (5.6%) | 2.83 | 12.567 |
| 3B + 짧은 피드백 | 0.883 | 0.375 | 24/36 (66.7%) | 1.78 | 10.479 |
| 수치 Unit-step | 0.446 | 0.287 | 29/36 (80.6%) | 1.69 | 0.010 |
| 수치 Secant | 0.183 | 0.172 | 36/36 (100.0%) | 1.53 | 0.010 |

- 3B 피드백의 평균 오차 감소: **0.633840 dB, 41.8%**.
- 성공률: **5.56% → 66.67%**, 61.11 percentage points 증가.
- 초기 설정보다 최종 오차가 0.001 dB 이상 줄어든 사례 31개, 커진 사례 2개, 그 외 3개.
- 성공 24개 중 2개는 초기부터 성공하여 보정하지 않은 사례이며, 새로 목표에 도달한 것은 22개다.
- 3B는 12개에서 최대 보정 횟수에 도달해 실패했다. 실패를 집계에서 빼지 않았다.
- 0.5B의 두 조건은 성공률을 높이지 못했고 평균 오차도 초기보다 컸다.
- 수치 Unit-step 29/36, Secant 36/36으로 **3B보다 우수했다**.
- Secant가 모든 사례에서 목표에 도달했으므로, 적어도 이번 목표들은 고정 코너·허용 gain 범위·같은 보정 예산에서 실제로 달성 가능했다.

시험 MAE의 표준편차(ddof=0)는 초기 0.906, 3B 1.071, Secant 0.139 dB였다.

시간은 모델 load를 제외하고 초기 측정과 실제 수행한 보정을 포함한다. 모델 규모가 큰데도 3B의 전체 관측 시간이 일부 0.5B 조건보다 작았지만, 보정 횟수·생성 길이·공유 GPU 부하가 달라서 모델 자체가 더 빠르다는 결론은 내릴 수 없다.

### 4.3 같은 3B의 한 번 보정과 반복 보정

사후 보조 분석으로 같은 기록을 “최대 1회 보정” prefix에서 끊어 비교했다. 첫 출력은 이후 보정 예산에 영향을 받지 않는 구조지만, 별도 신규 1회 실험으로 사전 등록한 비교는 아니다.

| 경로 | MAE dB | 성공 |
|---|---:|---:|
| 초기 설정 | 1.517 | 2/36 |
| 3B 최대 1회 보정 prefix | 1.070 | 18/36 |
| 3B 최대 3회 보정 | 0.883 | 24/36 |

한 번 보정 이후에도 2·3번째 보정으로 6개 사례가 추가로 목표에 도달했다. 이는 **같은 모델에서 추가 반복이 도움이 된 사례가 있다**는 근거다.

두 경로 모두 첫 DSP 측정값을 받은 보정이다. 이 18/36 → 24/36을 “무피드백 LLM One-shot → DSP Feedback” 비교로 써서는 안 된다. 아직 같은 3B의 무피드백 One-shot과의 직접 비교는 수행하지 않았다.

### 4.4 대역별 목표 오차와 대역 외 변화

대역 외 수치는 목표가 아닌 두 대역의 절대 변화 dB를 평균한 값이다.

| 목표 대역 | 조건 | MAE dB | 성공 | 대역 외 평균 절대 변화 dB |
|---|---|---:|---:|---:|
| low | 요청 dB 그대로 초기 설정 | 1.439 | 2/24 | 0.0060 |
| low | 3B + 짧은 피드백 | 0.793 | 16/24 | 0.0077 |
| low | 수치 Secant | 0.205 | 24/24 | 0.0167 |
| high | 요청 dB 그대로 초기 설정 | 1.671 | 0/12 | 0.0172 |
| high | 3B + 짧은 피드백 | 1.063 | 8/12 | 0.0253 |
| high | 수치 Secant | 0.139 | 12/12 | 0.0335 |

3B는 Low 16/24, High 8/12로 두 대역 모두 66.7%였다. 이번 조건의 전체 대역 외 평균 변화는 약 0.0136 dB다. 다만 세 대역의 에너지 변화만으로 위상·시간 변화·음질 전체의 보존을 보장하지 않는다.

### 4.5 보조 통계와 방향 분석

3B 대비 초기 설정의 paired 절대오차 감소를 resample한 사후 탐색 분석:

- 사례 bootstrap 95% 구간: [0.453, 0.805] dB.
- 같은 신호 계열의 상관을 고려한 6개 profile cluster bootstrap: [0.498, 0.787] dB.
- 둘 다 0보다 크지만, 한 seed의 작은 합성 grid에 대한 탐색적 resampling이다. 모든 음악/모델에 대한 통계적 우위를 주장하지 않는다.

실제로 실행된 유효 gain 이동의 방향을 signed error와 대조한 사후 진단:

| 시험 조건 | 목표 방향 | 반대 방향 | 정체 |
|---|---:|---:|---:|
| 0.5B 긴 피드백 | 6 | 42 | 54 |
| 0.5B 짧은 피드백 | 19 | 38 | 45 |
| 3B 짧은 피드백 | 46 | 11 | 7 |

정체는 gain 이동 절댓값이 0.001 dB 미만인 경우다. 방향이 맞아도 크기가 부적절하면 실패할 수 있으므로 이 수치는 성공률의 대체 지표가 아니다.

### 4.6 대표 사례

**반복으로 성공한 test-00, Low -5 dB**

~~~text
초기 gain -5.0 → 실제 -3.3494 dB, error -1.6506 dB
1회 gain -6.0 → 실제 -3.9569 dB, error -1.0431 dB
2회 gain -7.0 → 실제 -4.5456 dB, error -0.4544 dB → 성공
~~~

**나쁜 1회 수정 뒤 회복한 test-22, High -4 dB**

~~~text
초기 gain -4.0, error -1.3404
1회 gain -2.0, error -2.6458 → 악화
2회 gain -6.0, error -0.0803 → 성공
~~~

**실패하고 초기보다 악화한 test-04, High -4 dB**

gain -4 → -1.999 → -2 → -1.999를 출력하여 error 절댓값이 1.6321 → 2.7869 dB로 커졌다. test-10도 초기보다 악화했다.

**약한 응답에서 정체한 test-24, Low -5 dB**

gain -5 → -6 → -7 → -6으로 움직였지만 error 절댓값이 약 3.997 → 3.789 dB에 머물렀다. Secant는 같은 고정 코너에서 성공했다. 물리적으로 불가능한 목표였기 때문에 생긴 실패는 아니다.

개발 3B에서는 무효 proposal 1개가 기록되었고, 독립 시험 3B에서는 무효 proposal이 없었다. 스키마 준수와 목표 달성은 다른 문제이며, 유효한 출력도 잘못된 방향·작은 이동·정체로 실패할 수 있다.

## 5. Discussion

### 무엇이 유의미한가

1. 기존 작은 모델 실패를 그대로 보존한 채, 초기 선택과 gain 수정 능력을 분리했다.
2. 프롬프트 단순화만으로는 0.5B의 제어 능력을 확보하지 못했다.
3. 3B 조건은 개발과 다른 파형·목표 크기에서도 초기 설정 대비 실제 측정 오차를 줄였다.
4. 같은 3B에서 첫 보정만으로는 실패했던 6개가 후속 보정으로 성공했다.
5. 하지만 일반적인 수치 제어기가 더 정확하고, 관측상 훨씬 저렴했다.

따라서 “반복 LLM 보정은 전혀 작동하지 않는다”는 이전의 실용적 판단을 **현재 3B 통제 조건에서는 수정할 근거**가 생겼다. 그러나 “LLM을 수치 제어기 대신 써야 한다”거나 “수치 방법보다 우수하다”는 근거는 생기지 않았다.

발표에서는 모델 규모·피드백 표현에 따른 동작 차이와, 자연어 시스템에서 수치 최적화와 LLM의 역할 분담을 설명할 수 있다.

### 구현·검증 산출물

- 추가: src/llm_music/feedback_controlled.py — 통제 초기값, 고정 코너 검증, 실제 LLM·Unit-step·Secant, device tokenizer adapter.
- 추가: scripts/benchmark_feedback_controlled.py — 사전 계획, 단계별 실행, 개발 선택·freeze, 독립 시험.
- 추가: scripts/analyze_feedback_controlled.py — raw 출력·측정 대조, 표·그래프·보조 분석.
- 추가: tests/test_feedback_controlled.py — 일반 테스트 6개, 실제 모델 통합 테스트 1개.
- 추가: reports/feedback-controlled-study.md — 본 보고서.
- 수정: README.md 및 .gitignore.
- 기존 feedback.py, 자유 파라미터 비교 실험, UI·DAW·Reverb 코드는 이번 후속 작업에서 변경하지 않았다.

검증 결과:

- 기본 테스트 **205 passed**.
- 실제 모델 통합 테스트 **14 passed**.
- 데이터/목표/seed/hash 분리 및 freeze/source hash 일치 확인.
- **801개 기록 단계**의 변화량·오차를 독립 NumPy FFT로 검산. 공유 초기 상태의 중복 기록 포함.
- **364개 모델 feedback 호출**에서 실제 측정치 전달과 원시 출력 기록 확인.
- 유효 raw JSON과 실제 DSP에 적용한 파라미터가 같은지 검증.
- 실패를 빼지 않은 개발 12·시험 36의 6조건 비교, 총 288개의 비교 행을 저장.

### 파일과 그림

결과 root: [data/feedback/controlled_study](../data/feedback/controlled_study/)

- study-plan.json / freeze.json: 사전 고정 조건과 개발 선택.
- development/, heldout/: 모든 raw prompt/response, retry, 파라미터·측정 이력, 모델 revision과 dtype/device.
- summary.json/csv, band-summary.json: 전체·대역별 집계.
- cases.csv / traces.csv: 사례별 endpoint와 전체 경로.
- audit.json: 독립 검산 및 paired 보조 통계.
- direction-analysis.json: gain 이동 방향의 사후 분석.
- iteration-budget-posthoc.csv: 같은 모델의 1회 prefix 대 최대 3회 보조 비교.

| 그림 | 링크 |
|---|---|
| 개발 비교 | [development_comparison.png](../data/feedback/controlled_study/figures/development_comparison.png) |
| 독립 시험 비교 | [heldout_comparison.png](../data/feedback/controlled_study/figures/heldout_comparison.png) |
| 초기 대비 3B의 paired 오차 | [heldout_paired_errors.png](../data/feedback/controlled_study/figures/heldout_paired_errors.png) |
| 모든 시험 사례의 단계별 오차 | [heldout_trajectories.png](../data/feedback/controlled_study/figures/heldout_trajectories.png) |
| 모델이 실제 생성한 gain 경로 | [heldout_gain_trajectories.png](../data/feedback/controlled_study/figures/heldout_gain_trajectories.png) |
| 같은 3B의 1회 대 반복 보정 | [same_model_iteration_budget.png](../data/feedback/controlled_study/figures/same_model_iteration_budget.png) |

## 6. Limitations

- 초기 설정은 모델이 예측한 One-shot이 아니다. 원래 연구 질문의 모든 비교 조건을 해결한 실험으로 확대 해석하지 않는다.
- 같은 3B의 무피드백 One-shot, 잘못 짝지은 feedback, 측정값 없는 반복 등의 ablation은 아직 없다. DSP 정보 자체의 인과적 추가 가치를 확정하려면 이 비교가 필요하다.
- 고정 코너·gain 한 개의 수치 제어다. 자유 파라미터 선택이나 실제 믹싱으로 일반화하지 않는다.
- 목표·대역은 structured metadata로 주었다. 한국어 의도 추출 정확도, raw audio 인코딩, 음악적 판단을 검증한 결과가 아니다.
- 0.5B/3B 공개 checkpoint 비교이므로 parameter 수 외에 pretraining 등의 차이도 있다. 모델 크기 하나만의 인과효과를 입증하지 않았다.
- 단일 seed, 6개 합성 계열과 제한된 목표값이다. 실제 음악·청취 평가·다중 seed 반복은 남았다.
- 모든 파형은 독립 시험에서 다르지만 같은 6개 계열 안에서 생성되었다. OOD 음악 일반화 시험이 아니다.
- Bootstrap, 방향 분석, 1회 prefix 비교는 사후 보조 분석이다. 선택 기준을 이것들로 다시 바꾸지 않았다.
- GPU 공유 부하, 생성 길이, 조기 종료가 달랐다. 시간 차이를 정밀한 모델 속도 비교로 해석하지 않는다.
- 결과의 성공은 ±0.5 dB 제어 목표 기준이다. 음질 개선이나 사람보다 우수한 작업을 뜻하지 않는다.
- 3B도 12개 실패, 2개 악화를 보였고, 수치 기준선보다 성능·비용 측면에서 불리했다.
- 생성 데이터·그림·모델은 로컬 ignored 경로에 있다. GitHub에는 자동으로 올리지 않았다.

## 7. Conclusion & Future Work

네 단계 모두 실제 구현·실행했다. 3B의 통제된 DSP feedback은 개발뿐 아니라 독립 시험에서도 초기 설정을 개선했고, 반복 보정으로 추가 달성 사례가 생겼다. 따라서 발표에 사용할 수 있는 **해석 가능한 양성 결과와 음성 결과를 함께 얻었다.**

다만 이번 결과가 지지하는 결론은 “충분한 모델과 명확한 측정 피드백에서 단일 gain 보정이 작동할 수 있다”는 범위다. “LLM feedback이 전용 수치 제어보다 낫다”는 결론은 반대의 결과가 나왔다.

후속 우선순위는 다음과 같다.

1. 동일 3B의 무피드백 One-shot 및 feedback 정보 ablation.
2. 여러 seed·목표 범위·신호 계열의 반복 검증.
3. 자연어 의도 구조화는 LLM, 정량 목표 추적은 수치 최적화로 나눈 hybrid 비교.
4. 자유 코너 선택과 대역 외 보존 제약의 확장.
5. 실제 음악과 청취 평가.

**발표용 문장:** “고정 코너의 합성 신호 제어에서, 0.5B 모델은 피드백을 줘도 목표를 안정적으로 맞추지 못했다. 3B와 간결한 측정 피드백은 독립 시험에서 초기 설정 대비 평균 오차를 약 42% 줄이고 성공률을 5.6%에서 66.7%로 높였다. 같은 모델의 반복 보정도 추가 성공을 만들었지만, Secant 수치 제어가 100%를 달성해 LLM의 수치 제어 역할에는 한계가 드러났다.”
