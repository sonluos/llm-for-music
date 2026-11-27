# 동일한 3B의 실제 One-shot 대 DSP Feedback 비교

실행일: 2026-11-03. 이전의 단순 초기 gain 설정 비교와 분리한 새 실험이다.

**결과:** 실제 Qwen 3B One-shot은 평균 목표 오차 1.521 dB·성공 2/36, 그 예측을 그대로 공유한 3B DSP Feedback은 0.672 dB·24/36이었다. 오차는 **55.8% 감소**했다. 측정값 없이 재수정만 반복한 3B 조건은 초기 결과와 같았다. 그러나 수치 Secant가 36/36으로 여전히 더 정확하고 추가 비용이 작았다.

## 1. Research Objective

앞선 통제 실험의 초기 gain은 Python이 요청 dB와 같게 설정한 값이었다. 그 결과만으로는 “같은 3B가 피드백 없이 예측한 것보다 DSP Feedback이 우수하다”고 말할 수 없었다.

이번에는 다음을 직접 비교했다.

1. 원본 오디오 특징과 요청을 받은 **실제 3B 모델의 1회 예측**.
2. 그 예측과 초기 DSP 결과를 그대로 공유한 **동일 3B의 측정 피드백 반복 보정**.
3. 반복 호출 자체의 효과를 확인하기 위한 **측정 없는 재수정**.
4. 같은 초기값의 수치 보정 두 조건.

연구 범위는 고정 코너 Shelf EQ의 gain 제어다. 원본 특징을 받는 One-shot과 처리 후 측정 피드백을 받는 보정을 비교하며, 실제 음악의 음질이나 전문가 대비 우위를 평가하지 않는다.

## 2. Proposed Method

### 2.1 실제 모델 초기 예측

원본의 RMS, 실제 Hz 단위 spectral centroid/rolloff, 대역 에너지 비율을 추출해 자연어 요청·목표 대역 변화와 함께 3B에 전달했다. 처음부터 처리 결과를 알려주지 않았다.

- 코너는 Low Shelf 150 Hz, High Shelf 6000 Hz로 고정.
- 목표는 실제 절대 대역 에너지 변화 dB.
- gain 범위는 -24..24 dB.
- 출력은 effect, freq_hz, gain_db JSON.
- 목표 dB와 EQ gain이 같다고 가정하지 말라는 설명을 포함했다.
- **Python은 초기 gain을 정하지 않는다. 모델의 실제 raw JSON gain을 검증 후 그대로 적용한다.**

이후 최초 예측과 측정 결과를 새로 생성하지 않고 모든 조건에 복사했다. 초기 예측은 사례당 실제 모델 호출 한 번이었다. JSON 재시도 정책은 있었지만 이번에는 초기 재시도가 발생하지 않았다.

### 2.2 피드백과 대조군

| 조건 | 최초 예측 이후 동작 |
|---|---|
| One-shot | 추가 수정 없음. DSP 결과는 평가용으로만 측정 |
| DSP Feedback | 현재 gain·실제 변화량·signed error·측정 이력을 3B에 제공 |
| 측정 없는 재수정 | 요청·현재 gain·이전 gain 목록만 제공. 측정값과 오차는 unavailable |
| Unit-step | Python의 gain += error, 별도 수치 기준선 |
| Secant | 두 측정의 응답 기울기로 보정, 별도 수치 기준선 |

두 LLM 반복 조건 모두 최대 3회 추가 보정, proposal당 추가 재시도 1회를 허용했다. 요청·효과·코너·gain 범위와 외부 평가기의 조기 종료 조건도 같다. Feedback/재수정 실행 순서는 사례 index에 따라 번갈아 배치했다.

측정 없는 조건도 평가기는 DSP를 실행하고 ±0.5 dB 달성 여부를 확인하지만, 그 값이나 성공/실패 label을 모델에 전달하지 않는다. 모델에 수치 측정값을 주지 않은 추가 호출 대조군이다. 반복 조건의 실제 호출 수는 조기 종료 때문에 다를 수 있으며 상한을 맞춘 비교다.

### 2.3 측정과 endpoint

- Low [20,250), Mid [250,4000), High [4000,20000) Hz.
- 동일 길이의 전체 파형, rectangular FFT.
- E_band = (2/N²) × 대역의 |rFFT|² 합.
- delta_db = 10 log10(E_after/E_before).
- error_db = target_db - delta_db.
- 원본에 후보 EQ를 매번 새로 적용한다. 누적 EQ·출력 정규화·자동 gain 보정 없음.
- 목표 오차 ±0.5 dB, clipping·작은 에너지·무효 JSON/범위 검사.
- 마지막 측정 상태를 endpoint로 사용하며 과거 최적 상태를 골라내지 않는다.
- 실패도 성공률의 분모에 남긴다.

One-shot과 모든 보정은 같은 원본·목표·초기 예측에서 출발한다. 모델의 다른 초기 추측 때문에 생긴 차이를 배제했다.

## 3. Experimental Setup

### 데이터

- 새로운 seed 2026110300으로 추론 전에 36사례를 고정했다.
- 6개 합성 신호 계열 × 6개 목표.
- Low 목표 -5/-2/+2/+5 dB, High 목표 -4/+4 dB.
- 목표 크기와 계열은 이전 통제 실험과 이어가되, 파형·주파수·위상·진폭 비율·잡음은 새로 생성했다.
- 44.1 kHz, 모노, 1–1.5초.
- 개발용 재튜닝이나 유리한 사례 선택 없이 전체 36개를 사용했다.
- 원본 특징과 구조화된 목표를 제공하므로 자연어 목표 추출 능력의 별도 검증은 아니다.

### 모델과 실행

- Qwen/Qwen2.5-3B-Instruct.
- revision: aa8e72537993ba99e69dfaafa59ed015b17504d1.
- 이전 개발에서 선택한 compact Feedback을 바꾸지 않고 사용했다.
- GPU float16, greedy, max_new_tokens=96. DSP/FFT는 CPU float64.
- 실제 GPU: NVIDIA GeForce RTX 5090.
- Torch 2.8.0+cu128.
- 모델 load 4.292초는 사례별 처리 시간에서 제외.
- 전체 실험 wall time 922.41초. 표에는 각 방식이 독립 실행될 때의 초기 비용을 포함했다. 실제 초기 호출을 방식마다 다시 수행한 것은 아니다.

~~~powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='4'
$env:HF_HOME=Join-Path (Get-Location) '.tools\huggingface'
$env:HF_HUB_OFFLINE='1'

.venv311\Scripts\python.exe scripts\benchmark_feedback_paired.py --phase prepare
.venv-feedback-gpu\Scripts\python.exe scripts\benchmark_feedback_paired.py --phase run
# 추론 없이 표/그림/NumPy 검산을 재생성:
.venv311\Scripts\python.exe scripts\benchmark_feedback_paired.py --phase analyze
~~~

기본 root는 data/feedback/paired_3b다. 재실행은 새 --root를 사용한다. plan.json에 전체 사례·규칙·소스 hash를 추론 전에 저장했으며 실행과 분석 시 hash를 검사했다.

## 4. Experimental Results

### 전체 36개

| 조건 | 평균 절대 목표 오차 dB | 성공 ±0.5 dB | 평균 추가 보정 | 평균 seconds/case |
|---|---:|---:|---:|---:|
| 3B One-shot | 1.521 | 2/36 (5.6%) | 0.00 | 4.607 |
| 3B 측정 없는 재수정 | 1.521 | 2/36 (5.6%) | 2.83 | 17.351 |
| 3B DSP Feedback | 0.672 | 24/36 (66.7%) | 1.75 | 12.846 |
| 동일 초기값 + Unit-step | 0.467 | 29/36 (80.6%) | 1.64 | 4.613 |
| 동일 초기값 + Secant | 0.204 | 36/36 (100.0%) | 1.50 | 4.612 |

- 모든 조건의 측정 coverage는 36/36이었다.
- Feedback의 MAE 감소는 **0.848766 dB, 55.8%**다.
- 성공률은 5.56% → 66.67%, 61.11 percentage points 증가.
- 2개의 초기 성공은 모든 조건에서 그대로 성공으로 유지하고 추가 호출하지 않았다.
- 추가로 목표에 도달한 사례는 22개다.
- Feedback에서 초기보다 절대오차가 0.001 dB 이상 줄어든 사례 34개, 악화한 사례 0개였다.
- Feedback은 12개에서 최대 보정 횟수를 소진했다. 이 실패들을 제외하지 않았다.
- 수치 Unit-step 29/36, Secant 36/36으로 LLM Feedback보다 좋았다.

초기 LLM 평균 시간은 공통 4.594초다. Feedback은 추가 LLM 추론 평균 8.231초를 사용했다. Secant는 같은 초기 LLM 예측을 사용하므로 표의 약 4.612초에 그 비용이 포함되며, 추가 보정 자체는 평균 약 5.107 ms였다.

시간은 같은 실행에서 관측한 값이다. 모델 load, warm-up, 생성 길이와 시스템 부하의 영향이 있으므로 정밀한 GPU 속도 벤치마크로 확대 해석하지 않는다.

### 측정 없는 반복

측정 없는 재수정은 최대 3회 추가 요청에도 모든 사례에서 초기 gain을 유지했다. 성공률과 MAE가 One-shot과 같았으며 평균 처리 시간만 늘었다. Python이 gain 유지를 강제한 것은 아니며 실제 모델이 같은 값을 출력했다.

따라서 이번 프롬프트·greedy 조건에서는 **단순히 호출 횟수를 늘리는 것과 실제 측정 정보를 제공하는 것이 다른 결과를 만들었다.** 모든 종류의 자기수정 프롬프트가 실패한다는 일반 결론은 아니다.

### 초기 모델의 관찰된 동작

실제 3B가 최초에 출력한 gain은 36/36에서 요청 dB와 같았다. 예를 들어 -5 dB 요청에 gain=-5를 출력했다. 이전 단순 설정과 수치상 비슷한 현상이지만, 이번에는 **원본 특징을 받은 실제 모델의 raw 출력**임을 기록으로 확인했다.

이는 이번 초기 프롬프트의 One-shot이 강한 보정 정책이 아니었음을 보여주는 중요한 한계다. 한 가지 초기 프롬프트를 시험했으며 최적의 모든 One-shot 방법을 이겼다고 주장하지 않는다.

### 대표 사례

**paired-03: Low +5 dB**

~~~text
3B 초기 raw gain: +5
처리 후 실제 변화: +3.828461 dB
목표 오차: +1.171539 dB → 실패

측정 없는 재수정: +5 → +5 → +5 → +5, 오차 변화 없음

실제 DSP Feedback 후 3B raw gain: +6
처리 후 실제 변화: +4.645287 dB
목표 오차: +0.354713 dB → 성공
~~~

**paired-24: Low -5 dB, 저역 경계 부근 신호**

~~~text
3B 초기 gain -5 → 실제 -0.959801 dB, error -4.040199 dB
측정 없는 재수정: gain -5 유지
DSP Feedback 후 3B gain -20 → 실제 -4.839316 dB
error -0.160684 dB → 성공
~~~

이 gain=-20은 모델의 JSON 값이며 수치 제어기가 계산하여 LLM 출력에 덧씌운 값이 아니다. 반면 모든 경우에 잘 보정한 것은 아니며 약한 응답·정체 등으로 12개가 목표에 도달하지 못했다.

### 보조 통계

Profile 6개를 cluster로 resample한 사후 탐색적 bootstrap에서 One-shot 대비 Feedback의 평균 절대오차 감소 95% 구간은 [0.720, 0.996] dB였다.

한 seed와 제한된 합성 grid에 대한 보조 분석이다. 실제 음악 전체에 대한 통계적 우위나 특정 학술적 유의성을 확정하는 수치로 쓰지 않는다.

## 5. Discussion

이번 비교에서는 이전에 빠져 있던 **동일 3B의 실제 One-shot 대비**가 포함되었다. 같은 모델·같은 초기 JSON을 공유했으며 실제 측정값을 받은 보정이 평균 오차와 목표 달성률을 높였다.

수치가 없는 재수정도 추가했기 때문에, 이번 결과를 모델의 반복 호출만으로 설명하기는 어렵다. 다만 재수정 프롬프트와 Feedback 프롬프트는 수치 정보뿐 아니라 그 설명·이력 표현도 다르다. 두 조건의 모든 텍스트를 token 단위로 맞춘 순수한 정보 ablation은 아니다.

동시에 수치 보정의 성능과 비용이 더 좋았다. 특히 같은 3B의 최초 예측 뒤 Secant를 붙이는 hybrid가 모든 목표를 달성했다. 이는 LLM이 자연어 요청을 다루고 DSP 수치 최적화가 정량 목표를 추적하는 역할 분담을 지지하는 관찰이다. 다른 자연어 요청이나 실제 음악에서도 그 구조가 최선이라는 증명은 아니다.

발표에서는 “같은 3B에서 DSP Feedback이 One-shot을 개선했지만, 전용 수치 제어기가 더 좋았다”고 설명할 수 있다. “LLM Feedback이 모든 보정법보다 우수하다”는 주장은 결과와 반대다.

### 코드 및 검증

추가한 파일:

- src/llm_music/feedback_paired.py: 실제 초기 예측, 측정 없는 반복 제어.
- scripts/benchmark_feedback_paired.py: 사전 고정·실행·paired 분석·표·그림·NumPy 검산.
- tests/test_feedback_paired.py: 신규 일반 테스트 6개.
- reports/feedback-paired-3b.md: 본 보고서.

README에 실행 안내를 추가했다. 이전 실험 코드와 결과는 보존했다. Git 커밋·푸시는 하지 않았다.

검증:

- 기본 테스트 211개 통과.
- 기존 실제 모델 통합 테스트 14개 재실행.
- 실제 초기 모델 호출 36회, 추가 실제 모델 호출 165회.
- 모든 방식의 최초 raw JSON·처리 결과 동일성 확인.
- 원시 모델 JSON과 DSP에 적용된 파라미터 일치 확인.
- 독립 NumPy FFT로 458개 기록 단계 검산. 공유 초기 상태가 각 조건 기록에 중복 포함된다.
- peak 최대 약 0.574968, clipping 사례 없음.
- plan/source hash 일치 및 전체 36사례 포함 확인.

### 산출물

결과 root: [data/feedback/paired_3b](../data/feedback/paired_3b/)

- plan.json: 신호·목표·예산·비교 방식·소스 hash.
- model.json / runtime.json: revision·dtype·device·실행 시간.
- results.json: 모든 초기·보정 prompt/response, retry, 측정·오차·파라미터·실패 이력.
- cases.csv / traces.csv: 36사례 × 5조건의 endpoint 180행과 전체 단계.
- summary.json/csv: 집계.
- audit.json: 동일 초기값·raw 파라미터·NumPy 및 paired 보조 분석.

[성능 비교 그래프](../data/feedback/paired_3b/figures/paired_comparison.png)

[측정 없는 재수정과 실제 Feedback의 전체 경로](../data/feedback/paired_3b/figures/paired_trajectories.png)

Plan SHA256: 5f101c608ce937ef1ca940c0702a16fcbe00ea575ed6efa4b64d33bd4276d13a

## 6. Limitations

- 고정 코너 Low/High Shelf gain 제어다. 자유로운 효과·주파수 선택까지 검증한 결과는 아니다.
- 목표·대역은 구조화해서 제공했다. 자연어 의미 추출 정확도와 음악적 판단은 별도 문제다.
- 한 가지 최초 프롬프트만 평가했고, 실제 모델은 모든 초기 gain을 요청 dB와 같게 출력했다. 더 강한 One-shot 프롬프트·원본 특징을 탐색한 결과는 아니다.
- 측정 없는 반복 조건은 초기 예측 이후 원본 특징을 다시 넣지 않는 간결한 상태 표현을 사용한다. 다른 정보량·추론 지침의 자기수정 기준선은 결과가 다를 수 있다.
- 두 반복 조건 모두 외부 평가기의 동일한 조기 종료 규칙을 사용한다. 모델에 수치나 성공/실패 label을 주지는 않지만, 무작정 고정 횟수 실행하는 완전한 무관측 제어와 같지는 않다.
- 초기 성공을 보존하므로 Feedback의 성공률 감소는 설계상 방지된다. 그 외 사례에서 오차가 악화될 가능성은 있었으며 이번에는 최종 악화를 관찰하지 않았다.
- 새로운 파형 seed를 사용했지만 이전과 같은 6계열·목표 크기다. 완전히 새로운 음악 분포·목표 범위의 일반화가 아니다.
- 합성 36개, 단일 seed·checkpoint·생성 설정이다. 실제 음악·청취 평가·여러 seed 확인이 필요하다.
- Secant가 더 정확하고 저렴했다. LLM Feedback이 제품 구현에 필수이거나 최선이라는 결론은 아니다.
- 원시 데이터와 그림은 로컬 ignored 경로에 저장되어 있다. 공유·출판 시 별도 포함해야 한다.

## 7. Conclusion & Future Work

**이번 조건에서는 같은 3B의 실제 One-shot보다 DSP Feedback이 크게 개선되었다.** 측정 없는 반복은 개선되지 않았고, 동일 초기값을 공유한 Feedback은 MAE를 약 55.8% 줄이고 성공률을 5.6% → 66.7%로 높였다.

연구 결과는 두 층위로 정리할 수 있다.

1. DSP 피드백을 포함한 보정 절차는 이 3B One-shot보다 더 정확한 목표 추적을 만들었다.
2. 그 수치 제어를 LLM이 담당해야 할 추가 이점은 관찰하지 못했다. 같은 초기 예측의 Secant가 100%를 달성했다.

후속으로 강한 One-shot 프롬프트, 원본 특징을 반복 제공하는 대조군, 측정값을 바꾼 ablation, 여러 seed·실제 음악 검증을 고려할 수 있다. 현재 결과를 유지한 채 별도 사전 조건으로 실행해야 한다.
