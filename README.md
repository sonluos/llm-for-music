# LLM for Music Production — DSP Foundation

Research project goal: **natural-language instruction + audio information → LLM → structured EQ/Reverb parameters.**

This stage implements only the DSP foundation the rest of the pipeline will build on:
audio I/O, synthetic test signal generation, FFT-based spectral analysis, short-time
Fourier transform/spectrograms, 1D convolution/filtering, parametric EQ (biquad IIR
filters, applied individually or as a chain), a batch audio preprocessing pipeline,
analog-vs-digital quality tradeoffs (bit-depth quantization, sample-rate round-trip
loss), an integrated preprocessing-to-EQ execution pipeline, a basic audio feature
extraction module (RMS, spectral centroid, spectral rolloff, band energy),
normalization/formatting of those features into an LLM-prompt-ready JSON string, a
training-example data structure linking an instruction, audio features, and target
effect parameters (with JSON Lines save/load), a text-only baseline model (a small
open-source LLM) that predicts an effect + parameters from a natural-language
instruction, an audio-conditioned "proposed model" that embeds the source audio's
features into the same LLM's prompt, LoRA fine-tuning code for that proposed model,
a Schroeder/Freeverb-style reverb module, a dispatcher that applies a model's
predicted effect dict (EQ or reverb) to real audio — closing the loop from
instruction to processed sound — and the evaluation metrics (parameter error, valid
output ratio, repetition stability, acoustic feature change) the proposal names for
comparing the baseline and proposed models. This is the full DSP + model foundation
the project's research comparisons and further training will build on.

## Structure

```
src/llm_music/
    audio_io.py     # load_audio / save_audio (torchaudio-backed)
    signals.py      # generate_sine / generate_multitone
    spectrum.py     # compute_fft / magnitude_to_db
    stft.py         # compute_stft: framed, windowed, time-varying spectrum
                    # (spectrogram), built on preprocess.segment + torch.fft.rfft
    features.py     # compute_rms, spectral_centroid, spectral_rolloff, band_energy
    llm_input.py    # extract_feature_vector / normalize_features / format_for_llm_input,
                    # and audio_to_llm_input tying them into one call (a JSON string)
    dataset.py      # build_example: links an instruction + audio features + target
                    # effect params into one record; save_dataset / load_dataset (JSONL)
    baseline_model.py # predict_effect_params: text-only instruction -> JSON effect
                    # params via a small instruction-tuned LLM (Qwen2.5-0.5B-Instruct,
                    # lazily loaded); validate_effect_params checks schema conformance;
                    # generate_with_model/generate_from_user_content/
                    # get_model_and_tokenizer expose the model for reuse by
                    # proposed_model.py and train_lora.py
    proposed_model.py # predict_effect_params_with_audio: instruction + source audio's
                    # features (as JSON in the prompt) -> JSON effect params, using the
                    # same LLM/schema as baseline_model (prompt-level fusion, not a
                    # learned embedding-space projection)
    train_lora.py   # build_lora_model / train_one_epoch / save_lora_adapter /
                    # load_lora_adapter: LoRA (via peft) fine-tuning of a *separate*
                    # copy of the LLM on an llm_music.dataset JSON Lines dataset, with
                    # loss masked to the target_params tokens only
    reverb.py       # apply_reverb: a Schroeder/Freeverb-style parallel-comb +
                    # series-allpass reverberator (room_size, damping, decay, wet_dry),
                    # each stage expressed as a closed-form IIR via torchaudio.lfilter
    apply_effect.py # apply_predicted_effect: dispatches a schema-valid predicted
                    # effect dict (from baseline_model/proposed_model) to the matching
                    # llm_music.eq filter or llm_music.reverb.apply_reverb call
    evaluate.py     # parameter_error / evaluate_predictions (valid output ratio,
                    # effect match ratio, mean parameter error) / repetition_stability /
                    # acoustic_feature_change — pure metric functions, no model calls
    convolution.py  # convolve (full 1D linear convolution) / moving_average_kernel /
                    # frequency_response (a filter's own magnitude response)
    eq.py           # biquad filter design (lowpass, highpass, peaking, low_shelf,
                    # high_shelf), apply_biquad (single-filter IIR via
                    # torchaudio.lfilter), and apply_eq_chain (several filters in series)
    preprocess.py   # resample / to_mono / normalize_peak / normalize_rms / segment,
                    # and preprocess_batch tying them into one pipeline
    quantize.py     # quantize_bit_depth (ADC/DAC bit-depth simulation),
                    # signal_to_noise_ratio, theoretical_sqnr_db
    pipeline.py     # run_pipeline: preprocess (per file) -> apply_eq_chain on the full
                    # waveform -> segment -> per-segment RMS before/after, as one
                    # integrated call (PipelineResult)
scripts/
    demo_audio.py # generates a 440 Hz + 1000 Hz tone (saves WAV + plots, prints FFT
                  # peaks); a 440 Hz + 4000 Hz tone filtered with a moving-average
                  # kernel to compare original vs. filtered spectra and the kernel's own
                  # frequency response; each parametric EQ filter type's response; a
                  # batch preprocessing run over two files with different sample rates
                  # and loudness; bit-depth quantization quality vs. the theoretical SQNR
                  # formula; sample-rate round-trip quality/spectral loss; the integrated
                  # pipeline's RMS before/after an EQ chain; a spectrogram of a tone that
                  # changes frequency over time (440 -> 1000 -> 4000 Hz); RMS/spectral
                  # centroid/rolloff/band energy compared across two tones; each tone's
                  # normalized features formatted as an LLM-prompt-ready JSON string; a
                  # small synthetic training set (Korean instructions + target EQ params)
                  # saved/reloaded as JSON Lines; the baseline LLM's predicted effect
                  # params for those instructions; the proposed (audio-conditioned)
                  # model's predictions for the same instructions; a LoRA fine-tuning
                  # run on the dataset, comparing one instruction's prediction before vs.
                  # after training; an aggregate baseline-vs-proposed evaluation (valid
                  # output ratio, effect match ratio, mean parameter error) over those
                  # instructions; repetition stability over 5 sampled trials on one
                  # instruction; the reverb module's impulse response at different decay
                  # settings; the fine-tuned model's (or, if not schema-valid, the
                  # dataset target's) predicted effect applied to real audio and saved
                  # as a WAV file; and that effect's acoustic feature change
tests/
    test_dsp.py         # sine length, FFT peak accuracy, save/load consistency
    test_convolution.py # convolution output length, impulse response, kernel normalization
    test_eq.py          # each biquad filter type's frequency response behaves as designed
    test_preprocess.py  # resample/mono/normalize/segment correctness, batch pipeline shape
    test_quantize.py    # quantization level limits, SNR metric, measured vs. theoretical SQNR
    test_pipeline.py    # EQ chain ordering/passthrough, integrated pipeline shapes/RMS/IIR continuity
    test_stft.py        # STFT shapes, validation, and tracking stationary/changing tone frequency
    test_features.py    # RMS/centroid/rolloff against known tones, band energy concentration/coverage
    test_llm_input.py   # feature-dict keys/validation, Hz normalization/clamping, valid-JSON output
    test_dataset.py      # example structure/validation, JSONL save/load roundtrip, Korean text I/O
    test_baseline_model.py # JSON extraction/validation (fake generate_fn, no model load),
                    # plus real-model integration tests that load the actual baseline LLM
    test_proposed_model.py # audio+instruction prompt construction, fake-generate_fn
                    # inference, plus a real-model integration test
    test_train_lora.py  # LoRA wrapping, training reduces loss, adapter save/load
                    # roundtrip — entirely `integration` (needs the real model)
    test_reverb.py       # output shape/finiteness, wet/dry extremes, decay behavior
    test_apply_effect.py # each effect type dispatches correctly, rejects invalid params
    test_evaluate.py     # parameter_error/evaluate_predictions/repetition_stability
                    # numeric correctness, acoustic_feature_change before/after/delta
data/
    input/        # place source audio here (demo also writes its preprocessing inputs here)
    output/       # generated audio and plots land here
```

## Setup

```powershell
pip install -r requirements.txt
```

The baseline model (`llm_music.baseline_model`) downloads `Qwen/Qwen2.5-0.5B-Instruct`
(~1 GB) from Hugging Face on first use and caches it under `~/.cache/huggingface`;
later runs load from the local cache. It runs on CPU — no GPU is required.

## Usage

```powershell
python scripts/demo_audio.py
```

Outputs `test_signal.wav`, `waveform.png`, `spectrum.png`, `filter_comparison.png`,
`filter_frequency_response.png`, and `eq_frequency_responses.png` under `data/output/`,
and prints the strongest FFT frequency bins to the console.

## Tests

```powershell
pytest tests/
```

Tests marked `integration` (which load the real model) are deselected
by default — see `pytest.ini`. Run them explicitly, once the model is downloaded/
cached, with:

```powershell
pytest tests/ -m integration
```

## Conventions

- Waveform tensors: `torch.Tensor` of shape `(samples,)` or `(channels, samples)`;
  functions handle both.
- All paths use `pathlib.Path` for Windows compatibility.
- `src/` layout — scripts and tests add `src/` to `sys.path` at runtime rather than
  requiring an editable install.

## Local studio and smoke benchmark (Windows)

The repaired environment is `.venv311`; the old `.venv` is retained unchanged.
Python 3.11 and the Microsoft Visual C++ x64 runtime are required. To reproduce
the installed dependencies in another Python 3.11 environment, install
`requirements-lock.txt` (or `requirements-ui.txt` for unpinned UI dependencies).
The Qwen model cache for the local setup is `.tools/huggingface`.

Start the local studio from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-studio.ps1
```

Open <http://127.0.0.1:8501>. Upload a WAV/FLAC up to 60 seconds, or use the
synthetic demo. Ask for a change, inspect or adjust the effect sliders, compare
the original/processed audio, and download a WAV. Both players receive the same
attenuation if needed to prevent clipping; this does not loudness-match them.
Processing is mono. Baseline and audio-conditioned inference are available;
the LoRA option appears after the benchmark adapter has been saved. The starter
uses the downloaded model offline; first-time setup must download the model
before enabling `HF_HUB_OFFLINE`.

Run checks and the benchmark:

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.tools\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
.venv311\Scripts\python.exe -m pytest -q
.venv311\Scripts\python.exe -m pytest -m integration -q
.venv311\Scripts\python.exe scripts\benchmark.py --epochs 3
.venv311\Scripts\python.exe scripts\demo_audio.py
```

The benchmark trains on 12 synthetic signals and evaluates 12 different signals
with different instruction wording, covering all six effects. It compares the
text-only model, the same model with audio features, and a separately LoRA-trained
model. It writes predictions (including invalid outputs), aggregate metrics,
source/processed WAVs, run metadata, and the adapter under `data/benchmark/`.
No target substitution is used. Parameter error is conditional on valid outputs
with a matching effect; always read it alongside validity and effect matching.

This is a reproducible instruction-following smoke experiment: target values
are explicitly stated in English commands. It does **not** demonstrate musical
quality, performance on vague Korean requests, or that audio conditioning helps
when selecting parameters. Those need real music, independently labeled targets,
and listening evaluation. The original demo still uses three Korean examples and
may substitute a target for invalid output; it is not the quantitative benchmark.

## DSP feedback experiment

`llm_music.feedback` adds measured low-/high-shelf energy control without changing
the existing UI or one-shot API. Fixed bands are Low [20,250), Mid [250,4000),
High [4000,20000) Hz. The target is the measured absolute band-energy change,
not an EQ gain label: `10*log10(E_after/E_before)`. Each candidate is applied
once to the **original** waveform, without output normalization or accumulated EQ.

```python
from llm_music.feedback import EnergyTarget, run_one_shot, run_feedback

initial = run_one_shot(audio, 44100, "저음을 3dB 줄여줘", EnergyTarget("low", -3.0))
llm_loop = run_feedback(audio, 44100, initial)
numeric_loop = run_feedback(audio, 44100, initial, method="deterministic")
```

The experiment supplies the structured measurement target explicitly; arbitrary
natural-language target extraction is not evaluated. The LLM receives original
features, previous parameters, actual DSP changes, signed errors and history.
The deterministic comparator is labelled separately and uses `gain += error`
with the initial corner frequency fixed. Both get at most three corrections
after the shared initial evaluation. Invalid outputs have bounded retries;
clipping, inadequate signal energy, and unmet targets are recorded as failures.
No best historical candidate is silently substituted for the last measurement.

After setting the model-cache environment variables above:

```powershell
.venv311\Scripts\python.exe -m pytest tests/test_feedback.py tests/test_benchmark_feedback.py -q
.venv311\Scripts\python.exe scripts/benchmark_feedback.py --smoke --output data/feedback/smoke-new
.venv311\Scripts\python.exe scripts/benchmark_feedback.py --output data/feedback/experiment-new
.venv311\Scripts\python.exe scripts/analyze_feedback.py --output data/feedback/experiment-new
.venv311\Scripts\python.exe scripts/audit_feedback.py --output data/feedback/experiment-new
```

Use a new output directory for each run. A manifest is saved before inference:
36 distinct synthetic signals, six profiles and six target conditions, 44.1 kHz,
1–1.5 seconds, fixed seed. Smoke uses six predetermined cases from that manifest.
The script saves raw prompts/responses, errors at every step, CSV/JSON tables,
FLOAT WAVs and seven PNG figures. Failed final proposals retain the last measured
error for diagnostic MAE but remain failures; measurement coverage is reported.
The primary endpoint is the last measured candidate. Timing includes the shared
initial cost in each branch; model-loading cost is reported separately.

See [the research report](reports/feedback-experiment.md) for actual results,
failure analysis, measurement conventions and limitations. Synthetic target
tracking does not establish musical quality or expert-level mixing ability.

## Controlled feedback follow-up

`feedback_controlled.py` isolates gain correction with fixed corners (Low 150 Hz,
High 6000 Hz) and a shared naive initial gain equal to the requested dB. This is
a controlled feed-forward baseline, **not** an initial LLM prediction or an
optimal reference gain. Long/compact prompts and Qwen 0.5B/3B are compared with
numeric unit-step and secant controllers. The LLM's gain is used verbatim;
Python never supplies the corrected gain to an LLM condition.

The study plan fixes 12 development and 36 held-out cases with disjoint seeds,
waveforms, target magnitudes and instruction wording before any inference. Model
selection uses development success rate, then MAE. A freeze file is required
before the held-out run, which evaluates all three predeclared LLM variants.

The existing CPU environment is retained. Optional CUDA setup in a separate
Python 3.11 environment uses the [official PyTorch 2.8 CUDA 12.8 index](https://pytorch.org/get-started/previous-versions/):

```powershell
# In a new environment, install these first, then requirements-lock.txt:
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
```

Download `Qwen/Qwen2.5-3B-Instruct` to the selected HF_HOME before offline use.
With the model cache set, run each phase sequentially (use a new --root to
repeat the study without overwriting its raw data):

```powershell
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase prepare
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase controlled
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase compact
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase larger
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase freeze
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_controlled.py --phase heldout
.venv311\Scripts\python.exe scripts/analyze_feedback_controlled.py
```

The default root is `data/feedback/controlled_study`. Prompts, source hashes,
model revisions, raw outputs, errors, timings and failures are saved there.
The compact variant removes the original-feature text and simplifies the numeric
format; it is a prompt bundle ablation, not a pure token-length experiment.
GPU model inference uses float16; audio DSP and objective measurements remain
float64 on CPU. Shared-GPU timing should not be treated as a controlled speed
benchmark. See `reports/feedback-controlled-study.md` for measured outcomes.

## Actual 3B one-shot vs feedback

`feedback_paired.py` replaces the naive initial setting with an actual 3B
prediction from original audio features and the user's target. The initial
generation and DSP result are shared exactly by one-shot, feedback, blind
revision, and the two numeric comparators. Corners remain fixed at 150/6000 Hz
to isolate gain control. The blind revision model receives target/current gain
and parameter history but no measured change, error or measured history. The
external evaluator uses the same stopping criterion for all conditions.

The fresh 36-case waveform manifest and prompts are frozen before inference;
the target magnitudes match the prior controlled study for continuity, while
waveforms and seeds are new. No initial gain is assigned in Python. Every
model gain is validated and applied verbatim to the original waveform.

```powershell
.venv311\Scripts\python.exe scripts/benchmark_feedback_paired.py --phase prepare
.venv-feedback-gpu\Scripts\python.exe scripts/benchmark_feedback_paired.py --phase run
# Recreate tables, plots and the independent NumPy audit without new inference:
.venv311\Scripts\python.exe scripts/benchmark_feedback_paired.py --phase analyze
```

Set HF_HOME and HF_HUB_OFFLINE as above. Use a fresh --root for a repeat run.
Raw initial predictions, branch histories, matched-budget blind outputs,
paired tables/plots and audits are stored in `data/feedback/paired_3b`.
See `reports/feedback-paired-3b.md` for the actual results and comparison limits.
