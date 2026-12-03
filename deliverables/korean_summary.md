# 한국어 요약 — CIFAR-10 few-step diffusion sampling: calibration 기반 시간 격자 연구

*저자: 김시현 (학번 2026-25433). 모든 수치는 `results/`의 결과 파일에서 생성됨.*

## 무엇을 했나
- **모델·코드**: 공식 CIFAR-10 DDPM EMA 체크포인트(MD5 일치, 35.7M 파라미터)와 공식 DPM-Solver 예제 코드
  (commit `52bc3fb`, 수정 없음). 임의 시간 격자를 받는 샘플러는 공식 multistep 루프를 그대로 복사한 것이며,
  공식 `sample()` 및 공식 runner와 **비트 단위로 동일**함을 24개 테스트로 확인.
- **비교 조건**: solver 2종(DDIM, DPM-Solver++(2M)) × 격자 3종(G1 uniform-t, G2 uniform-λ, G3 calibrated)
  × NFE {5, 10, 20} × noise seed 3개(각 5k장, FID-5k). 10 NFE 핵심 조건은 50k장 FID-50k로 재확인.
  NFE는 실제 U-Net 호출 수를 세어 검증함.
- **G3 (확장)**: 128개 calibration 궤적에서 DDIM의 국소 step-doubling 오차 e_j를 64개 λ-구간별로 측정하고,
  구간 질량 q_j = 0.2/M + 0.8·w_j/Σw (w ∝ e^{1/4})의 CDF를 역변환해 고정 격자를 만듦. 샘플링 시 추가 호출 없음.
  규칙·지수·floor는 FID를 보기 전에 고정하고 git commit으로 동결함.

## 주요 결과
| 10 NFE | G1 uniform-t | G2 uniform-λ | G3 calibrated | FID-50k (G2 → G3) |
|---|---|---|---|---|
| DDIM | 21.38 ± 0.22 | 25.66 ± 0.44 | **19.01 ± 0.19** | 20.98 → **14.33** |
| 2M | 12.90 ± 0.08 | 11.84 ± 0.20 | **9.78 ± 0.10** | 7.03 → **5.06** |

1. **G3는 6개 solver×NFE 조건 모두에서 두 기본 격자(G1·G2)보다 FID-5k가 낮았음.** G2 대비 paired 차이는 모든 조건에서 3개 seed
   모두 같은 부호. 10 NFE에서 DDIM −6.65 ± 0.33(25.9%), 2M −2.06 ± 0.14(17.4%). 20 NFE에서는 이득이 작아짐
   (2M −0.48). Precision/recall도 G2보다 낮아진 조건이 없음. 2M+G3(10 NFE, 9.78)는 공식 3M solver(10.04)와 비슷하거나
   약간 좋음. 다만 G3 10 NFE가 G2 20 NFE에는 미치지 못하므로 "NFE 절감"을 주장하지는 않음.
2. **그러나 설계 근거는 지지되지 않음 (부정적 결과).** G3는 5/10 NFE에서 256-NFE ODE teacher와의 endpoint MSE가 세 격자 중
   **가장 큼**. 즉 ODE를 더 정확히 푸는 것이 아님. 사전 등록한 reverse-weight ablation(18.66 ± 0.14)은 G3(19.01)보다
   약간 낮음. 두 격자가 거의 같아서 이 실험으로는 오차가 큰 구간의 위치가 중요한지 판단할 수 없음. "가운데가 촘촘한
   격자 모양"이 개선의 원인이라는 설명은 가설로 남김. 사후 진단 결과, λ < −1.4 구간의 오차는 끝점에서 12–33배
   증폭되고 λ > 0 구간은 1.0–1.8배라서, 국소 오차는 전역 오차의 좋은 지표가 아님.
3. **재현은 부분적.** DPM-Solver 논문 Table 4의 DDIM(quadratic) 행은 재현됨(13.43 vs 13.58, 6.89 vs 6.94).
   Table 6의 DPM-Solver-1/uniform-λ 행은 재현되지 않음(10 NFE 20.98 vs 16.69). 이 차이를 본 뒤 사후적으로 추가한
   논문 당시 코드(commit `8575f52`) 실행도 차이를 좁히지 못함(Type-1 20.35, Type-2 24.59). 원인은 미해결로 보고함.

## 비용
- Calibration: U-Net image-evaluation 49,152회, GPU 26.5초, 1회만 필요. 샘플링 시간은 G1/G2와 같음
  (10 NFE에서 이미지당 약 4.9 ms).
- 전체 GPU 사용량: **2.15 device-hours / 예산 10** (H100 NVL, 테스트·pilot·중단된 실행 포함,
  `results/budget_ledger.csv`).

## 한계
FID-5k는 편향이 있고 seed 3개로는 강한 유의성을 주장할 수 없음. 50k 확인은 seed 1개. 체크포인트·데이터셋도 각 1개.
Precision/recall은 VGG가 아닌 Inception feature 기반. G3의 이득이 왜 생기는지는 검증되지 않음. "마지막 큰 step이
denoising jump처럼 작동한다"는 설명은 가설일 뿐임.

## 역할 분담 (AI 사용 고지)
주제 선정, 실험 계획, 전체 방향 설정과 진행 조율은 저자가 했음. AI 코딩 도구(Claude Code)는 코딩과 표·그림 제작에
사용했고, 계획에 따른 실험 실행과 글 초안 작성도 맡았음.

## 사용자가 직접 해야 할 일
- AI 사용 고지가 강의 규정 형식에 맞는지 최종 확인(이름·학번과 역할 분담은 반영됨).
- eTL 제출(이 작업에서는 어떤 외부 업로드나 제출도 하지 않음).

## 경로
- 최종 보고서: `deliverables/final_report.pdf`, LaTeX 소스: `report/` 및 `deliverables/final_report_source.zip`
- 제안서: `deliverables/proposal/proposal.pdf`
- 코드/재현: `README.md`, `deliverables/REPRODUCIBILITY.md`, `deliverables/AI_USAGE.md`, `DECISIONS.md`, `STATUS.md`
