# DA-lab: 한국 개인연금(연금저축 + IRP) 자산 운용 정량 리서치 랩

> **기준일**: 2026년 12월 31일  
> **리서치 목표**: 연금저축펀드(연 600만 원) + 개인형 IRP(연 300만 원) 병행 운용을 통해 **10년 이상 장기 적립식 자산 증식**을 달성하기 위한 국내·해외 투자 ETF 스크리닝, 이중 백테스트 검증 및 모델 포트폴리오 의사결정 지원

---

## 핵심 결론 요약 (Executive Summary)

1. **'제로보수 함정'을 넘어 실부담비용으로 선별하라**: 국내 상장 미국 대표지수 ETF의 표기 총보수는 `0.0047%~0.0068%` 수준이나, 실제 수익률을 잠식하는 **KOFIA 실부담비용(총보수 + 기타비용 + 매매중개수수료)**은 `0.085%~0.175%`로 14~25배 차이가 납니다.
   - **미국 S&P500**: `ACE 미국S&P500(360200, 0.085%)` / `TIGER 미국S&P500(360750, 0.095%, AUM 21.3조)`
   - **미국 나스닥100**: `ACE 미국나스닥100(367380, 0.127%)` / `TIGER 미국나스닥100(133690, 0.142%, AUM 11.8조)`
   - **미국 배당성장**: `TIGER 미국배당다우존스(458730, 0.108%, AUM 4.68조)`
   - **국내 주식·고배당**: `RISE 200(148020, 0.047%)`, `KODEX 200TR(278530, 자동재투자 TR 유지)`, `PLUS 고배당주(161510)`, `RISE 코리아밸류업(495050, 0.064%)`
2. **IRP 안전자산 30%의 승자 — 공격적 혼합형(`채권혼합50` · `적격 TDF`)**: 12년 단독 IRP 백테스트(월 25만 원 적립, 원금 3,600만 원) 결과 **`나스닥100+미국채혼합50`이 샤프지수(0.640)·칼마지수(0.662) 1위**(최종 9,792만 원, XIRR 15.64%), **`적격 TDF2050`이 최종자산 1위**(1억 163만 원, XIRR 16.20%)를 기록했습니다. 반면 `미국 30년국채(H)`는 금리 급등 + 환헤지 비용의 이중 타격으로 7,296만 원(MDD -23.83%)의 최하위 성과를 보였습니다.
3. **장기 적립식은 환노출(UH) 압승 & 커버드콜 코어 배제 확정**:
   - 12년 원화 기준 S&P500은 **환노출(CAGR 14.78%, MDD -30.16%)**이 환헤지(CAGR 12.02%, MDD -33.74%)를 수익률·방어력 모두에서 압도했습니다.
   - 커버드콜은 분배금을 100% 재투자해도 12년 적립 최종자산이 일반 지수 대비 **36~49% 축소**(나스닥100 3.97억 vs QYLD 프록시 2.03억)되었으며, 국내 타겟 커버드콜 3.5년 실데이터에서도 일반 지수 대비 총수익 열위가 검증되어 코어에서 배제했습니다.
4. **2026년 7월 외국납부세액공제 반영 세후 효과**: 연 900만 원 × 12년(원금 1억 800만 원) 적립 + 세액공제 환급금(13.2~16.5%) 매년 재투자 시, 연금계좌는 일반 과세계좌 대비 세후 최종자산 **+3,493만~4,480만 원** 우위를 확보합니다.
5. **확정 3대 모델 포트폴리오 (월 75만 원: 연금저축 50만 + IRP 25만)**:
   - **모델 A (기본 추천, 5종목)**: 핵심 성장·채권혼합 균형형 — 12년 XIRR **16.29%**, 최종 **3.07억 원**, 실부담 **0.111%**
   - **모델 B (샤프 1위, 6종목)**: 글로벌·국내 배당성장 분산형 — 12년 샤프 **0.752** / 3.5년 국내 실데이터 샤프 **1.225** (XIRR **18.17%**)
   - **모델 C (최대 성장, 3종목)**: 초장기 성장 극대화형 — 12년 XIRR **17.54%**, 최종 **3.33억 원**

---

## 리서치 리포트 목차 (`docs/`)

1. [**01. 리서치 프레임워크 및 2026년 세제·제도 가이드**](docs/01_research_framework.md)  
   연금저축 vs IRP 제약, 2026년 7월 시행 외국납부세액공제(0.55배), 해외 TR 전환 vs 국내 TR 유지, 4대 축 스코어링 설계
2. [**02. 47개 국내·해외 ETF 정량 스크리닝 및 종목 선정 리포트**](docs/02_etf_screening_report.md)  
   '제로보수 함정' 분석, 4대 자산군 × 세부 카테고리별 Top 2~3 비교표 및 선정·탈락 근거
3. [**03. 이중 백테스트 정량 분석 리포트**](docs/03_backtest_analysis.md)  
   12년 장기 프록시 스트레스 테스트(2015~2026) + 실제 국내 상장 ETF 검증(2023.07~2026.12) + IRP 30% 대결 + 환율/커버드콜/세후 시뮬레이션
4. [**04. 전략별 모델 포트폴리오 및 운용 실행 가이드**](docs/04_model_portfolios.md)  
   연금저축(월 50만)·IRP(월 25만) 분리 배분표, 3~6종목 매수 수칙, 월간 분석·분기 리밸런싱 체크리스트
5. [**05. 2027년 가상 투자 시뮬레이션 및 월간 분석·분기 재반영 가이드**](docs/05_paper_trading_2027.md)  
   2027년 1월 계좌별 정수 주 매수 주문서, [월간 분석 샘플](docs/monthly/2026_12_dress_rehearsal_monthly_analysis.md), [분기 리뷰 샘플](docs/reviews/2026_Q4_dress_rehearsal_review.md), 매월 전략 분석·분기말(3·6·9·12월) 리밸런싱 및 전략 개정(`v1→v2`) 거버넌스 루프

---

## 저장소 구조

```text
DA-lab/
├── .github/workflows/
│   ├── monthly_analysis.yml     # 매월 말일 18:00 KST 월간 전략 분석 자동 실행·커밋
│   └── quarterly_review.yml     # 분기말(3/31, 6/30, 9/30, 12/30 18:30 KST) 공식 평가·Issue 알림
├── README.md
├── requirements.txt
├── config/
│   └── strategy_v1_2027Q1.json  # 버전 관리형 모델 포트폴리오·월간 분석·분기 평가 규칙
├── docs/
│   ├── 01_research_framework.md
│   ├── 02_etf_screening_report.md
│   ├── 03_backtest_analysis.md
│   ├── 04_model_portfolios.md
│   ├── 05_paper_trading_2027.md
│   ├── monthly/                 # 매월 자동 생성 월간 전략 분석 리포트
│   └── reviews/                 # 분기말 자동 생성 사후 평가·전략 피드백 리포트
├── src/
│   ├── universe.py              # 47개 후보 ETF 메타데이터 (KOFIA 실부담비용·IRP 적격 여부)
│   ├── fetch_data.py            # Naver Finance 실시간 스냅샷 + yfinance/FDR 수정주가·12년 프록시 수집
│   ├── screen_etfs.py           # 4대 축 정량 스코어카드 산출
│   ├── backtest.py              # 이중 백테스트 엔진 (12년 프록시 + 국내 실데이터 + 세후 시뮬레이션)
│   ├── paper_portfolio.py       # 2027년 1월+ 계좌별 정수 주 가상 투자 시뮬레이터 (분배금·IRP 70%·분기 리밸런싱)
│   ├── monthly_analysis.py      # 매월 전략 분석·조기경보·익월 적립 우선배분 리포트 생성기
│   ├── quarterly_review.py      # 분기말 가설 사후 검증·종목 건전성 감사·전략 재반영 제안 엔진
│   ├── ci_runner.py             # GitHub Actions용 KST 월말/분기말 자동 실행 오케스트레이터
│   ├── send_email.py            # 월간·분기 리포트 HTML 변환 및 차트 첨부 Gmail 자동 발송기
│   ├── visualize.py             # 리서치 시각화 차트 5종 생성
│   ├── visualize_sim.py         # 가상 투자 성과·시간가중수익률 차트 생성
│   └── run_all.py               # 전체 파이프라인 원클릭 재현 실행기
└── data/
    ├── raw/                     # 수집 시세 및 실시간 스냅샷 CSV
    ├── processed/               # ETF 스코어카드 및 백테스트 결과 CSV
    ├── simulation/              # 가상 투자 원장, 2027-01 주문서, 월간/분기 리뷰 JSON/CSV
    └── charts/                  # 리포트용 시각화 차트 PNG 6종
```

---

## 자동화 스케줄 (GitHub Actions + Gmail 발송) & 수동 실행 방법

- **매월 전략 분석 (`.github/workflows/monthly_analysis.yml`)**: 매월 말일 `18:00 KST` (12월은 KRX 폐장일 30일) 자동 실행 → 최신 시세·스코어카드·가상 투자 원장·월간 분석 리포트(`docs/monthly/`) 자동 커밋 + **Gmail HTML 리포트·차트 발송**
- **분기말 공식 평가 (`.github/workflows/quarterly_review.yml`)**: 매년 `3/31, 6/30, 9/30, 12/30 18:30 KST` 자동 실행 → 분기 사후 검증 리포트(`docs/reviews/`) 커밋 + **GitHub Issue 및 Gmail 자동 발송**
- **Gmail 발송 활성화**: 저장소 `Settings → Secrets and variables → Actions`에 `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` 등록 (상세 절차: [05_paper_trading_2027.md](docs/05_paper_trading_2027.md#43-gmail-자동-발송-설정-github-actions-secrets))

```bash
# 1. 가상환경 구성 및 의존성 설치
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 전체 리서치 파이프라인 재실행 (시세 수집 -> 스크리닝 -> 이중 백테스트 -> 차트)
.venv/bin/python -m src.run_all

# 3. 2027년 1월+ 실전 가상 투자 트래커 업데이트 및 매월 전략 분석 (예: 2027-01)
.venv/bin/python -m src.paper_portfolio --mode live
.venv/bin/python -m src.monthly_analysis --live --month 2027_01 --m-start 2027-01-01 --m-end 2027-01-31 --cum-start 2027-01-01

# 4. 분기말 재분석 및 전략 재반영 리포트 생성 (예: 2027-Q1)
.venv/bin/python -m src.quarterly_review --live --period 2027_Q1 --q-start 2027-01-01 --q-end 2027-03-31 --cum-start 2027-01-01
```
