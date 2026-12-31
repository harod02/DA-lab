"""Curated universe of 47 Korean-listed ETFs eligible for 연금저축펀드 / IRP research.

All expense ratios (표기 총보수, KOFIA 실부담비용) are verified against KOFIA/KRX disclosures
as of December 2026. Live AUM, trading value, NAV, and price-to-NAV disparity (괴리율) are
fetched dynamically via Naver Finance API in `fetch_data.py`.
"""

from dataclasses import dataclass, asdict
from typing import List
import pandas as pd


@dataclass(frozen=True)
class ETFSpec:
    ticker: str
    name: str
    issuer: str
    category: str           # overseas_equity | bond_safe | dividend_income | domestic_equity
    subcategory: str        # e.g., US_SP500, US_NDX100, TDF, BondMix50, US_Treasury30Y, KR_Bond, Parking, US_DivGrowth, KR_HighDiv, REIT, CoveredCall, KR_KOSPI200, KR_ValueUp, Sector
    role: str               # Core | SafeAsset_Aggressive | SafeAsset_Defensive | Income | Satellite | Benchmark_Compare
    irp_safe_eligible: bool # True if eligible for IRP 30% mandatory safe-asset bucket (100% IRP investable)
    fx_hedged: str          # UH (환노출) | H (환헤지) | KRW (국내원화)
    structure: str          # Passive | Active | Synthetic | CoveredCall
    dist_type: str          # PR_Quarterly | PR_Monthly | PR_Annual | TR
    listed_fee_pct: float   # 표기 총보수 (%)
    real_expense_pct: float # KOFIA 실부담비용 (총보수 + 기타비용 + 매매중개수수료, %)
    benchmark_proxy: str    # US/KR benchmark ticker for tracking/proxy context
    notes: str = ""


ETF_UNIVERSE: List[ETFSpec] = [
    # =========================================================================
    # 1. 해외 주식형 ETF (overseas_equity) — 13종
    # =========================================================================
    ETFSpec("360200", "ACE 미국S&P500", "한국투자신탁운용", "overseas_equity", "US_SP500", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0047, 0.0853, "SPY",
            "S&P500 국내 최저 실부담비용(0.0853%), AUM 4조원대"),
    ETFSpec("360750", "TIGER 미국S&P500", "미래에셋자산운용", "overseas_equity", "US_SP500", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0068, 0.0950, "SPY",
            "국내 최대 규모(21조+)·최고 유동성, 실부담비용 0.095%"),
    ETFSpec("379780", "RISE 미국S&P500", "KB자산운용", "overseas_equity", "US_SP500", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0047, 0.0969, "SPY",
            "저보수 경쟁군, AUM 1.5조원대"),
    ETFSpec("379800", "KODEX 미국S&P500", "삼성자산운용", "overseas_equity", "US_SP500", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0062, 0.1088, "SPY",
            "2025년 TR→PR 전환, 기존 누적배당금 2029년까지 분할지급"),
    ETFSpec("449180", "KODEX 미국S&P500(H)", "삼성자산운용", "overseas_equity", "US_SP500_H", "Benchmark_Compare",
            False, "H", "Passive", "PR_Quarterly", 0.0062, 0.1610, "SPY",
            "환헤지 비교군 (한미 금리차 헤지비용 부담 검증용)"),

    ETFSpec("367380", "ACE 미국나스닥100", "한국투자신탁운용", "overseas_equity", "US_NDX100", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0062, 0.1273, "QQQ",
            "나스닥100 국내 최저 실부담비용(0.1273%), AUM 3.3조원대"),
    ETFSpec("368590", "RISE 미국나스닥100", "KB자산운용", "overseas_equity", "US_NDX100", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0062, 0.1283, "QQQ",
            "최저 수준 실부담비용(0.1283%), AUM 1.5조원대"),
    ETFSpec("133690", "TIGER 미국나스닥100", "미래에셋자산운용", "overseas_equity", "US_NDX100", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0068, 0.1421, "QQQ",
            "2010년 상장 최장 트랙레코드, AUM 11.8조·최고 유동성"),
    ETFSpec("379810", "KODEX 미국나스닥100", "삼성자산운용", "overseas_equity", "US_NDX100", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.0062, 0.1526, "QQQ",
            "2025년 TR→PR 전환, AUM 9.9조원대, 기타/매매비용 상대적 높음"),

    ETFSpec("251350", "KODEX MSCI선진국", "삼성자산운용", "overseas_equity", "Global_Dev", "Core",
            False, "UH", "Passive", "PR_Quarterly", 0.3000, 0.3700, "URTH",
            "미국 외 유럽·일본 등 23개 선진국 분산, 보수 상대적 높음"),
    ETFSpec("381170", "TIGER 미국테크TOP10 INDXX", "미래에셋자산운용", "overseas_equity", "US_Sector", "Satellite",
            False, "UH", "Passive", "PR_Quarterly", 0.4900, 0.5970, "QQQ",
            "미국 빅테크 상위 10종목 집중 투자"),
    ETFSpec("381180", "TIGER 미국필라델피아반도체나스닥", "미래에셋자산운용", "overseas_equity", "US_Sector", "Satellite",
            False, "UH", "Passive", "PR_Quarterly", 0.4900, 0.7093, "SOXX",
            "글로벌 반도체 30종목 집중, 변동성 및 실부담비용 높음"),
    ETFSpec("426030", "TIME 미국나스닥100액티브", "타임폴리오자산운용", "overseas_equity", "US_Active", "Satellite",
            False, "UH", "Active", "PR_Annual", 0.8000, 1.4610, "QQQ",
            "초과수익 추구 액티브 ETF, 실부담비용 연 1.46%로 고비용"),

    # =========================================================================
    # 2. 채권형·안전자산 ETF (bond_safe, IRP 30% 안전자산 적격) — 15종
    # =========================================================================
    # 2A. 공격적 혼합형 (TDF & 주식50·채권50 혼합)
    ETFSpec("442570", "RISE TDF2050액티브 적격", "KB자산운용", "bond_safe", "TDF", "SafeAsset_Aggressive",
            True, "UH", "Active", "PR_Annual", 0.0100, 0.1261, "SPY",
            "주식비중 ~78% 적격 TDF, 표면 실부담 최저(편입 자사ETF 보수 별도 유의)"),
    ETFSpec("0025N0", "TIGER TDF2045 적격", "미래에셋자산운용", "bond_safe", "TDF", "SafeAsset_Aggressive",
            True, "UH", "Passive", "PR_Annual", 0.1900, 0.3069, "SPY",
            "2025.03 상장 TDF 최대 AUM(7,500억+), 패시브 글로벌주식+단기채 구조"),
    ETFSpec("434060", "KODEX TDF2050액티브 적격", "삼성자산운용", "bond_safe", "TDF", "SafeAsset_Aggressive",
            True, "UH", "Active", "PR_Quarterly", 0.3000, 0.4232, "SPY",
            "2022.06 상장 검증된 트랙레코드, 글로벌 분산+분기배당"),
    ETFSpec("438080", "ACE 미국S&P500미국채혼합50액티브", "한국투자신탁운용", "bond_safe", "BondMix50", "SafeAsset_Aggressive",
            True, "UH", "Active", "PR_Monthly", 0.1500, 0.2380, "SPY",
            "S&P500 50% + 미국채 50% 안전자산 적격, AUM 1.2조+, 실부담 0.238%"),
    ETFSpec("438100", "ACE 미국나스닥100미국채혼합50액티브", "한국투자신탁운용", "bond_safe", "BondMix50", "SafeAsset_Aggressive",
            True, "UH", "Active", "PR_Monthly", 0.1500, 0.2710, "QQQ",
            "나스닥100 50% + 미국채 50%, 나스닥 혼합형 중 최저 실부담·최대 AUM"),
    ETFSpec("435420", "TIGER 미국나스닥100채권혼합50", "미래에셋자산운용", "bond_safe", "BondMix50", "SafeAsset_Aggressive",
            True, "UH", "Passive", "PR_Quarterly", 0.2500, 0.3899, "QQQ",
            "나스닥100 + 국내 단기채 혼합 패시브, 변동성 완화 우수"),
    ETFSpec("284430", "KODEX 200미국채혼합50", "삼성자산운용", "bond_safe", "BondMix50", "SafeAsset_Aggressive",
            True, "UH", "Passive", "PR_Quarterly", 0.3500, 0.6228, "069500.KS",
            "코스피200 50% + 미국10년국채 50%, AUM 1.6조이나 실부담 0.62%로 높음"),

    # 2B. 순수 채권 방어형 (미국 장기채 H/UH + 국내 국고채/종합채)
    ETFSpec("484790", "KODEX 미국30년국채액티브(H)", "삼성자산운용", "bond_safe", "US_Treasury30Y_H", "SafeAsset_Defensive",
            True, "H", "Active", "PR_Monthly", 0.0150, 0.0551, "TLT",
            "미국30년국채 환헤지 최저 실부담(0.0551%), 월배당"),
    ETFSpec("453850", "ACE 미국30년국채액티브(H)", "한국투자신탁운용", "bond_safe", "US_Treasury30Y_H", "SafeAsset_Defensive",
            True, "H", "Active", "PR_Monthly", 0.0500, 0.1339, "TLT",
            "미국30년국채 환헤지 최대 규모(1.4조+), 실물 채권+월배당"),
    ETFSpec("476760", "ACE 미국30년국채액티브", "한국투자신탁운용", "bond_safe", "US_Treasury30Y_UH", "SafeAsset_Defensive",
            True, "UH", "Active", "PR_Monthly", 0.0500, 0.1282, "TLT",
            "미국30년국채 환노출(UH) 대표, 헤지비용 없이 달러+금리 동시 노출"),
    ETFSpec("471230", "KODEX 국고채10년액티브", "삼성자산운용", "bond_safe", "KR_Bond", "SafeAsset_Defensive",
            True, "KRW", "Active", "PR_Annual", 0.0150, 0.0372, "148070.KS",
            "국내 국고채 10년 초저비용(0.0372%), 환율 리스크 없는 원화 방어자산"),
    ETFSpec("273130", "KODEX 종합채권(AA-이상)액티브", "삼성자산운용", "bond_safe", "KR_Bond", "SafeAsset_Defensive",
            True, "KRW", "Active", "PR_Annual", 0.0450, 0.0878, "148070.KS",
            "국내 우량채권 4,000여 종목 분산, AUM 3.2조원대, 중기 듀레이션"),

    # 2C. 초단기·파킹 방어형
    ETFSpec("459580", "KODEX CD금리액티브(합성)", "삼성자산운용", "bond_safe", "Parking", "SafeAsset_Defensive",
            True, "KRW", "Synthetic", "PR_Annual", 0.0200, 0.0350, "SHY",
            "CD91일물 금리 추종 파킹형, AUM 6.2조·초고유동성, 실부담 0.035%"),
    ETFSpec("423160", "KODEX KOFR금리액티브(합성)", "삼성자산운용", "bond_safe", "Parking", "SafeAsset_Defensive",
            True, "KRW", "Synthetic", "PR_Annual", 0.0500, 0.0630, "SHY",
            "한국 무위험지표금리(KOFR) 추종, AUM 3.8조"),
    ETFSpec("488770", "KODEX 머니마켓액티브", "삼성자산운용", "bond_safe", "Parking", "SafeAsset_Defensive",
            True, "KRW", "Active", "PR_Annual", 0.0500, 0.0649, "SHY",
            "실물 초단기채(MMF형), AUM 12.2조 압도적 1위, 비합성 구조"),

    # =========================================================================
    # 3. 배당·인컴형 ETF (dividend_income) — 10종
    # =========================================================================
    ETFSpec("458730", "TIGER 미국배당다우존스", "미래에셋자산운용", "dividend_income", "US_DivGrowth", "Income",
            False, "UH", "Passive", "PR_Monthly", 0.0100, 0.1081, "SCHD",
            "한국판 SCHD 규모 1위(4.68조)·실부담 최저(0.1081%), 월배당"),
    ETFSpec("402970", "ACE 미국배당다우존스", "한국투자신탁운용", "dividend_income", "US_DivGrowth", "Income",
            False, "UH", "Passive", "PR_Monthly", 0.0100, 0.1465, "SCHD",
            "2021년 상장 최장 트랙레코드, 거래대금 상위, 월배당"),
    ETFSpec("446720", "SOL 미국배당다우존스", "신한자산운용", "dividend_income", "US_DivGrowth", "Income",
            False, "UH", "Passive", "PR_Monthly", 0.0100, 0.1651, "SCHD",
            "국내 최초 월배당 SCHD, AUM 1조원대"),
    ETFSpec("489250", "KODEX 미국배당다우존스", "삼성자산운용", "dividend_income", "US_DivGrowth", "Income",
            False, "UH", "Passive", "PR_Monthly", 0.0099, 0.1753, "SCHD",
            "표기보수 최저(0.0099%)이나 실부담비용(0.1753%)은 4사 중 최고"),

    ETFSpec("0105E0", "SOL 코리아고배당", "신한자산운용", "dividend_income", "KR_HighDiv", "Income",
            False, "KRW", "Passive", "PR_Monthly", 0.1500, 0.2646, "161510.KS",
            "국내 고배당 ETF 중 저비용(0.2646%), AUM 5,000억+, 상장 이력 짧음"),
    ETFSpec("161510", "PLUS 고배당주", "한화자산운용", "dividend_income", "KR_HighDiv", "Income",
            False, "KRW", "Passive", "PR_Monthly", 0.2300, 0.3427, "161510.KS",
            "2012년 상장 국내 고배당 대표(AUM 2.19조), 월배당 전환·장기 검증"),
    ETFSpec("466940", "TIGER 은행고배당플러스TOP10", "미래에셋자산운용", "dividend_income", "KR_HighDiv", "Income",
            False, "KRW", "Passive", "PR_Monthly", 0.3000, 0.3820, "161510.KS",
            "국내 은행·보험 고배당 집중, 금융업종 편중 리스크 유의"),
    ETFSpec("329200", "TIGER 리츠부동산인프라", "미래에셋자산운용", "dividend_income", "REIT", "Income",
            False, "KRW", "Passive", "PR_Monthly", 0.2900, 0.1587, "329200.KS",
            "맥쿼리인프라·국내 상장리츠 분산, AUM 1.5조, 금리 민감·재간접 구조"),

    # 커버드콜 검증 비교군 (보조·위성 제한적 검토)
    ETFSpec("486290", "TIGER 미국나스닥100타겟데일리커버드콜", "미래에셋자산운용", "dividend_income", "CoveredCall", "Benchmark_Compare",
            False, "UH", "CoveredCall", "PR_Monthly", 0.2500, 0.4510, "QYLD",
            "커버드콜 검증 비교군: 고분배(목표 15%) vs 상승장 상방 제한·원금잠식 검증"),
    ETFSpec("458760", "TIGER 미국배당다우존스타겟커버드콜2호", "미래에셋자산운용", "dividend_income", "CoveredCall", "Benchmark_Compare",
            False, "UH", "CoveredCall", "PR_Monthly", 0.3900, 0.5690, "SCHD",
            "커버드콜 검증 비교군: SCHD 기반 옵션매도(+7% 프리미엄), 실부담 0.57%"),

    # =========================================================================
    # 4. 국내 주식형 ETF (domestic_equity) — 9종
    # =========================================================================
    ETFSpec("148020", "RISE 200", "KB자산운용", "domestic_equity", "KR_KOSPI200", "Core",
            False, "KRW", "Passive", "PR_Quarterly", 0.0170, 0.0474, "069500.KS",
            "코스피200 최저 실부담비용(0.0474%), AUM 3.3조·유동성 충분"),
    ETFSpec("105190", "ACE 200", "한국투자신탁운용", "domestic_equity", "KR_KOSPI200", "Core",
            False, "KRW", "Passive", "PR_Quarterly", 0.0170, 0.0596, "069500.KS",
            "코스피200 실부담 2위(0.0596%), AUM 1.08조"),
    ETFSpec("102110", "TIGER 200", "미래에셋자산운용", "domestic_equity", "KR_KOSPI200", "Core",
            False, "KRW", "Passive", "PR_Quarterly", 0.0500, 0.0814, "069500.KS",
            "대형 AUM(8.9조)·고유동성 + 낮은 실부담비용(0.0814%) 균형"),
    ETFSpec("278530", "KODEX 200TR", "삼성자산운용", "domestic_equity", "KR_KOSPI200", "Core",
            False, "KRW", "Passive", "TR", 0.0500, 0.0993, "069500.KS",
            "국내주식형 TR(2025년 세법개정 제외로 자동재투자 유지!), AUM 6.2조"),
    ETFSpec("069500", "KODEX 200", "삼성자산운용", "domestic_equity", "KR_KOSPI200", "Core",
            False, "KRW", "Passive", "PR_Quarterly", 0.1500, 0.1787, "069500.KS",
            "국내 대표 AUM 21조·유동성 1위이나 실부담(0.1787%)이 RISE 대비 3.8배"),

    ETFSpec("495050", "RISE 코리아밸류업", "KB자산운용", "domestic_equity", "KR_ValueUp", "Satellite",
            False, "KRW", "Passive", "PR_Monthly", 0.0080, 0.0639, "069500.KS",
            "코리아밸류업 최대 AUM(7,200억+)·최저권 실부담(0.0639%)"),
    ETFSpec("496080", "TIGER 코리아밸류업", "미래에셋자산운용", "domestic_equity", "KR_ValueUp", "Satellite",
            False, "KRW", "Passive", "PR_Monthly", 0.0080, 0.1313, "069500.KS",
            "표기보수 0.008%이나 매매중개수수료(0.107%)로 실부담 0.131%"),
    ETFSpec("495850", "KODEX 코리아밸류업", "삼성자산운용", "domestic_equity", "KR_ValueUp", "Satellite",
            False, "KRW", "Passive", "PR_Monthly", 0.0080, 0.1478, "069500.KS",
            "밸류업 거래대금 1위이나 매매중개수수료(0.123%)로 실부담 0.148%"),
    ETFSpec("091160", "KODEX 반도체", "삼성자산운용", "domestic_equity", "KR_Sector", "Satellite",
            False, "KRW", "Passive", "PR_Annual", 0.4500, 0.5728, "069500.KS",
            "국내 반도체 섹터 대표(AUM 3.6조), 고변동성·고보수 위성 비교군"),
]


# Long-term (2015-2026) proxy tickers for 12-year stress testing
PROXY_TICKERS = {
    "SPY": "US S&P 500 (USD TR)",
    "QQQ": "US Nasdaq 100 (USD TR)",
    "SCHD": "US Dividend Growth / Dow Jones 100 (USD TR)",
    "URTH": "MSCI World Developed (USD TR)",
    "TLT": "US Treasury 20+ Year (USD TR)",
    "IEF": "US Treasury 7-10 Year (USD TR)",
    "SHY": "US Treasury 1-3 Year / Short-Term (USD TR)",
    "QYLD": "US Nasdaq 100 Covered Call (USD TR)",
    "XYLD": "US S&P 500 Covered Call (USD TR)",
    "069500.KS": "KR KOSPI 200 (KRW TR)",
    "148070.KS": "KR Treasury 10Y (KRW TR)",
    "161510.KS": "KR High Dividend (KRW TR)",
    "KRW=X": "USD/KRW FX Rate",
}


def get_universe_df() -> pd.DataFrame:
    """Return the curated ETF universe as a DataFrame."""
    return pd.DataFrame([asdict(item) for item in ETF_UNIVERSE])
