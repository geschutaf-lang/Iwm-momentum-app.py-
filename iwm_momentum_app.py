# -*- coding: utf-8 -*-
import streamlit as st
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="IWM Momentum Picker",
    page_icon="📊",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

.title-block {
    border-left: 4px solid #f59e0b;
    padding: 0.4rem 1rem;
    margin-bottom: 1.5rem;
}
.title-block h1 { font-size: 1.6rem; font-weight: 600; margin: 0; }
.title-block p  { font-size: 0.85rem; color: #6b7280; margin: 0.2rem 0 0; }

.metric-box {
    background: #fefce8;
    border: 1px solid #fde68a;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-box .label { font-size: 0.72rem; color: #92400e; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-box .value { font-size: 1.8rem; font-weight: 600; font-family: 'IBM Plex Mono', monospace; color: #1c1917; margin-top: 4px; }
.metric-box .sub   { font-size: 0.75rem; color: #78716c; margin-top: 2px; }

.winner-card {
    background: #fffbeb;
    border: 2px solid #f59e0b;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
}
.winner-card .ticker { font-size: 2.5rem; font-weight: 600; font-family: 'IBM Plex Mono', monospace; color: #92400e; }
.winner-card .name   { font-size: 1rem; color: #57534e; margin-top: 2px; }
.winner-card .mom    { font-size: 1.2rem; font-weight: 600; color: #15803d; font-family: 'IBM Plex Mono', monospace; margin-top: 12px; }

.cash-card {
    background: #f1f5f9;
    border: 2px solid #94a3b8;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
    text-align: center;
}
.cash-card .label { font-size: 1.4rem; font-weight: 600; color: #334155; }
.cash-card .sub   { font-size: 0.9rem; color: #64748b; margin-top: 6px; }

.pos { color: #15803d; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }
.neg { color: #b91c1c; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }
.tag-pass  { background: #dcfce7; color: #15803d; padding: 2px 10px; border-radius: 99px; font-size: 0.78rem; font-weight: 600; }
.tag-block { background: #fee2e2; color: #b91c1c; padding: 2px 10px; border-radius: 99px; font-size: 0.78rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── 헤더 ──────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <h1>IWM Momentum Picker</h1>
  <p>IWM ETF 구성 상위 20개 종목 | 평균 모멘텀 1위 단일 매수 | 매월 말일 리밸런싱</p>
</div>
""", unsafe_allow_html=True)

# ── 모멘텀 계산 함수 ──────────────────────────────────────────
def avg_momentum(series):
    s = series.dropna()
    if len(s) < 13:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    p   = s.iloc[-1]
    r1  = p / s.iloc[-2]  - 1
    r3  = p / s.iloc[-4]  - 1
    r6  = p / s.iloc[-7]  - 1
    r12 = p / s.iloc[-13] - 1
    return (r1+r3+r6+r12)/4, r1, r3, r6, r12

# ── IWM 상위 20개 종목 자동 수집 ──────────────────────────────
@st.cache_data(ttl=86400)
def get_iwm_top20():
    """
    iShares 공식 페이지에서 IWM 구성 종목을 수집합니다.
    실패 시 최근 기준 상위 20개 하드코딩 폴백 사용.
    """
    # 방법 1: iShares 공식 CSV
    try:
        url = "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=20)
        lines = resp.text.splitlines()
        # 헤더 행 찾기
        start = next(i for i, l in enumerate(lines) if 'Ticker' in l or 'ticker' in l)
        df = pd.read_csv(
            pd.io.common.StringIO('\n'.join(lines[start:])),
            on_bad_lines='skip'
        )
        # 컬럼 정리
        df.columns = [c.strip() for c in df.columns]
        ticker_col = next((c for c in df.columns if c.lower() in ('ticker','symbol')), None)
        weight_col = next((c for c in df.columns if 'weight' in c.lower()), None)
        name_col   = next((c for c in df.columns if 'name' in c.lower()), None)

        if ticker_col and weight_col:
            df[weight_col] = pd.to_numeric(df[weight_col].astype(str).str.replace('%','').str.replace(',',''), errors='coerce')
            df = df.dropna(subset=[ticker_col, weight_col])
            df = df[df[ticker_col].str.len() <= 5]
            df = df[~df[ticker_col].str.contains(r'[^A-Z\-]', na=True)]
            top20 = df.sort_values(weight_col, ascending=False).head(20)
            tickers   = top20[ticker_col].tolist()
            name_map  = dict(zip(top20[ticker_col], top20[name_col])) if name_col else {}
            weight_map = dict(zip(top20[ticker_col], top20[weight_col]))
            return tickers, name_map, weight_map
    except Exception:
        pass

    # 방법 2: Wikipedia / ETF.com 스크래핑 (폴백)
    try:
        url2 = "https://etf.com/IWM"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp2 = requests.get(url2, headers=headers, timeout=15)
        tables = pd.read_html(resp2.text)
        for t in tables:
            if 'Ticker' in t.columns or 'Symbol' in t.columns:
                col = 'Ticker' if 'Ticker' in t.columns else 'Symbol'
                tickers = t[col].dropna().head(20).tolist()
                if len(tickers) >= 10:
                    return tickers, {}, {}
    except Exception:
        pass

    # 방법 3: 하드코딩 폴백 (최근 IWM 상위 20개)
    fallback = {
        'SMCI':  'Super Micro Computer',
        'INSM':  'Insmed Inc',
        'SAIA':  'Saia Inc',
        'MEDP':  'Medpace Holdings',
        'LMNX':  'Luminex Corp',
        'TFSL':  'TFS Financial',
        'UFPI':  'UFP Technologies',
        'STEP':  'StepStone Group',
        'MATX':  'Matson Inc',
        'SKYW':  'SkyWest Inc',
        'CSWI':  'CSW Industrials',
        'MGEE':  'MGE Energy',
        'CALM':  'Cal-Maine Foods',
        'HURN':  'Huron Consulting',
        'ITCI':  'Intra-Cellular Therapies',
        'AAON':  'AAON Inc',
        'AGIO':  'Agios Pharmaceuticals',
        'BOOT':  'Boot Barn Holdings',
        'KRYS':  'Krystal Biotech',
        'DXPE':  'DXP Enterprises',
    }
    return list(fallback.keys()), fallback, {}

# ── 메인 실행 ─────────────────────────────────────────────────
col_btn, col_info = st.columns([2, 3])
with col_btn:
    run = st.button("▶  이번 달 매수 종목 계산", type="primary", use_container_width=True)
with col_info:
    st.caption(f"기준일: {datetime.today().strftime('%Y년 %m월 %d일')}  |  다음 리밸런싱: 이달 마지막 거래일")

if run:
    with st.status("실행 중...", expanded=True) as status:

        # Step 1: 종목 수집
        st.write("IWM 구성 상위 20개 종목 수집 중...")
        try:
            top20, name_map, weight_map = get_iwm_top20()
            st.write(f"종목 확보: {len(top20)}개  —  {', '.join(top20)}")
        except Exception as e:
            st.error(f"종목 수집 실패: {e}")
            st.stop()

        # Step 2: TIP + 종목 가격 데이터
        st.write("Yahoo Finance 가격 데이터 수집 중 (14개월)...")
        try:
            end   = datetime.today()
            start = end - timedelta(days=430)
            raw   = yf.download(
                top20 + ['TIP'],
                start=start.strftime('%Y-%m-%d'),
                end=end.strftime('%Y-%m-%d'),
                auto_adjust=True,
                progress=False
            )
            prices  = raw['Close'] if isinstance(raw.columns, pd.MultiIndex) else raw[['Close']]
            monthly = prices.resample('ME').last()

            available = [
                tk for tk in top20
                if tk in monthly.columns and monthly[tk].notna().sum() >= 5
            ]
            missing = [tk for tk in top20 if tk not in available]
            st.write(f"정상 수집: {len(available)}개  |  누락: {len(missing)}개")
            if missing:
                st.caption(f"누락 종목 (제외): {', '.join(missing)}")
        except Exception as e:
            st.error(f"가격 데이터 수집 실패: {e}")
            st.stop()

        # Step 3: TIP 필터
        st.write("TIP ETF 모멘텀 필터 계산 중...")
        try:
            if 'TIP' not in monthly.columns:
                raise ValueError("TIP 데이터 없음")
            tip_avg, tip_r1, tip_r3, tip_r6, tip_r12 = avg_momentum(monthly['TIP'])
            tip_pass = not np.isnan(tip_avg) and tip_avg > 0
        except Exception as e:
            st.warning(f"TIP 데이터 오류: {e} → 필터 없이 진행")
            tip_avg = np.nan; tip_pass = True
            tip_r1 = tip_r3 = tip_r6 = tip_r12 = np.nan

        # Step 4: 모멘텀 계산
        st.write("종목별 모멘텀 계산 중...")
        rows = []
        for tk in available:
            if tk not in monthly.columns: continue
            m, r1, r3, r6, r12 = avg_momentum(monthly[tk])
            if any(np.isnan(v) for v in [m, r1, r3, r6, r12]): continue
            rows.append({
                'ticker':   tk,
                'name':     name_map.get(tk, '-'),
                'weight':   weight_map.get(tk, np.nan),
                '1M':       round(r1  * 100, 2),
                '3M':       round(r3  * 100, 2),
                '6M':       round(r6  * 100, 2),
                '12M':      round(r12 * 100, 2),
                'avg_mom':  round(m   * 100, 2),
            })

        df = (
            pd.DataFrame(rows)
            .sort_values('avg_mom', ascending=False)
            .reset_index(drop=True)
        )
        df.index += 1
        status.update(label="계산 완료!", state="complete")

    # ── 결과 출력 ─────────────────────────────────────────────
    st.divider()

    # 상단 지표 카드
    c1, c2, c3, c4 = st.columns(4)
    tip_val  = f"{tip_avg*100:+.3f}%" if not np.isnan(tip_avg) else "N/A"
    tip_tag  = '<span class="tag-pass">PASS</span>' if tip_pass else '<span class="tag-block">BLOCK</span>'
    c1.markdown(f"""
    <div class="metric-box">
      <div class="label">TIP 모멘텀 (인플레 필터)</div>
      <div class="value">{tip_val}</div>
      <div class="sub">{tip_tag}</div>
    </div>""", unsafe_allow_html=True)

    c2.markdown(f"""
    <div class="metric-box">
      <div class="label">분석 종목</div>
      <div class="value">{len(df)}</div>
      <div class="sub">IWM 구성 상위 {len(top20)}개 중</div>
    </div>""", unsafe_allow_html=True)

    c3.markdown(f"""
    <div class="metric-box">
      <div class="label">기준일</div>
      <div class="value" style="font-size:1.2rem">{datetime.today().strftime('%Y-%m-%d')}</div>
      <div class="sub">월말 리밸런싱</div>
    </div>""", unsafe_allow_html=True)

    next_m = (datetime.today().replace(day=1) + timedelta(days=32)).replace(day=1)
    c4.markdown(f"""
    <div class="metric-box">
      <div class="label">다음 리밸런싱</div>
      <div class="value" style="font-size:1.2rem">{next_m.strftime('%Y-%m')} 말일</div>
      <div class="sub">매월 마지막 거래일</div>
    </div>""", unsafe_allow_html=True)

    st.divider()

    # 매수 신호
    if not tip_pass:
        st.markdown("""
        <div class="cash-card">
          <div class="label">TIP 필터 차단 — 전량 현금 보유</div>
          <div class="sub">TIP ETF 평균 모멘텀이 음수입니다. 이번 달은 주식을 매수하지 마세요.</div>
        </div>""", unsafe_allow_html=True)
    elif len(df) == 0:
        st.warning("모멘텀을 계산할 수 있는 종목이 없습니다.")
    else:
        best = df.iloc[0]
        wt   = f"비중 {best['weight']:.2f}%" if not np.isnan(best.get('weight', np.nan)) else ""
        st.markdown(f"""
        <div class="winner-card">
          <div style="font-size:0.78rem; color:#92400e; text-transform:uppercase; letter-spacing:0.08em;">이번 달 매수 종목</div>
          <div class="ticker">{best['ticker']}</div>
          <div class="name">{best['name']}  {wt}</div>
          <div class="mom">평균 모멘텀 {best['avg_mom']:+.2f}%</div>
          <div style="margin-top:12px; font-size:0.85rem; color:#78716c;">
            1M {best['1M']:+.2f}% &nbsp;|&nbsp;
            3M {best['3M']:+.2f}% &nbsp;|&nbsp;
            6M {best['6M']:+.2f}% &nbsp;|&nbsp;
            12M {best['12M']:+.2f}%
          </div>
        </div>""", unsafe_allow_html=True)

    # TIP 상세
    with st.expander("TIP ETF 상세 보기"):
        if not np.isnan(tip_avg):
            t1, t2, t3, t4, t5 = st.columns(5)
            t1.metric("1개월",  f"{tip_r1*100:+.3f}%")
            t2.metric("3개월",  f"{tip_r3*100:+.3f}%")
            t3.metric("6개월",  f"{tip_r6*100:+.3f}%")
            t4.metric("12개월", f"{tip_r12*100:+.3f}%")
            t5.metric("평균",   f"{tip_avg*100:+.3f}%",
                      "매수 가능" if tip_pass else "현금 보유")
        st.caption("TIP = iShares TIPS Bond ETF. 양수일 때 위험자산 매수 환경.")

    st.divider()

    # 모멘텀 순위표
    st.subheader("모멘텀 순위표")

    def color_val(val):
        if isinstance(val, (int, float)) and not np.isnan(val):
            return 'color: #15803d; font-weight: 600' if val >= 0 else 'color: #b91c1c; font-weight: 600'
        return ''

    display_df = df[['ticker','name','1M','3M','6M','12M','avg_mom']].copy()
    display_df.columns = ['티커', '종목명', '1M(%)', '3M(%)', '6M(%)', '12M(%)', '평균모멘텀(%)']

    try:
        styled = display_df.style.map(
            color_val,
            subset=['1M(%)', '3M(%)', '6M(%)', '12M(%)', '평균모멘텀(%)']
        )
    except AttributeError:
        styled = display_df.style.applymap(
            color_val,
            subset=['1M(%)', '3M(%)', '6M(%)', '12M(%)', '평균모멘텀(%)']
        )

    st.dataframe(styled, use_container_width=True, height=520)

    # 바 차트
    st.subheader("평균 모멘텀 순위 차트")
    chart = df.set_index('ticker')[['avg_mom']].sort_values('avg_mom')
    chart.columns = ['평균 모멘텀 (%)']
    st.bar_chart(chart)
