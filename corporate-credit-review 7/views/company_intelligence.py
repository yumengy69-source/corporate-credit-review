from html import escape
import streamlit as st
import pandas as pd
from src.charts import outlook, CHART_CONFIG
from src.data_loader import PRED, COMPONENTS
from src.decision_engine import normalize, capacity
from src.scenario_state import select_company, pick_company
from src.ui_helpers import STATUS_CLASS

NAMES = ['Leverage', 'Liquidity', 'Current profitability', 'Accumulated profitability']
COLORS = ['#6d8e78', '#d3b475', '#d59472', '#a0afa1']
RATIOS = [
    ('EBIT / Total Assets', 'profitability', True),
    ('Total Liabilities / Total Assets', 'leverage', True),
    ('Current Assets / Total Assets', 'current_asset_share', True),
    ('Revenue / Total Assets', 'asset_turnover', False),
    ('Current Assets / Current Liabilities', 'current_ratio', False),
    ('Retained Earnings / Total Assets', 'retained_earnings_ratio', True),
]


def show(d, s):
    ids = d.company_id.tolist()
    current = st.session_state.selected_company
    if current not in ids:
        current = ids[0]
    if st.session_state.get('company_picker') != current:
        st.session_state.company_picker = current
    pos = ids.index(current)

    a, b, c = st.columns([3, 1, 1], vertical_alignment='bottom')
    a.selectbox('Search Company ID', ids, key='company_picker', on_change=pick_company)
    b.button('← Previous', disabled=pos == 0, on_click=select_company, args=(ids[max(0, pos - 1)],), use_container_width=True)
    c.button('Next →', disabled=pos == len(ids) - 1, on_click=select_company, args=(ids[min(len(ids) - 1, pos + 1)],), use_container_width=True)

    r = d.iloc[pos]
    k = capacity(len(d), s.capacity_pct)
    state = STATUS_CLASS[r.status]

    st.markdown(
        f'''<div class="profile-hero">
            <div>
                <div class="eyebrow">COMPANY DOSSIER / OUTCOME FY {r.target_year}</div>
                <div class="profile-id">{escape(current)}</div>
                <span class="status-chip {state}">{escape(r.status)}</span>
            </div>
            <div class="profile-stat">
                <div class="eyebrow">PRIORITY RANK</div>
                <strong>#{r['rank']:,}</strong>
            </div>
            <div class="profile-stat profile-value">
                <div class="eyebrow">EXPECTED NET REVIEW VALUE (HYPOTHETICAL)</div>
                <strong>${r.net_value:,.2f}</strong>
            </div>
        </div>''',
        unsafe_allow_html=True,
    )

    with st.container(border=True, key='journey_card'):
        st.markdown('<div class="journey-header"><h3>Explainable Decision Journey</h3></div>', unsafe_allow_html=True)
        st.markdown(
            f'''<div class="journey-grid-wrapper"><div class="journey-grid">
                <div class="journey-branch forecast">
                    <div class="eyebrow">01 / FORECAST BRANCH</div>
                    <div class="journey-label">Expected deterioration</div>
                    <div class="journey-value">{r.expected_deterioration:.3f} <small>pp</small></div>
                    <div class="journey-small">ML prediction {r[PRED]:+.2f} pp</div>
                </div>
                <div class="journey-branch financial">
                    <div class="eyebrow">02 / FINANCIAL BRANCH</div>
                    <div class="journey-label">Financial vulnerability</div>
                    <div class="journey-value">{r.F:.3f}</div>
                </div>
                <div class="junction">
                    <svg viewBox="0 0 48 180" preserveAspectRatio="none" aria-hidden="true">
                        <path d="M0 44 H12 Q23 44 23 55 V90 M0 136 H12 Q23 136 23 125 V90 H45 M37 83 L45 90 L37 97" fill="none" stroke="#839181" stroke-width="1.7" vector-effect="non-scaling-stroke"/>
                    </svg>
                </div>
                <div class="journey-step priority">
                    <div class="eyebrow">03 / PRIORITY</div>
                    <div class="journey-label">Priority score</div>
                    <div class="journey-value">{r.priority:.3f}</div>
                </div>
                <div class="step-arrow">→</div>
                <div class="journey-step net">
                    <div class="eyebrow">04 / NET VALUE</div>
                    <div class="journey-label">Expected net review value</div>
                    <div class="journey-value">${r.net_value:,.2f}</div>
                </div>
                <div class="step-arrow">→</div>
                <div class="journey-step final">
                    <div class="eyebrow">05 / ALLOCATION</div>
                    <span class="status-chip {state}">{escape(r.status)}</span>
                    <div class="journey-label">Priority rank</div>
                    <div class="journey-value">#{r['rank']:,}</div>
                    <div class="journey-small">{k:,} review slots / {len(d):,} firms</div>
                </div>
            </div></div>''',
            unsafe_allow_html=True,
        )

    a, b = st.columns([1.18, 1], gap='medium')
    w = normalize(s.weights)
    vals = r[COMPONENTS].to_numpy(dtype=float)
    contrib = w * vals

    with a:
        with st.container(border=True, key='outlook_card'):
            st.subheader('Profitability Outlook')
            st.markdown(
                f'<div class="outlook-change"><span>Predicted profitability change</span><strong>{r[PRED]:+.2f} pp</strong></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(outlook(r), use_container_width=True, config=CHART_CONFIG)

    with b:
        with st.container(border=True, key='vulnerability_card'):
            st.subheader('Financial Vulnerability')
            segments = ''.join(f'<span style="width:{100*x:.8f}%;background:{c}"></span>' for x, c in zip(contrib, COLORS))
            rows = ''.join(
                f'<div class="contribution"><i style="background:{c}"></i><span>{n}</span><b>{x:.3f}</b></div>'
                for n, c, x in zip(NAMES, COLORS, contrib)
            )
            st.markdown(
                f'<div class="vuln-score">{r.F:.3f}<small> / 1.000</small></div><div class="segments contribution-track">{segments}</div>{rows}',
                unsafe_allow_html=True,
            )
            if not st.session_state.presentation:
                st.markdown('<div class="details-spacer"></div>', unsafe_allow_html=True)
                with st.expander('Vulnerability Details'):
                    raw = [
                        f'{100*r.leverage_t:.2f}%',
                        f'{r.current_ratio_t:.2f}×',
                        f'{100*r.profitability_t:.2f}%',
                        f'{100*r.retained_earnings_ratio_t:.2f}%'
                    ]
                    st.dataframe(
                        pd.DataFrame({
                            'Component': NAMES,
                            'Raw ratio': raw,
                            'Percentile': vals.round(4),
                            'Weight': [f'{x:.1%}' for x in w],
                            'Contribution': contrib.round(4),
                        }),
                        hide_index=True,
                        use_container_width=True,
                    )

    if not st.session_state.presentation:
        with st.expander('Financial Profile'):
            rows = []
            for name, col, pct in RATIOS:
                x = r[col + '_t']
                change = r[col + '_delta']
                rows.append([
                    name,
                    f'{100*x:,.2f}%' if pct else f'{x:,.2f}×',
                    f'{100*change:+,.2f} pp' if pct else f'{change:+,.2f}×'
                ])
            st.dataframe(
                pd.DataFrame(rows, columns=['Ratio', 'Current', 'Prior-year change']),
                hide_index=True,
                use_container_width=True,
                height=250,
            )
