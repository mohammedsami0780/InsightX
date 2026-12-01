from __future__ import annotations
import html, io, re
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import analytics, assistant, auth, charts

MAX_UPLOAD_MB = 50
st.set_page_config(page_title='InsightX', page_icon='📊', layout='wide')

st.markdown('''<style>
:root{--ink:#E8ECF2;--steel:#8E9BAE;--steel-lt:#B7C2D0;--char:#12151C;--glass:rgba(255,255,255,.065);--glass-hi:rgba(255,255,255,.11);--glass-line:rgba(255,255,255,.16);--coral:#FF6B4A;--coral-lt:#FF8F6B;--coral-dk:#E5502F;--ease:cubic-bezier(.22,1,.36,1);--blur:blur(20px) saturate(150%)}
.stApp{background:radial-gradient(620px 460px at 88% 4%,rgba(255,107,74,.34),transparent 65%),radial-gradient(700px 520px at 6% 38%,rgba(142,155,174,.26),transparent 65%),radial-gradient(560px 420px at 72% 96%,rgba(255,107,74,.2),transparent 65%),var(--char);background-attachment:fixed}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.35rem;padding-bottom:5rem;max-width:1480px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(255,255,255,.07),rgba(255,255,255,.025));backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);border-right:1px solid var(--glass-line);box-shadow:inset -1px 0 0 rgba(255,255,255,.05)}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{font-size:.93rem}
[data-testid="stSidebar"] h1{font-weight:800;letter-spacing:-.03em;background:linear-gradient(90deg,var(--coral-lt),var(--steel-lt));-webkit-background-clip:text;background-clip:text;color:transparent}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.3rem}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:.5rem .75rem;border-radius:12px;border:1px solid transparent;transition:transform .3s var(--ease),background .3s,border-color .3s,box-shadow .3s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{transform:translateX(6px);background:var(--glass);border-color:var(--glass-line)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(255,107,74,.28),rgba(255,107,74,.05));border-color:rgba(255,107,74,.5);box-shadow:0 6px 18px rgba(255,107,74,.14),inset 0 1px 0 rgba(255,255,255,.18)}
.user-chip{display:flex;align-items:center;gap:.65rem;padding:.6rem .75rem;border-radius:14px;background:var(--glass);border:1px solid var(--glass-line);box-shadow:inset 0 1px 0 rgba(255,255,255,.15)}
.user-chip b{display:block;font-size:.92rem;color:#fff}.user-chip span{display:block;font-size:.75rem;color:var(--steel)}
.avatar{width:2.1rem;height:2.1rem;flex:none;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;color:var(--char);background:linear-gradient(145deg,var(--coral-lt),var(--coral-dk));box-shadow:0 4px 12px rgba(255,107,74,.4)}
.hero{position:relative;overflow:hidden;padding:1.8rem 2rem;border-radius:24px;background:radial-gradient(circle at 88% 15%,rgba(255,107,74,.5),transparent 38%),linear-gradient(125deg,rgba(255,255,255,.1),rgba(255,255,255,.03));backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);border:1px solid var(--glass-line);color:#fff;margin-bottom:1.25rem;box-shadow:0 24px 50px rgba(0,0,0,.4),inset 0 1px 0 rgba(255,255,255,.28),inset 0 -1px 0 rgba(255,255,255,.04);transition:transform .5s var(--ease),box-shadow .5s var(--ease)}
.hero:hover{transform:perspective(1200px) translateY(-4px) rotateX(2deg);box-shadow:0 34px 70px rgba(0,0,0,.5),0 0 0 1px rgba(255,107,74,.3),inset 0 1px 0 rgba(255,255,255,.3)}
.hero::after{content:"";position:absolute;inset:0;background:linear-gradient(115deg,transparent 35%,rgba(255,255,255,.14) 48%,transparent 60%);transform:translateX(-120%);animation:sheen 7s ease-in-out infinite;pointer-events:none}
.hero h1{font-size:2.45rem;letter-spacing:-.04em;margin:0;font-weight:800;padding:0}.hero p{color:var(--steel-lt);margin:.55rem 0 0;font-size:1.03rem;max-width:760px}
.eyebrow{font-size:.75rem;text-transform:uppercase;letter-spacing:.13em;font-weight:800;color:var(--coral-lt);margin-bottom:.55rem}
.guide-card,div[data-testid="stMetric"],[data-testid="stForm"]{position:relative;overflow:hidden;border:1px solid var(--glass-line);border-radius:18px;background:linear-gradient(145deg,var(--glass-hi),var(--glass));backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);box-shadow:0 8px 32px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.22),inset 0 -1px 0 rgba(255,255,255,.03);transition:transform .35s var(--ease),box-shadow .35s var(--ease),border-color .35s}
.guide-card{padding:1.1rem 1.2rem;height:100%}
div[data-testid="stMetric"]{padding:1rem 1.1rem}
[data-testid="stForm"]{padding:1.4rem}
.guide-card::before,div[data-testid="stMetric"]::before{content:"";position:absolute;inset:0;background:linear-gradient(120deg,transparent 30%,rgba(255,255,255,.14) 50%,transparent 70%);transform:translateX(-100%);transition:transform .8s var(--ease);pointer-events:none}
.guide-card:hover,div[data-testid="stMetric"]:hover{transform:perspective(800px) translateY(-8px) rotateX(5deg) rotateY(-5deg) scale(1.02);border-color:rgba(255,107,74,.55);box-shadow:0 22px 44px rgba(0,0,0,.45),0 0 30px rgba(255,107,74,.22),inset 0 1px 0 rgba(255,255,255,.28)}
.guide-card:hover::before,div[data-testid="stMetric"]:hover::before{transform:translateX(100%)}
.guide-card h3{font-size:1.05rem;margin:.25rem 0 .45rem;color:#fff}.guide-card p{color:var(--steel-lt);font-size:.92rem;margin:0}
.step-badge{display:inline-flex;align-items:center;justify-content:center;width:2rem;height:2rem;border-radius:10px;background:linear-gradient(145deg,var(--coral-lt),var(--coral-dk));color:var(--char);font-weight:800;margin-bottom:.55rem;box-shadow:0 6px 14px rgba(255,107,74,.35),inset 0 1px 0 rgba(255,255,255,.4)}
[data-testid="stMetricValue"]{font-size:1.85rem}
div[data-testid="stMetric"] label,div[data-testid="stMetric"] [data-testid="stMetricLabel"]{color:var(--steel)}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:12px;font-weight:650;min-height:2.6rem;border:1px solid var(--glass-line);background:linear-gradient(145deg,var(--glass-hi),var(--glass));backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);color:var(--ink);box-shadow:0 4px 14px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.2);transition:transform .3s var(--ease),box-shadow .3s var(--ease),border-color .3s,color .3s}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{transform:perspective(600px) translateY(-3px) rotateX(6deg);border-color:var(--coral);color:#fff;box-shadow:0 12px 24px rgba(0,0,0,.4),0 0 18px rgba(255,107,74,.3),inset 0 1px 0 rgba(255,255,255,.25)}
.stButton>button:active,.stDownloadButton>button:active,[data-testid="stFormSubmitButton"]>button:active{transform:translateY(0) scale(.98)}
.stButton>button[kind="primary"],[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"],[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:linear-gradient(145deg,var(--coral-lt),var(--coral) 55%,var(--coral-dk));border-color:rgba(255,255,255,.25);color:var(--char);box-shadow:0 8px 22px rgba(255,107,74,.34),inset 0 1px 0 rgba(255,255,255,.45)}
.stButton>button[kind="primary"]:hover,[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"]:hover,[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-primaryFormSubmit"]:hover{color:var(--char);box-shadow:0 14px 30px rgba(255,107,74,.48),inset 0 1px 0 rgba(255,255,255,.5)}
[data-testid="stTabs"] button{font-weight:650;transition:color .25s}
[data-testid="stTabs"] button:hover{color:var(--coral-lt)}
[data-testid="stPlotlyChart"]{padding:.6rem;border:1px solid var(--glass-line);border-radius:16px;background:linear-gradient(145deg,var(--glass-hi),var(--glass));box-shadow:0 8px 32px rgba(0,0,0,.3),inset 0 1px 0 rgba(255,255,255,.2);transition:box-shadow .35s var(--ease),border-color .35s}
[data-testid="stPlotlyChart"]:hover,[data-testid="stDataFrame"]:hover{border-color:rgba(255,107,74,.45);box-shadow:0 14px 34px rgba(0,0,0,.4),0 0 22px rgba(255,107,74,.14)}
[data-testid="stDataFrame"]{border-radius:12px;transition:box-shadow .35s var(--ease)}
[data-testid="stAlert"],[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:12px}
[data-testid="stExpander"] details{background:var(--glass);border:1px solid var(--glass-line);border-radius:14px}
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stExpander"]){background:linear-gradient(145deg,var(--glass-hi),var(--glass));border-radius:18px;box-shadow:0 8px 32px rgba(0,0,0,.3),inset 0 1px 0 rgba(255,255,255,.2)}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-testid="stFileUploaderDropzone"]{background:var(--glass);border:1px solid var(--glass-line);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);box-shadow:inset 0 1px 0 rgba(255,255,255,.1)}
[data-testid="stAlertContainer"]{backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px)}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){background:rgba(142,155,174,.14);color:var(--steel-lt);border:1px solid rgba(142,155,174,.3)}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) [data-testid="stMarkdownContainer"] strong{color:var(--coral-lt)}
.st-key-chatbot{position:fixed;right:1.6rem;bottom:1.6rem;z-index:999;width:auto}
.st-key-chatbot button{border-radius:999px;padding:.55rem 1.1rem;border:1px solid rgba(255,255,255,.3);background:linear-gradient(145deg,var(--coral-lt),var(--coral) 55%,var(--coral-dk));color:var(--char);font-weight:700;box-shadow:0 10px 28px rgba(255,107,74,.45),inset 0 1px 0 rgba(255,255,255,.5)}
.st-key-chatbot button:hover{color:var(--char);transform:translateY(-3px) scale(1.03);box-shadow:0 16px 34px rgba(255,107,74,.55),inset 0 1px 0 rgba(255,255,255,.55)}
[data-testid="stPopoverBody"]{background:linear-gradient(145deg,rgba(40,48,62,.88),rgba(22,27,36,.92));backdrop-filter:var(--blur);-webkit-backdrop-filter:var(--blur);border:1px solid var(--glass-line);border-radius:20px;box-shadow:0 24px 60px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.2)}
[class*="st-key-page_"]>*{animation:riseIn .65s var(--ease) backwards}
[class*="st-key-page_"]>*:nth-child(2){animation-delay:.07s}[class*="st-key-page_"]>*:nth-child(3){animation-delay:.14s}[class*="st-key-page_"]>*:nth-child(4){animation-delay:.21s}[class*="st-key-page_"]>*:nth-child(5){animation-delay:.28s}[class*="st-key-page_"]>*:nth-child(n+6){animation-delay:.35s}
@keyframes riseIn{from{opacity:0;transform:perspective(1200px) translateY(28px) rotateX(-5deg) scale(.985)}to{opacity:1;transform:none}}
@keyframes sheen{0%,55%{transform:translateX(-120%)}100%{transform:translateX(120%)}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def _init_storage(): auth.init_db()
_init_storage()

def save_history(dataset, question, result): auth.save_history(st.session_state['user']['id'], dataset, question, result)

def read_data(upload):
    content = upload.getvalue()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024: raise ValueError(f'File is larger than {MAX_UPLOAD_MB} MB.')
    name = upload.name.lower()
    if name.endswith('.csv'):
        try: return pd.read_csv(io.BytesIO(content))
        except UnicodeDecodeError: return pd.read_csv(io.BytesIO(content), encoding='latin-1')
    if name.endswith(('.xlsx','.xls')): return pd.read_excel(io.BytesIO(content))
    raise ValueError('Upload a CSV, XLSX, or XLS file.')

def detect_type(s):
    if pd.api.types.is_bool_dtype(s): return 'Boolean'
    if pd.api.types.is_numeric_dtype(s): return 'Numeric'
    if pd.api.types.is_datetime64_any_dtype(s): return 'Date/time'
    if s.nunique(dropna=True) <= 2 and set(str(x).lower() for x in s.dropna().unique()) <= {'true','false','yes','no','0','1'}: return 'Boolean-like'
    return 'Categorical/text'

def profile(df):
    n, m = df.shape; missing = int(df.isna().sum().sum()); duplicates = int(df.duplicated().sum())
    type_rows = [{'Column':str(c),'Detected type':detect_type(df[c]),'Non-null':int(df[c].notna().sum()),'Missing':int(df[c].isna().sum()),'Missing %':round(float(df[c].isna().mean()*100),2),'Unique':int(df[c].nunique(dropna=True))} for c in df.columns]
    cells = max(n*m,1); score = round(max(0, 100*(1-.55*missing/cells-.25*duplicates/max(n,1))),1)
    return pd.DataFrame(type_rows), {'rows':n,'columns':m,'missing':missing,'duplicates':duplicates,'memory_mb':round(df.memory_usage(deep=True).sum()/1048576,2),'quality':score}

def insights(df):
    found=[]
    if df.empty: return ['The dataset has no rows.']
    missing=df.isna().sum()
    if missing.sum():
        c=missing.idxmax(); found.append(f"'{c}' has the most missing values: {int(missing[c])} ({missing[c]/len(df)*100:.1f}% of rows).")
    dups=int(df.duplicated().sum())
    if dups: found.append(f'{dups} duplicate row(s) were detected.')
    num=df.select_dtypes(include=np.number)
    for c in num.columns[:10]:
        s=num[c].dropna()
        if len(s)>=5:
            q1,q3=s.quantile([.25,.75]); iqr=q3-q1
            count=int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum()) if iqr else 0
            if count: found.append(f"'{c}' has {count} potential outlier(s) using the 1.5×IQR rule.")
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and 1 < df[c].nunique(dropna=True) <= 100:
            vc=df[c].value_counts(dropna=True)
            if len(vc): found.append(f"Most common value in '{c}' is '{vc.index[0]}' ({int(vc.iloc[0])} rows)."); break
    if len(num.columns)>1:
        corr=num.corr(numeric_only=True); pairs=[]
        for i,c1 in enumerate(corr.columns):
            for c2 in corr.columns[i+1:]:
                v=corr.loc[c1,c2]
                if pd.notna(v): pairs.append((abs(float(v)),float(v),c1,c2))
        if pairs:
            _,v,c1,c2=max(pairs)
            if abs(v)>=.65: found.append(f"'{c1}' and '{c2}' have a strong correlation ({v:.2f}); correlation does not prove causation.")
    return found[:10] or ['No major issue was detected by the basic checks. Explore the statistics and charts for more detail.']

def resolve_col(df, phrase):
    phrase=phrase.strip(" '!?.,`\"")
    for c in df.columns:
        if str(c).lower()==phrase.lower(): return c
    for c in df.columns:
        if phrase.lower() in str(c).lower() or str(c).lower() in phrase.lower(): return c
    return None

def ask_data(df, question):
    q=question.lower().strip()
    if not q: return 'Please enter a question.', None
    if any(x in q for x in ['overview','summar','describe','dataset info','dataset information']):
        _,s=profile(df); nums=list(map(str,df.select_dtypes(include=np.number).columns))
        return f"This dataset has **{s['rows']:,} rows** and **{s['columns']} columns**, **{s['missing']:,} missing cells**, and **{s['duplicates']:,} duplicate rows**. The rule-based quality score is **{s['quality']}/100**. Numeric columns: {', '.join(nums) if nums else 'none detected'}.", None
    # Detect a group-by request (e.g. top 5 products by revenue / region highest profit).
    m=re.search(r'(?:top|bottom)\s+(\d+)',q); limit=min(int(m.group(1)),100) if m else 10
    direction='ascending' if 'bottom' in q or 'lowest' in q or 'least' in q else 'descending'
    metric=None
    for c in df.select_dtypes(include=np.number).columns:
        if str(c).lower() in q: metric=c; break
    if metric is None and any(k in q for k in ['revenue','sales','profit','cost','quantity','amount','spend','price','orders']):
        terms=['revenue','sales','profit','cost','quantity','amount','spend','price','orders']
        for term in terms:
            if term in q:
                metric=resolve_col(df,term)
                if metric is not None and pd.api.types.is_numeric_dtype(df[metric]): break
                metric=None
    cat=None
    for c in df.columns:
        if c != metric and not pd.api.types.is_numeric_dtype(df[c]) and str(c).lower() in q:
            cat=c; break
    if cat is None:
        # Prefer a categorical column named in the question (e.g. products)
        # before interpreting the phrase after 'by' as a grouping column.
        for c in df.columns:
            if c != metric and not pd.api.types.is_numeric_dtype(df[c]) and str(c).lower().rstrip('s') in q:
                cat=c; break
        if cat is None:
            by=re.search(r'\bby\s+([a-zA-Z_][\w -]*?)(?:\s+in\s+|\s+for\s+|$)',q)
            if by:
                candidate=resolve_col(df,by.group(1))
                if candidate != metric and candidate is not None and not pd.api.types.is_numeric_dtype(df[candidate]): cat=candidate
    if metric and cat and any(k in q for k in ['top','bottom','highest','lowest','most','least','by','compare','group','region','product','category','customer','segment','city']):
        agg='mean' if any(k in q for k in ['average','mean','avg']) else 'sum'
        result=df.groupby(cat,dropna=False)[metric].agg(agg).sort_values(ascending=(direction=='ascending')).head(limit).reset_index()
        result.columns=[str(cat),f'{agg.title()} {metric}']
        return f"Calculated the {agg} of **{metric}** grouped by **{cat}**. Values below are computed directly from your dataset.", result
    if 'correlation' in q or 'correlat' in q:
        result=df.select_dtypes(include=np.number).corr().round(3)
        if result.empty: return 'There are not enough numeric columns for correlation analysis.', None
        return 'Correlation matrix for numeric columns. Values near -1 or +1 indicate stronger linear relationships; this does not prove causation.', result.reset_index().rename(columns={'index':'Column'})
    if 'missing' in q or 'null' in q or 'data quality' in q:
        result=pd.DataFrame({'Column':df.columns.astype(str),'Missing':df.isna().sum().values,'Missing %':(df.isna().mean()*100).round(2).values}).sort_values('Missing',ascending=False)
        return 'Missing-value report, sorted from most missing to least missing.', result
    if 'outlier' in q or 'anomal' in q or 'unusual' in q:
        nums=df.select_dtypes(include=np.number)
        if nums.empty: return 'No numeric columns are available for IQR outlier detection.', None
        mask=pd.Series(False,index=df.index)
        for c in nums.columns:
            s=nums[c]; q1,q3=s.quantile([.25,.75]); iqr=q3-q1
            if iqr: mask |= (s<q1-1.5*iqr)|(s>q3+1.5*iqr)
        result=df.loc[mask].head(200)
        return f'Found **{int(mask.sum())} row(s)** with at least one numeric value outside the 1.5×IQR range. Showing up to 200 rows.', result
    if any(k in q for k in ['average','mean','median','maximum','minimum','highest','lowest','total','sum','count']):
        col=metric or next(iter(df.select_dtypes(include=np.number).columns),None)
        if col is None: return 'I could not identify a numeric column. Try naming the column in your question.', None
        s=pd.to_numeric(df[col],errors='coerce')
        if 'median' in q: value=s.median(); label='Median'
        elif 'average' in q or 'mean' in q: value=s.mean(); label='Average'
        elif 'maximum' in q or 'highest' in q: value=s.max(); label='Maximum'
        elif 'minimum' in q or 'lowest' in q: value=s.min(); label='Minimum'
        elif 'count' in q: value=int(s.count()); label='Non-missing count'
        else: value=s.sum(); label='Total'
        return f"**{label} {col}: {value:,.3f}** (calculated from {int(s.notna().sum())} non-missing values).", None
    return "I couldn't confidently map that question to a supported analysis. Try: 'Give me an overview', 'Top 5 products by revenue', 'Show missing values', 'Find outliers', 'Calculate average profit', or 'Show correlations'.", None

def make_pdf(df, dataset_name, summary, insight_list, numeric_stats):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    out=io.BytesIO(); doc=SimpleDocTemplate(out,pagesize=letter,rightMargin=42,leftMargin=42,topMargin=42,bottomMargin=42)
    styles=getSampleStyleSheet(); story=[Paragraph('InsightX Data Analysis Report',styles['Title']),Spacer(1,8),Paragraph(f'Dataset: {dataset_name}',styles['Heading2']),Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}",styles['Normal']),Spacer(1,14)]
    story.append(Paragraph('Dataset overview',styles['Heading2']))
    data=[['Metric','Value'],['Rows',f"{summary['rows']:,}"],['Columns',str(summary['columns'])],['Missing cells',f"{summary['missing']:,}"],['Duplicate rows',f"{summary['duplicates']:,}"],['Data quality score',f"{summary['quality']}/100"],['Memory',f"{summary['memory_mb']} MB"]]
    t=Table(data,colWidths=[2.4*inch,2.4*inch]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1d4ed8')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.4,colors.grey),('PADDING',(0,0),(-1,-1),7)])); story.extend([t,Spacer(1,12)])
    story.append(Paragraph('Automated findings',styles['Heading2']))
    for item in insight_list: story.append(Paragraph('&#8226; '+item,styles['BodyText'])); story.append(Spacer(1,4))
    if not numeric_stats.empty:
        story += [Spacer(1,8),Paragraph('Numeric statistics',styles['Heading2'])]
        view=numeric_stats.head(12).copy().fillna('—'); data=[list(view.columns)]+view.astype(str).values.tolist()
        t=Table(data,repeatRows=1); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1d4ed8')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTSIZE',(0,0),(-1,-1),7),('GRID',(0,0),(-1,-1),.3,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')])); story.append(t)
    doc.build(story); return out.getvalue()

def to_excel_bytes(df: pd.DataFrame) -> bytes:
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return out.getvalue()


BADGE = {'warning': ':orange[Needs attention]', 'positive': ':green[Positive]', 'info': ':gray[Insight]'}

def show_insight(item):
    with st.container(border=True):
        st.markdown(f"{BADGE[item['severity']]}  \n**{item['title']}**")
        st.markdown(item['text']); st.markdown('**Suggested action:** ' + item['action'])
        with st.expander('How this was calculated'):
            st.markdown('**Columns used:** ' + (', '.join(f'`{c}`' for c in item['columns']) or '—') + '  \n**Method:** ' + item['method'])
            st.markdown('\n'.join(f'{n}. {step}' for n, step in enumerate(item['steps'], 1)))
            for caption, table in item['evidence']: st.markdown(f'**{caption}**'); st.dataframe(table, width='stretch', hide_index=True)

# ---------- Sidebar / dataset selection ----------
st.markdown('<div class="hero"><div class="eyebrow">YOUR PERSONAL DATA WORKSPACE</div><h1>InsightX</h1><p>Turn spreadsheets into clear answers. Explore your data, spot patterns, build models, and create reports — without needing to write code.</p></div>', unsafe_allow_html=True)
# ---------- Sign in / sign up ----------
if 'user' not in st.session_state:
    st.markdown('<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:none}</style>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        login_tab, signup_tab = st.tabs(['Log in', 'Sign up'])
        with login_tab:
            with st.form('login_form'):
                ident = st.text_input('Username or email', max_chars=254)
                pw = st.text_input('Password', type='password', max_chars=128)
                if st.form_submit_button('Log in', type='primary', width='stretch'):
                    user, msg = auth.authenticate(ident, pw)
                    if user: st.session_state['user'] = user; st.rerun()
                    else: st.error(msg)
        with signup_tab:
            with st.form('signup_form'):
                new_user = st.text_input('Username', max_chars=30)
                new_email = st.text_input('Email', max_chars=254)
                new_pw = st.text_input('Password', type='password', max_chars=128)
                new_pw2 = st.text_input('Confirm password', type='password', max_chars=128)
                if st.form_submit_button('Create account', type='primary', width='stretch'):
                    ok, msg = auth.register(new_user, new_email, new_pw, new_pw2)
                    user = auth.authenticate(new_user, new_pw)[0] if ok else None
                    if user: st.session_state['user'] = user; st.rerun()
                    else: st.error(msg)
    st.stop()
user = st.session_state['user']

with st.sidebar:
    st.title('InsightX')
    st.markdown(f'<div class="user-chip"><div class="avatar">{html.escape(user["username"][0].upper())}</div><div><b>{html.escape(user["username"])}</b><span>{html.escape(user["email"])}</span></div></div>', unsafe_allow_html=True)
    if st.button('Log out', width='stretch'): st.session_state.clear(); st.rerun()
    page=st.radio('WORKSPACE',['Start Here & Help','Dashboard','Datasets & Profile','AI Analyst','Insights & Story','Auto EDA','Visualizations','Data Cleaning','ML Lab','Compare Datasets','Reports','History','Settings'])
    st.divider()
    upload=st.file_uploader('Upload dataset',type=['csv','xlsx','xls'],help=f'Maximum file size: {MAX_UPLOAD_MB} MB')
    if upload:
        try:
            loaded=read_data(upload)
            if loaded.empty: st.warning('This file has no data rows.')
            elif loaded.shape[1]==0: st.error('No columns were found in this file.')
            else:
                st.session_state['df_original']=loaded.copy(); st.session_state['df']=loaded.copy(); st.session_state['dataset_name']=upload.name
                st.session_state.pop('cleaned_df',None); st.success(f'Loaded {loaded.shape[0]:,} rows × {loaded.shape[1]} columns')
        except Exception as e: st.error(str(e))

df=st.session_state.get('df'); dataset_name=st.session_state.get('dataset_name','No dataset loaded')
with st.container(key='page_'+re.sub(r'\W+','_',page)):
    if page=='Start Here & Help':
        st.subheader('Welcome to InsightX 👋')
        st.write('You do not need to know data science to get started. Follow these four steps; each section guides you through one job.')
        cards=st.columns(4)
        card_data=[('01','Bring your data','Upload a CSV or Excel file from the left sidebar to get started.'),('02','Understand it','Open Datasets & Profile to see rows, columns, missing values, duplicates, statistics, and data quality.'),('03','Ask and explore','Use AI Analyst for supported questions, or Visualizations to build charts from your own columns.'),('04','Export your work','Clean a separate copy, try ML Lab with suitable columns, and download a PDF report from Reports.')]
        for c,(num,title,desc) in zip(cards,card_data):
            c.markdown(f'<div class="guide-card"><div class="step-badge">{num}</div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    elif page=='Dashboard':
        st.subheader('Welcome to your analytics workspace')
        if df is None:
            st.info('Upload a CSV or Excel file from the sidebar to get started.')
            st.markdown('#### What you can do')
            cols=st.columns(4)
            for c,title,desc in zip(cols,['Profile data','Ask questions','Explore charts','Train ML models'],['Quality checks and statistics','Plain-language data questions','Interactive plots','Regression, classification and clustering']):
                c.markdown(f'### {title}\n{desc}')
        else:
            _,s=profile(df); c=st.columns(5)
            c[0].metric('Rows',f"{s['rows']:,}"); c[1].metric('Columns',s['columns']); c[2].metric('Missing cells',f"{s['missing']:,}"); c[3].metric('Duplicate rows',f"{s['duplicates']:,}"); c[4].metric('Data quality',f"{s['quality']}/100")
            st.caption(f'Dataset: {dataset_name} · Memory: {s["memory_mb"]} MB')
            left,right=st.columns([1.1,1])
            with left:
                st.markdown('#### Dataset preview'); st.dataframe(df.head(10),width='stretch')
            with right:
                st.markdown('#### Automated findings')
                for item in insights(df)[:5]: st.markdown('• '+item)
            num=df.select_dtypes(include=np.number)
            if not num.empty:
                col=num.columns[0]; st.plotly_chart(px.histogram(df,x=col,title=f'Distribution of {col}'),width='stretch',theme=None)
    elif page=='Datasets & Profile':
        st.subheader('Datasets & Profile')
        if df is None: st.info('Upload a dataset first.')
        else:
            types,s=profile(df); c=st.columns(4); c[0].metric('Rows',f"{s['rows']:,}"); c[1].metric('Columns',s['columns']); c[2].metric('Memory',f"{s['memory_mb']} MB"); c[3].metric('Quality score',f"{s['quality']}/100")
            t1,t2,t3,t4=st.tabs(['Preview','Column profile','Statistics','Quality & insights'])
            with t1: st.dataframe(df,width='stretch',height=450); st.download_button('Download dataset as CSV',df.to_csv(index=False).encode(),file_name='dataset.csv',mime='text/csv')
            with t2: st.dataframe(types,width='stretch'); st.bar_chart(types.set_index('Column')['Missing'])
            with t3:
                stats=df.describe(include='all').transpose().reset_index().rename(columns={'index':'Column'}); st.dataframe(stats,width='stretch')
                if len(df.select_dtypes(include=np.number).columns)>1: st.dataframe(df.corr(numeric_only=True).round(3),width='stretch')
            with t4:
                st.write(f"**Missing cells:** {s['missing']} · **Duplicate rows:** {s['duplicates']} · **Rule-based quality score:** {s['quality']}/100")
                for item in insights(df): st.markdown('• '+item)
    elif page=='AI Analyst':
        st.subheader('AI Analyst')
        if df is None: st.info('Upload a dataset first.')
        else:
            st.markdown('**Try asking:**')
            examples=['Give me an overview of this dataset','What are the top 5 products by revenue?','Show missing values','Find outliers','Calculate average profit','Show correlations']
            cols=st.columns(3)
            for i,q in enumerate(examples):
                if cols[i%3].button(q,key=f'example_{i}',width='stretch'): st.session_state['question_input']=q
            with st.form('ask_form'):
                question=st.text_input('Ask a question about your data',key='question_input',placeholder='e.g. What are the top 5 products by revenue?')
                submitted=st.form_submit_button('Analyze',type='primary')
            if submitted:
                answer,table=ask_data(df,question); st.markdown('### Answer'); st.markdown(answer)
                if table is not None: st.dataframe(table,width='stretch')
                save_history(dataset_name,question,answer)
                st.session_state['last_answer']={'question':question,'answer':answer,'table':table}
            if st.session_state.get('last_answer'):
                last=st.session_state['last_answer']
                if last.get('table') is not None: st.download_button('Download result CSV',last['table'].to_csv(index=False).encode(),file_name='analysis_result.csv',mime='text/csv')
    elif page=='Insights & Story':
        st.subheader('Insights & Story')
        if df is None: st.info('Upload a dataset first.')
        else:
            insight_list=analytics.generate_insights(df); t1,t2=st.tabs(['Business recommendations','Data story'])
            with t1:
                if not insight_list: st.info('No notable patterns were found in this dataset.')
                for item in insight_list: show_insight(item)
            with t2:
                story_md=analytics.story_markdown(analytics.build_story(df,insight_list,dataset_name)); st.markdown(story_md)
                st.download_button('Download story',story_md.encode(),file_name='data_story.md',mime='text/markdown')
    elif page=='Auto EDA':
        st.subheader('One-Click EDA')
        if df is None: st.info('Upload a dataset first.')
        else:
            eda_key=f'{dataset_name}|{df.shape}'
            if st.button('Run full EDA',type='primary'):
                with st.spinner('Analyzing your data...'):
                    ins_all=analytics.generate_insights(df); st.session_state['eda']={'key':eda_key,'html':analytics.eda_report_html(df,dataset_name,ins_all,analytics.build_story(df,ins_all,dataset_name)).encode('utf-8')}
            eda=st.session_state.get('eda')
            if eda and eda['key']==eda_key:
                st.download_button('Download full EDA report (HTML)',eda['html'],file_name='InsightX_EDA_Report.html',mime='text/html')
                ins_all=analytics.generate_insights(df); date_col,metric=analytics.find_date_col(df),analytics.find_metric(df)
                tabs=st.tabs(['Overview','Columns','Charts','Story & recommendations'])
                with tabs[0]:
                    _,s=profile(df); c=st.columns(5); c[0].metric('Rows',f"{s['rows']:,}"); c[1].metric('Columns',s['columns']); c[2].metric('Missing cells',f"{s['missing']:,}"); c[3].metric('Duplicate rows',f"{s['duplicates']:,}"); c[4].metric('Data quality',f"{s['quality']}/100")
                    st.markdown(f"**Detected date column:** {date_col or 'none'} · **Main measure:** {metric or 'none'} · **Numeric columns:** {len(analytics.numeric_cols(df))}")
                with tabs[1]: st.dataframe(analytics.column_summary(df),width='stretch',hide_index=True)
                with tabs[2]:
                    figs=analytics.eda_figures(df)
                    if not figs: st.info('No charts could be built from this dataset.')
                    cols=st.columns(2)
                    for n,(group,title,fig) in enumerate(figs): cols[n%2].plotly_chart(fig,width='stretch',theme=None)
                with tabs[3]:
                    st.markdown(analytics.story_markdown(analytics.build_story(df,ins_all,dataset_name)))
                    for item in ins_all: show_insight(item)
    elif page=='Visualizations':
        st.subheader('Interactive Visualizations')
        if df is None: st.info('Upload a dataset first.')
        else:
            numeric=list(df.select_dtypes(include=np.number).columns); groupable=[c for c in df.columns if df[c].nunique()<=30]
            kind=st.selectbox('Chart type',list(charts.CHARTS)); build,fields=charts.CHARTS[kind]; wanted=[f for f in fields if f in ('x','y','z','size!')]
            need_n=max(len([f for f in wanted if f!='size!']),2 if 'ys' in fields else 1)
            if len(numeric)<need_n: st.warning(f'This chart needs at least {need_n} numeric column(s).')
            else:
                opts={}; cols=[]
                for n,f in enumerate(fields):
                    if n%3==0: cols=st.columns(3)
                    w,key,label=cols[n%3],f'viz|{dataset_name}|{kind}|{f}',charts.FIELD_LABELS[f]
                    if f=='cat': opts[f]=w.selectbox(label,list(df.columns),index=list(df.columns).index(groupable[0]) if groupable else 0,key=key)
                    elif f in ('x','y','z','size!'): opts[f.rstrip('!') if f=='size!' else f]=w.selectbox(label,numeric,index=wanted.index(f)%len(numeric),key=key)
                    elif f=='size': opts[f]=w.selectbox(label,[None]+numeric,key=key)
                    elif f=='color': opts[f]=w.selectbox(label,[None]+groupable,key=key)
                    elif f=='color!': opts['color']=w.selectbox(label,groupable,index=min(1,len(groupable)-1),key=key) if groupable else None
                    elif f=='ys': opts[f]=w.multiselect(label,numeric,default=numeric[:5],key=key)
                    elif f=='agg': opts[f]=w.selectbox(label,['sum','mean','count','max','min','median'],key=key)
                    elif f=='top': opts[f]=w.slider(label,3,30,10,key=key)
                try: fig=build(df,opts)
                except charts.ChartError as e: fig=None; st.warning(str(e))
                if fig is not None:
                    st.plotly_chart(fig,width='stretch',theme=None)
                    st.download_button('Download chart as interactive HTML',fig.to_html(include_plotlyjs='cdn').encode(),file_name='insightx_chart.html',mime='text/html')
    elif page=='Data Cleaning':
        st.subheader('Data Cleaning')
        if df is None: st.info('Upload a dataset first.')
        else:
            working=st.session_state.get('cleaned_df',df.copy())
            st.dataframe(pd.DataFrame({'Missing values':working.isna().sum(),'Data type':working.dtypes.astype(str),'Unique values':working.nunique(dropna=True)}),width='stretch')
            method=st.selectbox('Fill missing numeric values with',['Median','Mean','Drop rows with any missing values','Forward fill'])
            remove_dupes=st.checkbox('Remove duplicate rows',value=True); cap_outliers=st.checkbox('Cap numeric outliers using IQR')
            if st.button('Apply cleaning',type='primary'):
                cleaned=working.copy()
                if method=='Drop rows with any missing values': cleaned=cleaned.dropna()
                elif method=='Forward fill': cleaned=cleaned.ffill()
                else:
                    for c in cleaned.select_dtypes(include=np.number).columns:
                        val=cleaned[c].median() if method=='Median' else cleaned[c].mean()
                        if pd.notna(val): cleaned[c]=cleaned[c].fillna(val)
                    for c in cleaned.select_dtypes(exclude=np.number).columns:
                        if cleaned[c].isna().any() and cleaned[c].notna().any(): cleaned[c]=cleaned[c].fillna(cleaned[c].mode(dropna=True).iloc[0])
                if remove_dupes: cleaned=cleaned.drop_duplicates()
                if cap_outliers:
                    for c in cleaned.select_dtypes(include=np.number).columns:
                        q1,q3=cleaned[c].quantile([.25,.75]); iqr=q3-q1
                        if pd.notna(iqr) and iqr: cleaned[c]=cleaned[c].clip(q1-1.5*iqr,q3+1.5*iqr)
                st.session_state['cleaned_df']=cleaned; working=cleaned; st.success(f'Cleaning applied: {len(df)-len(cleaned)} row(s) removed; {int(cleaned.isna().sum().sum())} missing cell(s) remain.')
            st.markdown('#### Current cleaned preview'); st.dataframe(working.head(100),width='stretch')
            st.download_button('Download cleaned CSV',working.to_csv(index=False).encode(),file_name='cleaned_dataset.csv',mime='text/csv')
            if st.button('Reset cleaned copy'): st.session_state.pop('cleaned_df',None); st.rerun()
    elif page=='ML Lab':
        st.subheader('ML Lab')
        if df is None: st.info('Upload a dataset first.')
        else:
            task=st.selectbox('Task',['Regression','Classification','Clustering']); numeric=list(df.select_dtypes(include=np.number).columns); cols=list(df.columns)
            if task in ['Regression','Classification']:
                if len(cols)<2: st.warning('Need at least two columns for supervised learning.')
                else:
                    target=st.selectbox('Target column',cols); features=st.multiselect('Feature columns',[c for c in cols if c!=target],default=[c for c in cols if c!=target][:min(5,len(cols)-1)])
                    test_size=st.slider('Test set (%)',10,40,20,5)/100
                    model_name=st.selectbox('Model',['Random Forest','Linear/Logistic Regression'])
                    if st.button('Train model',type='primary'):
                        try:
                            data=df[features+[target]].dropna(subset=[target]).copy(); X=data[features]; y=data[target]
                            if len(data)<10: raise ValueError('At least 10 usable rows are recommended.')
                            if not features: raise ValueError('Select at least one feature column.')
                            if task=='Classification' and y.nunique()<2: raise ValueError('Classification target must have at least two classes.')
                            if task=='Classification' and y.nunique()>30: raise ValueError('Target has more than 30 classes; choose a different target or use regression if suitable.')
                            num_cols=X.select_dtypes(include=np.number).columns.tolist(); cat_cols=[c for c in X.columns if c not in num_cols]
                            transformers=[]
                            if num_cols: transformers.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num_cols))
                            if cat_cols: transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat_cols))
                            pre=ColumnTransformer(transformers)
                            strat=y if task=='Classification' and y.value_counts().min()>=2 else None
                            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=strat)
                            if task=='Regression': model=RandomForestRegressor(n_estimators=150,random_state=42) if model_name=='Random Forest' else LinearRegression()
                            else: model=RandomForestClassifier(n_estimators=150,random_state=42) if model_name=='Random Forest' else LogisticRegression(max_iter=1000)
                            pipe=Pipeline([('preprocess',pre),('model',model)]); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
                            st.success('Model trained successfully.')
                            if task=='Regression':
                                rmse=float(np.sqrt(mean_squared_error(yte,pred))); a,b,c=st.columns(3); a.metric('MAE',f'{mean_absolute_error(yte,pred):.3f}'); b.metric('RMSE',f'{rmse:.3f}'); c.metric('R²',f'{r2_score(yte,pred):.3f}')
                            else:
                                a,b,c,d=st.columns(4); a.metric('Accuracy',f'{accuracy_score(yte,pred):.3f}'); b.metric('Precision (weighted)',f'{precision_score(yte,pred,average="weighted",zero_division=0):.3f}'); c.metric('Recall (weighted)',f'{recall_score(yte,pred,average="weighted",zero_division=0):.3f}'); d.metric('F1 (weighted)',f'{f1_score(yte,pred,average="weighted",zero_division=0):.3f}')
                                st.write('Confusion matrix'); st.dataframe(pd.DataFrame(confusion_matrix(yte,pred)))
                            st.dataframe(pd.DataFrame({'Actual':list(yte),'Predicted':list(pred)}).head(100),width='stretch')
                            save_history(dataset_name,f'ML {task}: target={target}, model={model_name}',f'Metrics shown in ML Lab; trained on {len(Xtr)} rows, tested on {len(Xte)} rows.')
                        except Exception as e: st.error(f'Could not train model: {e}')
            else:
                if len(numeric)<2: st.warning('Clustering needs at least two numeric columns.')
                else:
                    features=st.multiselect('Numeric features',numeric,default=numeric[:min(3,len(numeric))]); k=st.slider('Number of clusters (K-Means)',2,10,3)
                    if st.button('Run clustering',type='primary'):
                        try:
                            if len(features)<2: raise ValueError('Choose at least two numeric features.')
                            X=df[features].replace([np.inf,-np.inf],np.nan); X=X.fillna(X.median()).dropna()
                            if len(X)<=k: raise ValueError('Need more rows than the selected cluster count.')
                            Xs=StandardScaler().fit_transform(X); labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(Xs); score=silhouette_score(Xs,labels) if len(set(labels))>1 and len(X)>k+1 else float('nan')
                            result=X.copy(); result['Cluster']=labels; st.metric('Silhouette score',f'{score:.3f}' if pd.notna(score) else 'Not available'); st.dataframe(result,width='stretch'); st.plotly_chart(px.scatter(result,x=features[0],y=features[1],color='Cluster',title='K-Means clusters'),width='stretch',theme=None)
                        except Exception as e: st.error(f'Clustering failed: {e}')
    elif page=='Compare Datasets':
        st.subheader('Compare Datasets')
        use_loaded=st.checkbox(f'Use the loaded dataset ({dataset_name}) as Dataset A') if df is not None else False
        c1,c2=st.columns(2)
        up_a=c1.file_uploader('Dataset A (baseline)',type=['csv','xlsx','xls'],key='cmp_a',disabled=use_loaded); up_b=c2.file_uploader('Dataset B (new)',type=['csv','xlsx','xls'],key='cmp_b')
        try:
            data_a=df if use_loaded else (read_data(up_a) if up_a else None); data_b=read_data(up_b) if up_b else None
        except Exception as e: data_a=data_b=None; st.error(str(e))
        if data_a is None or data_b is None: st.info('Provide both datasets to see the comparison.')
        else:
            shared=[c for c in data_a.columns if c in data_b.columns]
            key=st.selectbox('Match rows using a unique ID column (optional)',[None]+shared)
            cmp=analytics.compare_datasets(data_a,data_b,key)
            c=st.columns(4); c[0].metric('Rows A',f'{len(data_a):,}'); c[1].metric('Rows B',f'{len(data_b):,}'); c[2].metric('Columns A',data_a.shape[1]); c[3].metric('Columns B',data_b.shape[1])
            for item in cmp['insights']: show_insight(item)
            t1,t2,t3,t4=st.tabs(['Numeric changes','Category shifts','Row changes','Trend'])
            with t1:
                if cmp['numeric'].empty: st.info('No shared numeric columns.')
                else: st.dataframe(cmp['numeric'],width='stretch',hide_index=True); st.download_button('Download numeric changes',cmp['numeric'].to_csv(index=False).encode(),file_name='numeric_changes.csv',mime='text/csv')
            with t2:
                if cmp['categories'].empty: st.info('No shared category columns.')
                else: st.dataframe(cmp['categories'],width='stretch',hide_index=True)
            with t3:
                if cmp['rows_error']: st.warning(cmp['rows_error'])
                elif cmp['rows'] is None: st.info('Choose an ID column above to see added, removed and changed rows.')
                else:
                    r=cmp['rows']; c=st.columns(4); c[0].metric('Added in B',f"{r['added']:,}"); c[1].metric('Removed from B',f"{r['removed']:,}"); c[2].metric('Changed',f"{r['changed']:,}"); c[3].metric('Unchanged',f"{r['unchanged']:,}")
                    if not r['changes'].empty: st.dataframe(r['changes'],width='stretch',hide_index=True)
            with t4:
                tr=cmp['trend']
                if tr is None: st.info('A trend comparison needs a date column and a numeric measure in both datasets.')
                else: st.plotly_chart(px.line(pd.concat([tr['A'].assign(Dataset='A'),tr['B'].assign(Dataset='B')]),x='Period',y=tr['metric'],color='Dataset',markers=True,title=f"{tr['metric']} over time"),width='stretch',theme=None)
    elif page=='Reports':
        st.subheader('Reports')
        if df is None: st.info('Upload a dataset first.')
        else:
            _,s=profile(df); stats=df.select_dtypes(include=np.number).describe().T.reset_index().rename(columns={'index':'Column'}).round(3)
            if st.button('Generate PDF report',type='primary'):
                try:
                    pdf=make_pdf(df,dataset_name,s,insights(df),stats); st.session_state['pdf_report']=pdf; st.success('Report generated.')
                except Exception as e: st.error(f'Could not generate report: {e}')
            if st.session_state.get('pdf_report'): st.download_button('Download PDF report',st.session_state['pdf_report'],file_name='InsightX_Report.pdf',mime='application/pdf')
            st.download_button('Download current dataset as Excel',to_excel_bytes(df),file_name='dataset.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    elif page=='History':
        st.subheader('Analysis History')
        h=pd.DataFrame(auth.history_rows(user['id']),columns=['Time','Dataset','Question','Result'])
        if h.empty: st.info('No saved analyses yet. Ask questions in AI Analyst or train a model to create history entries.')
        else: st.dataframe(h,width='stretch',height=500); st.download_button('Export history CSV',h.to_csv(index=False).encode(),file_name='analysis_history.csv',mime='text/csv')
        if st.button('Clear history',type='secondary'):
            auth.clear_history(user['id']); st.success('History cleared.'); st.rerun()
    else:
        st.subheader('Settings & About')
        st.markdown('### InsightX — Data Analytics Workspace')
        st.markdown('Dataset profiling, natural-language analysis, visualization, cleaning, machine learning and PDF reporting in one place.')
        st.markdown(f"**Account:** {user['username']} · {user['email']} · Member since {user['created_at']}")
        st.markdown(f'**Upload limit:** {MAX_UPLOAD_MB} MB · **Supported files:** CSV, XLSX, XLS')

# ---------- Help assistant (answers only about InsightX) ----------
with st.container(key='chatbot'):
    with st.popover('💬 Ask InsightX'):
        chat = st.session_state.setdefault('chat', [{'role': 'assistant', 'content': assistant.GREETING}])
        box = st.container(height=320)
        for m in chat: box.chat_message(m['role']).write(m['content'])
        with st.form('chat_form', clear_on_submit=True):
            msg = st.text_input('Message', placeholder='Ask about InsightX...', label_visibility='collapsed', max_chars=300)
            if st.form_submit_button('Send', width='stretch') and msg.strip():
                answer = assistant.reply(msg)
                chat += [{'role': 'user', 'content': msg.strip()}, {'role': 'assistant', 'content': answer}]
                del chat[:-40]
                box.chat_message('user').write(msg.strip()); box.chat_message('assistant').write(answer)
