"""Rule-based help assistant. It only answers questions about InsightX."""
from __future__ import annotations
import re

GREETING = "Hi! I'm the InsightX assistant. Ask me about uploading data, the AI Analyst, insights, EDA, comparing datasets, charts, cleaning, ML Lab, reports, history or your account."
FALLBACK = "I can only help with InsightX. Try asking about uploading data, the data profile, the AI Analyst, visualizations, data cleaning, ML Lab, reports, history, or account security."

TOPICS = [
    (['hello', 'hi', 'hey', 'good morning', 'good evening', 'thanks', 'thank you'], GREETING),
    (['what is insightx', 'about', 'overview of insightx', 'what can', 'features', 'insightx', 'purpose'],
     "InsightX is a data analytics workspace. Upload a CSV or Excel file, check data quality, ask questions in plain language, get business recommendations and a data story, run a one-click EDA, compare two datasets, build charts, clean a copy of your data, try machine learning, and export reports. Everything is available from the left sidebar."),
    (['upload*', 'file', 'csv', 'excel', 'xlsx', 'xls', 'import', 'size', 'limit', 'format'],
     "Use the Upload dataset box in the sidebar. InsightX supports CSV, XLSX and XLS files up to 50 MB. Once loaded, every page works on that dataset."),
    (['dashboard'],
     "The Dashboard shows row, column, missing-cell, duplicate and data-quality figures, a 10-row preview, automated findings, and a distribution chart of the first numeric column."),
    (['profile', 'quality', 'score', 'missing', 'duplicate*', 'statistic*', 'datasets', 'column types'],
     "Datasets & Profile has four tabs: Preview, Column profile, Statistics and Quality & insights. The quality score starts at 100 and drops with the share of missing cells and duplicate rows. It is a quick indicator, not a certification."),
    (['analyst', 'ask', 'question*', 'natural language', 'query', 'queries', 'top 5', 'chat with data'],
     "In AI Analyst you can ask for an overview, top or bottom values grouped by a column (for example top 5 products by revenue), missing values, outliers, summary figures such as average, median, maximum, minimum, total or count, and correlations. Mention exact column names for best results."),
    (['chart*', 'visual*', 'plot', 'graph', 'bar', 'line', 'scatter', 'histogram', 'box', 'heatmap'],
     "Visualizations offers 30 chart types. 3D (rotate with the mouse): bar, scatter, bubble, line, surface, histogram, pie and donut. 2D: bar, horizontal, stacked and grouped bar, line, area, scatter, bubble, histogram, box, violin, pie, donut, sunburst, treemap, funnel, density heatmap, category heatmap, correlation heatmap, radar, scatter matrix and parallel coordinates. Pick the columns you want and download any chart as interactive HTML."),
    (['clean*', 'fill', 'outlier*', 'median', 'mean', 'forward fill', 'working copy'],
     "Data Cleaning works on a separate copy, so your original data is untouched. You can fill missing numbers with the median or mean, drop rows with missing values, forward fill, remove duplicate rows and cap outliers with the IQR rule. Then download the cleaned CSV or reset."),
    (['ml', 'machine learning', 'model*', 'regression', 'classification', 'cluster*', 'train*', 'predict*', 'random forest', 'kmeans', 'k means'],
     "ML Lab supports regression, classification and K-Means clustering. Choose a target and feature columns, set the test split (10-40%), and pick Random Forest or Linear/Logistic Regression. Regression shows MAE, RMSE and R2; classification shows accuracy, precision, recall, F1 and a confusion matrix; clustering shows a silhouette score."),
    (['report*', 'pdf', 'export*', 'download*'],
     "Reports lets you generate a PDF summary with dataset statistics and automated findings, and download the dataset as Excel. You can also download CSV results from the Datasets, AI Analyst and Data Cleaning pages, and charts as HTML."),
    (['history'],
     "Every AI Analyst question and ML Lab run is saved to your account. Open History to review the latest 200 entries, export them as CSV, or clear them. Only you can see your history."),
    (['login', 'log in', 'sign in', 'sign up', 'signup', 'register*', 'account', 'password*', 'logout', 'log out', 'username', 'email'],
     "Create an account with a username, email and password (at least 8 characters with a letter and a number), then sign in. Use Log out in the sidebar when you are done. Your account details appear in Settings."),
    (['secur*', 'password*', 'privacy', 'private', 'safe', 'safety', 'encrypt*', 'hash*', 'lock*', 'protect*'],
     "Passwords are stored only as salted scrypt hashes, never as plain text. After 5 wrong password attempts an account is locked for 15 minutes. History is stored per account, and uploaded datasets stay in your current session only; they are not saved to the database."),
    (['recommend*', 'insight*', 'business', 'suggest*', 'advice', 'action*'],
     "Insights & Story turns your data into business recommendations. For example, if a measure falls it shows which segment drove the drop and suggests actions. Each recommendation has a 'How this was calculated' section listing the columns, method and steps used. It needs a numeric column, and a date column for trend insights."),
    (['story', 'storytelling', 'narrative'],
     "The Data story tab in Insights & Story writes a short narrative from your data: the big picture, what is happening over time, where it comes from, unusual points, relationships and what to do next. You can download it."),
    (['eda', 'exploratory', 'one click', 'one-click', 'full report', 'complete report'],
     "Auto EDA runs a complete exploratory analysis in one click: overview, column summary, distribution and category charts, correlations, trends, data story and recommendations. Download everything as a single HTML report."),
    (['compare', 'comparison', 'two datasets', 'difference*', 'differ*', 'between datasets'],
     "Compare Datasets takes two files (or your loaded dataset plus one file). It shows row and column differences, changes in averages and totals, category share shifts, new or missing values and a trend overlay. Pick a unique ID column to also see added, removed and changed rows."),
    (['explainab*', 'how was', 'calculated', 'how was this calculated', 'how is it calculated', 'which columns', 'method used', 'transparent*', 'calculation*'],
     "Every recommendation has an expander called How this was calculated. It lists the columns used, the method (for example period comparison or the IQR rule), the calculation steps and the supporting data table."),
    (['gpt', 'llm', 'api key', 'rule based', 'rule-based', 'accuracy', 'limitation*', 'not understood', 'understand'],
     "InsightX uses a safe rule-based question engine, not a general language model, and needs no API key. It answers the supported question types by calculating results directly from your dataset. If a question is not understood, use the suggested questions or include the exact column name."),
]


def _norm(text: str) -> str:
    return ' ' + re.sub(r'[^a-z0-9 ]+', ' ', text.lower()) + ' '


def _hit(text: str, keyword: str) -> bool:
    kw = _norm(keyword).strip()
    return (' ' + kw[:-1]) in text if keyword.endswith('*') else (' ' + kw + ' ') in text


def reply(question: str) -> str:
    text = _norm(question)
    if not text.strip(): return 'Please type a question about InsightX.'
    best, best_score = FALLBACK, 0
    for keywords, answer in TOPICS:
        score = sum(_hit(text, k) for k in keywords)
        if score > best_score: best, best_score = answer, score
    return best
