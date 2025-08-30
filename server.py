from flask import Flask, render_template, request
from nltk.sentiment import SentimentIntensityAnalyzer

# 初始化 Flask 应用
app = Flask(__name__)

# 初始化 VADER 情感分析器
sia = SentimentIntensityAnalyzer()

# 首页：渲染模板（可显示结果）
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None)

# 表单提交版：POST 到 /analyze
@app.route("/analyze", methods=["POST"])
def analyze():
    text = request.form.get("text", "").strip()
    if not text:
        return render_template("index.html", result={"error": "No text provided."})

    scores = sia.polarity_scores(text)
    comp = scores["compound"]
    label = "positive" if comp >= 0.05 else "negative" if comp <= -0.05 else "neutral"

    return render_template("index.html", result={"label": label, "scores": scores})

# 兼容课程前端的 JS：GET /sentimentAnalyzer?textToAnalyze=...
@app.route("/sentimentAnalyzer", methods=["GET"])
def sentiment_analyzer_compat():
    text = (request.args.get("textToAnalyze") or "").strip()
    if not text:
        return "Please enter the text to be analyzed", 400

    scores = sia.polarity_scores(text)
    comp = scores["compound"]
    label = "positive" if comp >= 0.05 else "negative" if comp <= -0.05 else "neutral"

    # 课程原 JS 通常期待纯文本；若需要也可改成返回 JSON
    return f"{label} (scores: {scores})"

# 启动应用
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
