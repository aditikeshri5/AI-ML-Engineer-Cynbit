"""Cynbit LeadPilot: AI triage for inbound project enquiries (proof of concept).

Run demo + evaluation:  python cynbit_leadpilot.py
Run web app:            streamlit run cynbit_leadpilot.py
Needs: scikit-learn (streamlit only for the web app). All training data is synthetic.
"""
import itertools
import json
import re
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

SERVICES = {
    "AI Automation": ["an AI agent", "a chatbot", "a voice bot", "workflow automation", "an LLM integration", "automated document processing"],
    "Web & Mobile Development": ["a website", "a mobile app", "an ecommerce store", "a web portal", "an Android and iOS app", "a SaaS dashboard"],
    "Cloud & Infrastructure": ["AWS migration", "Azure setup", "a CI/CD pipeline", "Kubernetes deployment", "server cost reduction", "legacy system migration to cloud"],
    "SEO & Digital Growth": ["SEO", "a higher Google ranking", "more organic traffic", "digital marketing", "a technical SEO audit", "funnel optimization"],
    "Training (BitElevate)": ["a full stack course", "a data science training program", "an internship training", "a Python and AI bootcamp", "cybersecurity classes", "placement preparation"],
}
TEMPLATES = ["We need {}", "Looking for {} for our company", "Can you help with {}?", "I want {}",
             "Please share a quote for {}", "Our team is interested in {}"]

# Hand-written messages that are not generated from the templates above.
TEST = [
    ("Our support staff answer the same questions all day, can a bot handle them?", "AI Automation"),
    ("Invoices are typed in by hand, we want that automated using AI", "AI Automation"),
    ("My restaurant needs an app where customers can order food", "Web & Mobile Development"),
    ("The company website looks old and needs a redesign", "Web & Mobile Development"),
    ("Our hosting bill on AWS is far too high", "Cloud & Infrastructure"),
    ("We want to move old on-premise servers to Azure", "Cloud & Infrastructure"),
    ("Nobody finds our clinic on Google search", "SEO & Digital Growth"),
    ("Organic traffic dropped last month, we need an audit", "SEO & Digital Growth"),
    ("I am a student who wants to learn data science with projects", "Training (BitElevate)"),
    ("Do you run a bootcamp for college students on full stack?", "Training (BitElevate)"),
]

QUESTIONS = {
    "AI Automation": ["Which task should be automated, and how often does it occur?", "Where does the data live today?"],
    "Web & Mobile Development": ["Who are the users and what are the three must-have features?", "Is there an existing design or system?"],
    "Cloud & Infrastructure": ["What is the current hosting setup and monthly spend?", "What downtime is acceptable?"],
    "SEO & Digital Growth": ["What is your website and target market?", "Which metric matters most: traffic, leads or sales?"],
    "Training (BitElevate)": ["What is your current skill level?", "How many hours per week can you commit?"],
}


def train():
    rows = [(t.format(p), s) for s, ps in SERVICES.items() for t, p in itertools.product(TEMPLATES, ps)]
    texts, labels = zip(*rows)
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=10, max_iter=2000)).fit(texts, labels)


def score_lead(text):
    """Transparent rule-based priority score (0-100) with reasons."""
    rules = [
        (r"(₹|\$|\brs\.?\s?\d|\binr\b|budget|lakh)", 25, "budget mentioned"),
        (r"(urgent|asap|deadline|this week|this month|within \d+|in \d+ (days|weeks|months))", 20, "timeline given"),
        (r"(our (company|business|team|clinic|startup|firm)|we are|we run)", 15, "organisation enquiry"),
        (r"(\d+\s*(users|branches|employees|orders|customers|invoices))", 10, "scale quantified"),
    ]
    score, reasons = 20, []
    for pattern, points, reason in rules:
        if re.search(pattern, text, re.I):
            score += points
            reasons.append(reason)
    if len(text.split()) >= 20:
        score += 10
        reasons.append("detailed description")
    return min(score, 100), reasons


def analyse(model, text, threshold=0.45):
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    service, confidence = str(model.classes_[best]), float(probs[best])
    score, reasons = score_lead(text)
    priority = "Hot" if score >= 65 else "Warm" if score >= 40 else "Nurture"
    review = confidence < threshold
    questions = QUESTIONS[service]
    reply = ("Thanks for contacting Cynbit. A team member will review your enquiry shortly." if review else
             f"Thanks for contacting Cynbit about {service}. To scope this, could you tell us: " + " ".join(questions))
    return {"service": service, "confidence": round(confidence, 2), "needs_human_review": review,
            "lead_score": score, "priority": priority, "score_reasons": reasons, "draft_reply": reply}


def evaluate(model):
    results = [(t, y, analyse(model, t)) for t, y in TEST]
    correct = sum(r["service"] == y for _, y, r in results)
    auto = [(y, r) for _, y, r in results if not r["needs_human_review"]]
    return {"test_size": len(TEST), "correct": correct, "auto_routed": len(auto),
            "auto_routed_correct": sum(r["service"] == y for y, r in auto),
            "errors": [(t, y, r["service"]) for t, y, r in results if r["service"] != y]}


SAMPLE = ("We run a clinic with 3 branches and need an AI chatbot for appointment booking "
          "within 2 months. Our budget is around ₹2 lakh.")


def main():
    in_streamlit = "streamlit" in sys.modules
    model = train()
    if not in_streamlit:
        print(json.dumps(analyse(model, SAMPLE), indent=2, ensure_ascii=False))
        print(json.dumps(evaluate(model), indent=2))
        return
    import streamlit as st
    st.title("Cynbit LeadPilot")
    st.caption("Proof of concept trained on synthetic data. Replies are drafts for human review.")
    text = st.text_area("Paste a project enquiry", SAMPLE)
    if st.button("Analyse") and text.strip():
        r = analyse(model, text)
        a, b, c = st.columns(3)
        a.metric("Lead score", r["lead_score"])
        b.metric("Priority", r["priority"])
        c.metric("Confidence", r["confidence"])
        st.subheader(r["service"] + (" (needs human review)" if r["needs_human_review"] else ""))
        st.write("Score reasons: " + (", ".join(r["score_reasons"]) or "none"))
        st.text_area("Draft reply", r["draft_reply"])


if __name__ == "__main__":
    main()
