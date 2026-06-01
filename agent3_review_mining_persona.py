"""
Agent 3: Review Mining & Customer Persona Builder
Scrapes reviews from Google, Amazon, or Shopify product pages,
clusters them into 3-5 customer personas using Groq AI,
and outputs a professional HTML persona deck.

Usage:
    python agent3_review_mining_persona.py --url "https://amazon.com/product/.../reviews"
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama3-70b-8192"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Review Mining & Persona Builder — powered by Groq AI"
    )
    parser.add_argument(
        "--url",
        required=True,
        help="URL of a reviews page (Amazon, Google, Shopify, Yelp, etc.)",
    )
    return parser.parse_args()


def detect_review_platform(url: str) -> str:
    if "amazon.com" in url:
        return "amazon"
    if "google.com/maps" in url or "g.co" in url:
        return "google"
    if ".myshopify.com" in url or "shopify" in url.lower():
        return "shopify"
    if "yelp.com" in url:
        return "yelp"
    if "trustpilot.com" in url:
        return "trustpilot"
    return "generic"


def scrape_amazon_reviews(soup: BeautifulSoup) -> list:
    reviews = []
    # Amazon review containers
    review_divs = (
        soup.find_all("div", {"data-hook": "review"})
        or soup.find_all("div", class_=re.compile(r"review(?!s)", re.I))
    )
    for div in review_divs[:30]:
        # Title
        title_el = (
            div.find("a", {"data-hook": "review-title"})
            or div.find("span", {"data-hook": "review-title"})
        )
        title = title_el.get_text(strip=True) if title_el else ""

        # Body
        body_el = (
            div.find("span", {"data-hook": "review-body"})
            or div.find("div", class_=re.compile(r"review-text", re.I))
        )
        body = body_el.get_text(strip=True) if body_el else ""

        # Rating
        rating_el = div.find("i", {"data-hook": "review-star-rating"}) or div.find(
            "span", class_=re.compile(r"star-rating|a-icon-alt", re.I)
        )
        rating_text = rating_el.get_text(strip=True) if rating_el else ""
        rating_match = re.search(r"(\d(?:\.\d)?)\s*out\s*of\s*5", rating_text, re.I)
        rating = rating_match.group(1) if rating_match else "N/A"

        if body and len(body) > 20:
            reviews.append({
                "title": title[:100],
                "body": body[:600],
                "rating": rating,
                "platform": "amazon",
            })
    return reviews


def scrape_generic_reviews(soup: BeautifulSoup, platform: str) -> list:
    reviews = []

    # Common review selectors across platforms
    selectors = [
        {"attrs": {"itemprop": "reviewBody"}},
        {"class_": re.compile(r"review[-_]?(?:body|text|content|description)", re.I)},
        {"class_": re.compile(r"comment[-_]?(?:body|text|content)", re.I)},
        {"attrs": {"data-testid": re.compile(r"review", re.I)}},
    ]

    for selector in selectors:
        if "attrs" in selector:
            found = soup.find_all(True, selector["attrs"])
        else:
            found = soup.find_all(True, class_=selector["class_"])

        for el in found[:30]:
            text = el.get_text(separator=" ", strip=True)
            if len(text) > 40:
                reviews.append({
                    "title": "",
                    "body": text[:600],
                    "rating": "N/A",
                    "platform": platform,
                })

        if reviews:
            break

    # Fallback: look for blockquotes or paragraphs with review-like content
    if not reviews:
        for el in soup.find_all(["blockquote", "p"]):
            text = el.get_text(strip=True)
            if 50 < len(text) < 1000:
                reviews.append({
                    "title": "",
                    "body": text,
                    "rating": "N/A",
                    "platform": platform,
                })
            if len(reviews) >= 20:
                break

    return reviews


def scrape_reviews(url: str) -> dict:
    platform = detect_review_platform(url)
    print(f"[*] Scraping reviews from {platform}: {url}")

    result = {
        "url": url,
        "platform": platform,
        "reviews": [],
        "product_name": "",
        "status": "partial",
    }

    try:
        session = requests.Session()
        # For Amazon, use a slightly different approach
        if platform == "amazon":
            HEADERS["Accept"] = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
        resp = session.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "lxml")

        # Get product/page name
        title_el = soup.find("h1") or soup.find("title")
        if title_el:
            result["product_name"] = title_el.get_text(strip=True)[:100]

        if platform == "amazon":
            reviews = scrape_amazon_reviews(soup)
        else:
            reviews = scrape_generic_reviews(soup, platform)

        result["reviews"] = reviews
        result["status"] = "scraped"
        print(f"[+] Found {len(reviews)} reviews.")

        if not reviews:
            print("[!] No reviews extracted from DOM. AI will analyze based on URL context.")
            result["status"] = "no_reviews_found"

    except requests.exceptions.HTTPError as e:
        print(f"[!] HTTP error: {e}")
        result["status"] = "http_error"
        result["error"] = str(e)
    except Exception as e:
        print(f"[!] Scrape error: {e}")
        result["status"] = "error"
        result["error"] = str(e)

    return result


def cluster_personas_with_groq(scrape_data: dict) -> dict:
    """Use Groq to cluster reviews into customer personas."""
    if not GROQ_API_KEY:
        print("[!] GROQ_API_KEY not set. Using placeholder personas.")
        return _placeholder_personas()

    client = Groq(api_key=GROQ_API_KEY)
    reviews = scrape_data.get("reviews", [])
    product = scrape_data.get("product_name", "this product")
    url = scrape_data.get("url", "")

    if reviews:
        reviews_text = "\n".join([
            f"[{r.get('rating', 'N/A')}★] {r.get('title', '')} — {r.get('body', '')}"
            for r in reviews[:25]
        ])
    else:
        reviews_text = f"No reviews were directly extracted. Product page: {url}\nProduct/Page: {product}"

    prompt = f"""You are an expert customer research analyst specializing in creating buyer personas from reviews.

Product/Page: {product}
Platform: {scrape_data.get('platform', 'unknown')}

REVIEWS:
{reviews_text[:4000]}

Based on these reviews (or infer from the product context if reviews are limited), identify 4 distinct customer personas.

Return ONLY valid JSON (no markdown, no extra text):
{{
  "product_name": "clean product name",
  "personas": [
    {{
      "persona_number": 1,
      "name": "Memorable persona name (e.g. 'The Overwhelmed Mom')",
      "age_range": "25-35",
      "emoji": "🌟",
      "emotional_intensity": 85,
      "pain_points": ["specific pain 1", "specific pain 2", "specific pain 3"],
      "desires": ["desire 1", "desire 2", "desire 3"],
      "emotional_triggers": ["trigger 1", "trigger 2", "trigger 3"],
      "best_ad_angle": "Specific, actionable ad angle for this persona",
      "sample_review": "A representative review snippet or paraphrase",
      "review_count_estimate": "~30% of reviews",
      "primary_emotion": "frustrated|hopeful|excited|skeptical|loyal"
    }},
    {{
      "persona_number": 2,
      "name": "The Results-Obsessed Professional",
      "age_range": "30-45",
      "emoji": "💼",
      "emotional_intensity": 72,
      "pain_points": ["pain 1", "pain 2", "pain 3"],
      "desires": ["desire 1", "desire 2", "desire 3"],
      "emotional_triggers": ["trigger 1", "trigger 2", "trigger 3"],
      "best_ad_angle": "Specific ad angle",
      "sample_review": "Representative review",
      "review_count_estimate": "~25% of reviews",
      "primary_emotion": "motivated"
    }},
    {{
      "persona_number": 3,
      "name": "The Value Seeker",
      "age_range": "28-50",
      "emoji": "💰",
      "emotional_intensity": 60,
      "pain_points": ["pain 1", "pain 2", "pain 3"],
      "desires": ["desire 1", "desire 2"],
      "emotional_triggers": ["trigger 1", "trigger 2"],
      "best_ad_angle": "Specific ad angle",
      "sample_review": "Representative review",
      "review_count_estimate": "~25% of reviews",
      "primary_emotion": "cautious"
    }},
    {{
      "persona_number": 4,
      "name": "The Brand Loyalist",
      "age_range": "35-55",
      "emoji": "❤️",
      "emotional_intensity": 90,
      "pain_points": ["pain 1", "pain 2"],
      "desires": ["desire 1", "desire 2", "desire 3"],
      "emotional_triggers": ["trigger 1", "trigger 2", "trigger 3"],
      "best_ad_angle": "Specific ad angle",
      "sample_review": "Representative review",
      "review_count_estimate": "~20% of reviews",
      "primary_emotion": "loyal"
    }}
  ],
  "overall_sentiment": "positive|mixed|negative",
  "top_emotional_driver": "The single strongest emotional driver across all reviews",
  "recommended_primary_persona": "Name of the persona to target first with ads"
}}"""

    print("[*] Sending reviews to Groq for persona clustering...")
    try:
        chat = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=2500,
        )
        raw = chat.choices[0].message.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        print("[+] Persona clustering complete.")
        return result
    except Exception as e:
        print(f"[!] Groq error: {e}")
        return _placeholder_personas(error=str(e))


def _placeholder_personas(error: str = "") -> dict:
    msg = error or "Set GROQ_API_KEY in .env to enable AI persona clustering."
    return {
        "product_name": "Product",
        "personas": [
            {
                "persona_number": 1,
                "name": "API Key Required",
                "age_range": "N/A",
                "emoji": "🔑",
                "emotional_intensity": 0,
                "pain_points": [msg],
                "desires": ["Full AI analysis"],
                "emotional_triggers": ["Set GROQ_API_KEY"],
                "best_ad_angle": msg,
                "sample_review": "",
                "review_count_estimate": "N/A",
                "primary_emotion": "neutral",
            }
        ],
        "overall_sentiment": "unknown",
        "top_emotional_driver": msg,
        "recommended_primary_persona": "N/A",
    }


def emotion_color(emotion: str) -> str:
    colors = {
        "frustrated": "#ef4444",
        "hopeful": "#3b82f6",
        "excited": "#f59e0b",
        "skeptical": "#8b5cf6",
        "loyal": "#10b981",
        "motivated": "#06b6d4",
        "cautious": "#f97316",
        "neutral": "#6b7280",
    }
    return colors.get(emotion.lower(), "#6c63ff")


def build_html_report(scrape_data: dict, personas_data: dict) -> str:
    timestamp = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    product = personas_data.get("product_name", scrape_data.get("product_name", "Product"))
    personas = personas_data.get("personas", [])
    sentiment = personas_data.get("overall_sentiment", "unknown")
    top_driver = personas_data.get("top_emotional_driver", "")
    primary_persona = personas_data.get("recommended_primary_persona", "")
    review_count = len(scrape_data.get("reviews", []))

    sentiment_color = {"positive": "#10b981", "mixed": "#f59e0b", "negative": "#ef4444"}.get(sentiment, "#94a3b8")

    # Build persona cards
    persona_cards_html = ""
    intensity_labels = json.dumps([p.get("name", "") for p in personas])
    intensity_data = json.dumps([p.get("emotional_intensity", 0) for p in personas])
    intensity_colors = json.dumps([emotion_color(p.get("primary_emotion", "neutral")) for p in personas])

    for p in personas:
        em_color = emotion_color(p.get("primary_emotion", "neutral"))
        pain_items = "".join(f"<li>{pt}</li>" for pt in p.get("pain_points", []))
        desire_items = "".join(f"<li>{d}</li>" for d in p.get("desires", []))
        trigger_pills = "".join(
            f'<span class="trigger-pill">{t}</span>' for t in p.get("emotional_triggers", [])
        )

        persona_cards_html += f"""
        <div class="persona-card" style="border-top: 4px solid {em_color};">
          <div class="persona-header">
            <div class="persona-emoji">{p.get('emoji', '👤')}</div>
            <div>
              <div class="persona-name">{p.get('name', 'Persona')}</div>
              <div class="persona-meta">
                <span class="badge" style="background:{em_color}22; color:{em_color}; border-color:{em_color};">
                  {p.get('primary_emotion', 'neutral').upper()}
                </span>
                <span class="badge-gray">Age {p.get('age_range', 'N/A')}</span>
                <span class="badge-gray">{p.get('review_count_estimate', '')}</span>
              </div>
            </div>
            <div class="intensity-meter">
              <div class="intensity-label">Emotional Intensity</div>
              <div class="intensity-bar-wrap">
                <div class="intensity-bar" style="width:{p.get('emotional_intensity', 0)}%; background:{em_color};"></div>
              </div>
              <div class="intensity-val" style="color:{em_color};">{p.get('emotional_intensity', 0)}%</div>
            </div>
          </div>

          <div class="persona-grid">
            <div>
              <div class="list-title">Pain Points</div>
              <ul class="persona-list pain-list">{pain_items}</ul>
            </div>
            <div>
              <div class="list-title">Desires</div>
              <ul class="persona-list desire-list">{desire_items}</ul>
            </div>
          </div>

          <div class="triggers-section">
            <div class="list-title">Emotional Triggers</div>
            <div class="triggers-row">{trigger_pills}</div>
          </div>

          <div class="ad-angle-box" style="border-left: 4px solid {em_color};">
            <div class="ad-angle-label">Best Ad Angle</div>
            <div class="ad-angle-text">{p.get('best_ad_angle', 'N/A')}</div>
          </div>

          {f'<div class="sample-review"><span class="review-icon">💬</span> "{p.get("sample_review", "")}"</div>' if p.get("sample_review") else ""}
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Review Mining — Persona Deck</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0f1117; --card: #1a1d27; --accent: #6c63ff;
    --text: #e2e8f0; --muted: #94a3b8; --border: #2d3148;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; }}
  .header {{ background: linear-gradient(135deg, #1a1d27 0%, #2d1469 100%); border-bottom: 2px solid var(--accent); padding: 36px 48px; }}
  .header h1 {{ font-size: 2rem; font-weight: 700; color: #fff; }}
  .header .subtitle {{ color: var(--muted); margin-top: 8px; }}
  .header-meta {{ display: flex; gap: 20px; margin-top: 16px; flex-wrap: wrap; align-items: center; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 40px 24px; }}
  .summary-bar {{ display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 36px; }}
  .sum-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; flex: 1; min-width: 160px; }}
  .sum-val {{ font-size: 1.4rem; font-weight: 700; color: #fff; }}
  .sum-label {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; text-transform: uppercase; }}
  .section-title {{ font-size: 1.1rem; font-weight: 600; color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 20px; }}
  .persona-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 28px; margin-bottom: 24px; }}
  .persona-header {{ display: flex; align-items: flex-start; gap: 20px; margin-bottom: 24px; flex-wrap: wrap; }}
  .persona-emoji {{ font-size: 3rem; line-height: 1; }}
  .persona-name {{ font-size: 1.4rem; font-weight: 700; color: #fff; margin-bottom: 8px; }}
  .persona-meta {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; border: 1px solid; }}
  .badge-gray {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; background: #1e2333; color: var(--muted); border: 1px solid var(--border); }}
  .intensity-meter {{ margin-left: auto; text-align: right; min-width: 160px; }}
  .intensity-label {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; margin-bottom: 6px; }}
  .intensity-bar-wrap {{ background: #12151f; border-radius: 6px; height: 10px; overflow: hidden; }}
  .intensity-bar {{ height: 10px; border-radius: 6px; transition: width 0.6s ease; }}
  .intensity-val {{ font-size: 1.2rem; font-weight: 700; margin-top: 4px; }}
  .persona-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  @media (max-width: 600px) {{ .persona-grid {{ grid-template-columns: 1fr; }} }}
  .list-title {{ font-size: 0.78rem; font-weight: 600; text-transform: uppercase; color: var(--muted); margin-bottom: 10px; letter-spacing: 0.05em; }}
  .persona-list {{ list-style: none; }}
  .pain-list li {{ color: #fca5a5; padding: 5px 0; font-size: 0.9rem; border-bottom: 1px solid #2d1414; }}
  .pain-list li::before {{ content: "✗ "; color: #ef4444; }}
  .desire-list li {{ color: #86efac; padding: 5px 0; font-size: 0.9rem; border-bottom: 1px solid #142d1c; }}
  .desire-list li::before {{ content: "✓ "; color: #10b981; }}
  .pain-list li:last-child, .desire-list li:last-child {{ border-bottom: none; }}
  .triggers-section {{ margin-bottom: 20px; }}
  .triggers-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .trigger-pill {{ background: #1e1b4b; border: 1px solid var(--accent); color: #c4b5fd; padding: 5px 12px; border-radius: 20px; font-size: 0.8rem; }}
  .ad-angle-box {{ background: #12151f; padding: 16px 20px; border-radius: 8px; margin-bottom: 16px; }}
  .ad-angle-label {{ font-size: 0.75rem; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; letter-spacing: 0.05em; }}
  .ad-angle-text {{ color: #fff; font-size: 0.95rem; line-height: 1.6; font-weight: 500; }}
  .sample-review {{ color: var(--muted); font-style: italic; font-size: 0.88rem; line-height: 1.5; }}
  .review-icon {{ margin-right: 6px; }}
  .chart-section {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 28px; margin-bottom: 24px; }}
  .chart-wrap {{ position: relative; height: 280px; max-width: 600px; margin: 0 auto; }}
  .primary-rec {{ background: linear-gradient(135deg, #1e1b4b 0%, #1a3a2a 100%); border: 1px solid var(--accent); border-radius: 12px; padding: 28px; margin-bottom: 24px; }}
  .primary-rec h3 {{ color: #a5b4fc; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }}
  .primary-rec p {{ color: #fff; font-size: 1.1rem; font-weight: 600; }}
  .footer {{ text-align: center; padding: 32px; color: var(--muted); font-size: 0.82rem; border-top: 1px solid var(--border); margin-top: 20px; }}
</style>
</head>
<body>
<div class="header">
  <h1>Customer Persona Deck</h1>
  <div class="subtitle">Review Mining Analysis — {product}</div>
  <div class="header-meta">
    <span style="color: var(--muted); font-size:0.85rem;">Generated: {timestamp}</span>
    <span style="color: var(--muted); font-size:0.85rem;">Platform: {scrape_data.get('platform', 'unknown').capitalize()}</span>
    <span style="color: var(--muted); font-size:0.85rem;">Reviews Analyzed: {review_count}</span>
  </div>
</div>

<div class="container">

  <!-- Summary Bar -->
  <div class="summary-bar">
    <div class="sum-card">
      <div class="sum-val">{review_count}</div>
      <div class="sum-label">Reviews Mined</div>
    </div>
    <div class="sum-card">
      <div class="sum-val">{len(personas)}</div>
      <div class="sum-label">Personas Identified</div>
    </div>
    <div class="sum-card">
      <div class="sum-val" style="color:{sentiment_color};">{sentiment.upper()}</div>
      <div class="sum-label">Overall Sentiment</div>
    </div>
    <div class="sum-card" style="flex:2;">
      <div class="sum-val" style="font-size:1rem;">{top_driver}</div>
      <div class="sum-label">Top Emotional Driver</div>
    </div>
  </div>

  <!-- Primary Recommendation -->
  <div class="primary-rec">
    <h3>Recommended Primary Target Persona</h3>
    <p>{primary_persona}</p>
  </div>

  <!-- Emotional Intensity Chart -->
  <div class="chart-section">
    <div class="section-title">Emotional Intensity by Persona</div>
    <div class="chart-wrap"><canvas id="intensityChart"></canvas></div>
  </div>

  <!-- Persona Cards -->
  <div class="section-title">Persona Profiles</div>
  {persona_cards_html}

</div>

<div class="footer">
  Generated by The Label AI Studios PH — Review Mining Persona Agent &nbsp;|&nbsp; Powered by Groq AI + llama3-70b-8192
</div>

<script>
new Chart(document.getElementById('intensityChart'), {{
  type: 'bar',
  data: {{
    labels: {intensity_labels},
    datasets: [{{
      label: 'Emotional Intensity (%)',
      data: {intensity_data},
      backgroundColor: {intensity_colors},
      borderRadius: 6,
      borderWidth: 0,
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{
      legend: {{ display: false }},
    }},
    scales: {{
      x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#2d3148' }} }},
      y: {{
        ticks: {{ color: '#94a3b8', callback: v => v + '%' }},
        grid: {{ color: '#2d3148' }},
        min: 0, max: 100
      }}
    }}
  }}
}});
</script>
</body>
</html>"""
    return html


def main():
    args = parse_args()
    url = args.url.strip()
    print(f"[*] Starting Review Mining for: {url}")

    scrape_data = scrape_reviews(url)
    personas_data = cluster_personas_with_groq(scrape_data)

    html = build_html_report(scrape_data, personas_data)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"persona_deck_{timestamp_str}.html"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n[✓] Persona deck saved: {output_file}")
    print(f"    Personas identified: {len(personas_data.get('personas', []))}")


if __name__ == "__main__":
    main()
