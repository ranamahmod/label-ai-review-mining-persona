# label-ai-review-mining-persona

An AI agent that mines product reviews, clusters them into customer personas ranked by emotional intensity, and outputs a persona deck in HTML.

## What It Does

Point the agent at a product review page (Amazon, Yelp, Trustpilot, Shopify, or any generic review page). It scrapes up to 25–30 reviews, sends them to Groq AI, and generates 4 distinct customer personas — each with a name, age range, pain points, desires, emotional triggers, a recommended ad angle, and an emotional intensity score. The output is a professional dark-themed HTML persona deck with a bar chart of emotional intensity by persona.

## Who Buys This and at What Price

Brand strategists, copywriters, media buyers, and product marketers who need to understand buyer psychology before writing ad copy or launching campaigns. Sold as a standalone deliverable at $300–$800 per persona deck, or bundled into a brand strategy package at $1,500–$3,000.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and fill in your GROQ_API_KEY
```

### Required Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Your Groq API key from [console.groq.com](https://console.groq.com) |

## Usage

```bash
python agent3_review_mining_persona.py --url "https://www.amazon.com/product-name/dp/ASIN/ref=cm_cr_dp_d_show_all_btm?ie=UTF8&reviewerType=all_reviews"
```

Works with Amazon, Yelp, Trustpilot, Shopify, and most generic review pages. For Google Maps, pass the business review URL.

## Output

A timestamped HTML persona deck is saved in the current directory:

```
persona_deck_20260601_143022.html
```

The deck includes:
- Summary bar: reviews mined, personas identified, overall sentiment, top emotional driver
- Recommended primary target persona
- Emotional intensity bar chart across all personas
- 4 persona cards, each showing: name, emotion badge, age range, pain points, desires, emotional triggers, best ad angle, and a representative review quote

## Notes

Amazon heavily guards its review pages with bot detection. Results vary by product and session. For products with limited accessible reviews, the AI infers personas from product context and URL. Trustpilot and generic review pages tend to yield the most complete scrapes.

---

Built by [The Label AI Studios PH](https://instagram.com/thelabelaistudios.ph)
