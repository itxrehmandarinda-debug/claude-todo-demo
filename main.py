import json
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from google import genai
import requests

# CONFIGURATION
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_ID = "gemini-2.5-pro"


def fetch_last_24h_arxiv_papers(category="quant-ph", max_results=5):
    now_utc = datetime.now(timezone.utc)
    yesterday_utc = now_utc - timedelta(hours=24)

    start_str = yesterday_utc.strftime("%Y%m%d%d)
    end_str = now_utc.strftime("%Y%m%d%H%M")

    search_query = f"cat:{category}+AND+submittedDate:[{start_str}+TO+{end_str}]"
    url = (
        f"http://export.arxiv.org/api/query?"
        f"search_query={search_query}&start=0&max_results={max_results}"
        f"&sortBy=submittedDate&sortOrder=descending"
    )

    req = urllib.request.urlopen(url, timeout=30)
    xml_data = req.read()
    root = ET.fromstring(xml_data)

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []

    for entry in root.findall("atom:entry", ns):
        title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
        summary = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
        published = entry.find("atom:published", ns).text.strip()
        link = entry.find("atom:id", ns).text.strip()
        authors = [
            author.find("atom:name", ns).text.strip()
            for author in entry.findall("atom:author", ns)
        ]

        papers.append({
            "title": title,
            "authors": authors,
            "published": published,
            "summary": summary,
            "link": link,
        })

    return papers


def analyze_and_generate_content(papers):
    papers_context = json.dumps(papers, indent=2)

    prompt = f"""
You are an expert Quantum Computing & AI researcher. Analyze the following arXiv papers published in the last 24 hours:

{papers_context}

Tasks:
1. Select the single most impactful or novel paper from the list (or synthesize the top breakthroughs if closely related).
2. Fact-check your technical claims strictly against the provided abstract(s) so there are zero hallucinations.
3. Generate a professional, engaging LinkedIn post summarizing the breakthrough, why it matters, and include the arXiv link.
4. Generate a 45-60 second short-form video script (with visual scene cues and voiceover narration) explaining the paper clearly.

Return valid JSON only with keys: "selected_title", "arxiv_link", "fact_check_notes", "linkedin_post", "video_script".
"""

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    return json.loads(response.text)


def main():
    papers = fetch_last_24h_arxiv_papers(category="quant-ph", max_results=5)
    if not papers:
        print("No new quant-ph papers found in the last 24 hours.")
        return

    content = analyze_and_generate_content(papers)

    with open("daily_output.json", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)

    print("Generated content saved to daily_output.json")


if __name__ == "__main__":
    main()
```"
