import os
import subprocess
import time
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "models", "repos_final_with_topics.csv")

token = os.getenv("GITHUB_TOKEN")
if not token:
    token = subprocess.check_output(["gh", "auth", "token"], text=True).strip()

headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
}

topics = ["machine-learning", "deep-learning", "nlp", "computer-vision", "data-science"]
repos_by_name = {}

for topic in topics:
    print(f"Searching topic:{topic}...")
    for page in range(1, 6):
        resp = requests.get(
            "https://api.github.com/search/repositories",
            headers=headers,
            params={"q": f"topic:{topic}", "sort": "stars", "order": "desc", "per_page": 100, "page": page},
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"  Search error {topic} p{page}: {resp.status_code}")
            break
        items = resp.json().get("items", [])
        if not items:
            break
        for r in items:
            fn = r["full_name"]
            if fn not in repos_by_name:
                repos_by_name[fn] = {
                    "full_name": fn,
                    "stars": r["stargazers_count"],
                    "forks": r["forks_count"],
                    "open_issues": r["open_issues_count"],
                    "created_at": r["created_at"],
                    "pushed_at": r["pushed_at"],
                    "topics": " ".join(r.get("topics") or []),
                }
        time.sleep(2.1)  # stay comfortably under 30 search req/min

repo_list = list(repos_by_name.values())
print(f"Unique repos collected from Search: {len(repo_list)}")

# Batch-fetch README text, .github/workflows (has_ci), and tests/ (has_tests) via GraphQL
BATCH = 10
enriched = []
for start in range(0, len(repo_list), BATCH):
    batch = repo_list[start : start + BATCH]
    parts = []
    for idx, r in enumerate(batch):
        owner, name = r["full_name"].split("/", 1)
        parts.append(
            f'r{idx}: repository(owner: "{owner}", name: "{name}") {{ '
            f'readmeMd: object(expression: "HEAD:README.md") {{ ... on Blob {{ byteSize text }} }} '
            f'readmeLower: object(expression: "HEAD:readme.md") {{ ... on Blob {{ byteSize text }} }} '
            f'readmeRst: object(expression: "HEAD:README.rst") {{ ... on Blob {{ byteSize text }} }} '
            f'ci: object(expression: "HEAD:.github/workflows") {{ __typename }} '
            f'tests: object(expression: "HEAD:tests") {{ __typename }} '
            f'testDir: object(expression: "HEAD:test") {{ __typename }} '
            f'}}'
        )
    query = "query { " + " ".join(parts) + " }"
    resp = None
    for attempt in range(2):
        try:
            resp = requests.post("https://api.github.com/graphql", headers=headers, json={"query": query}, timeout=15)
            if resp.status_code == 200:
                break
        except Exception as e:
            print(f"  Batch {start} err: {e}", flush=True)
        time.sleep(1)
    if resp is None or resp.status_code != 200:
        continue
    data = resp.json().get("data") or {}
    for idx, r in enumerate(batch):
        node = data.get(f"r{idx}")
        if not node:
            continue
        rm = node.get("readmeMd") or node.get("readmeLower") or node.get("readmeRst")
        has_readme = rm is not None
        readme_size = (rm.get("byteSize") or 0) if rm else 0
        readme_text = (rm.get("text") or "")[:50000] if rm else ""
        has_ci = node.get("ci") is not None
        has_tests = (node.get("tests") is not None) or (node.get("testDir") is not None)
        row = dict(r)
        row.update({
            "has_readme": has_readme,
            "readme_size": readme_size,
            "readme_text": readme_text,
            "has_ci": has_ci,
            "has_tests": has_tests,
        })
        enriched.append(row)
    if (start // BATCH) % 20 == 0:
        print(f"  GraphQL enriched {min(start + BATCH, len(repo_list))}/{len(repo_list)}")

df = pd.DataFrame(enriched)
df["created_at"] = pd.to_datetime(df["created_at"], format="mixed")
df["pushed_at"] = pd.to_datetime(df["pushed_at"], format="mixed")
now = pd.Timestamp.now(tz="UTC")
df["repo_age_days"] = (now - df["created_at"]).dt.days.clip(lower=1)
df["last_commit_days"] = (now - df["pushed_at"]).dt.days.clip(lower=0)
df["days_since_last_commit"] = df["last_commit_days"]
df["stars_per_month"] = df["stars"] / (df["repo_age_days"] / 30).clip(lower=1)

median_spm = df["stars_per_month"].median()
df["quality"] = (
    (df["stars_per_month"] > median_spm) &
    (df["has_ci"] | df["has_tests"])
).astype(int)

df.to_csv(OUT_PATH, index=False)
print(f"Saved {len(df)} repos to {OUT_PATH} | quality=1: {df['quality'].sum()} ({df['quality'].mean()*100:.2f}%)")
