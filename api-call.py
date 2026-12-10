import time, requests
import pandas as pd


url = "https://api.openalex.org/works"
params = {
    "search": "artificial intelligence",       
    "filter": "has_abstract:true,publication_year:2021-2026,type:article,language:en",
    "per-page": 100,
    "cursor": "*",
    "corpus":"all",
    "include_pulled":True,
    "api-key":"1NuZ6zykVYOGH5vGlB5FnA",
}

def rebuild_abstract(word_index):
    # OpenAlex stores abstracts as {word: [positions]} > required to reassemble
    if not word_index:
        return ""
    words = {}
    for word, positions in word_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))

#paste details of a paper from requested datad
def get_work(a_work):
    authors, papers = [], []
    an_author = a_work.get("authorships") or []
    for a in an_author:
        if a.get("author"):
            authors.append(a["author"]["display_name"])

    papers.append({
    "id" : a_work["id"],
    "title" : a_work.get("title"),
    "year" : a_work.get("publication_year"),
    "author": "; ".join(authors),
    "abstract" : rebuild_abstract(a_work.get("abstract_inverted_index"))
    })
    return papers

#max_papers = 10000 will pull 100 extra since len(papers) are set to (less or equal)
max_papers = 10000
papers = []
while params["cursor"] and len(papers) <= max_papers:
    response = requests.get(url, params=params, timeout = 30)
    print("Status code:", response.status_code)
    print("Content type:", response.headers.get("Content-Type"))
    response.raise_for_status()
    data = response.json()

    for a_work in data["results"]:
        papers.extend(get_work(a_work))

    #go to next page
    params["cursor"] = data["meta"].get("next_cursor")
    time.sleep(0.5)
       

df = pd.DataFrame(papers)
print(len(df))
print(df.head(10))
df.info()
df.to_csv("abstracts_raw.csv", index=False)
