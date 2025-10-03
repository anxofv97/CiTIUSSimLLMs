import requests
from ..src.sim import load_dataset
def query_length_mean():
    """
    Calculate the mean length of queries in the dataset, excluding duplicates. RESULT: 7.75 (7.79 including duplicates)
    """
    _, df = load_dataset()

    # Drop duplicate queries
    print(df.shape)
    df = df.drop_duplicates(subset=["query"])
    print(df.shape)
    # Word count in query col
    df["word_count"] = df["query"].str.split().str.len()

    # Calc mean of word count
    mean_word_count = df["word_count"].mean()

    print("Word count mean in 'query' (dropping duplicates):", mean_word_count)
    
def test_urls():    
    _, df = load_dataset()
    urls = df['url'].tolist()
    def check_url_status(url):
        headers = {"User-Agent": "Mozilla/5.0"}  # Evita bloqueos simples
        try:
            response = requests.get(url, headers=headers, timeout=10, allow_redirects=True)
            # Consideramos activa si el código está entre 200 y 399
            if 200 <= response.status_code < 400:
                return True
            else:
                return False
        except requests.exceptions.RequestException:
            return False

    activas = 0
    inactivas = 0

    for i, url in enumerate(urls, start=1):
        if check_url_status(url):
            print(f"{i}. {url} -> Activa")
            activas += 1
        else:
            print(f"{i}. {url} -> No activa")
            inactivas += 1

    print("\nResumen:")
    print(f"URLs activas: {activas}")
    print(f"URLs inactivas: {inactivas}")