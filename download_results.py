from src.sim import load_dataset
import os
import json
import hashlib
import requests
from bs4 import BeautifulSoup
from datetime import datetime
 
_, df = load_dataset()
urls = df['url'].tolist()
print(f"Total URLs: {len(urls)}")

ok = 0
no_ok = 0

output_dir = "pages_json"
os.makedirs(output_dir, exist_ok=True)

for i, url in enumerate(urls):
    try:
        response = requests.get(url, timeout=10)
        status = response.status_code
        response.raise_for_status()
        
        # Extraer texto limpio
        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.string.strip() if soup.title else ""
        text = soup.get_text(separator="\n", strip=True)
        
        # Crear ID de archivo seguro
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
        filename = f"{url_hash}.json"
        filepath = os.path.join(output_dir, filename)
        
        # Construir el objeto estándar
        data = {
            "url": url,
            "title": title,
            "content": text,
            "status": status,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        # Guardar como JSON bonito
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        ok += 1
        print(f"{i+1}/{len(urls)} Guardada {url} en {filepath}")

    except Exception as e:
        no_ok += 1
        print(f"Error con {url}: {e}")

print(f"Total OK: {ok}, Total NO OK: {no_ok}")