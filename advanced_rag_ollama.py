import requests
import json
url = "http://localhost:11434/api/generate"

payload = {
    "model": "llama3.2:1b",
    "prompt": "Explain RAG",
    "stream": False
}

# response = requests.post(
#     url,
#     json=payload
# )
#
# result = response.json()
response = requests.post(url, json=payload, stream=True)

for line in response.iter_lines():
    if line:
        data = json.loads(line.decode("utf-8"))
        print(data.get("response", ""), end="")

