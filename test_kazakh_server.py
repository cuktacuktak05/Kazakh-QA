import json
import urllib.request

prompt = "Қазақстанның астанасы қай қала? Жауапты қысқа бер."

print("PROMPT (ASCII SAFE):")
print(ascii(prompt))

data = {
    "prompt": prompt,
    "n_predict": 32,
    "temperature": 0.2,
    "top_p": 1.0,
    "repeat_penalty": 1.05
}

request = urllib.request.Request(
    "http://127.0.0.1:9931/completion",
    data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
    headers={"Content-Type": "application/json; charset=utf-8"},
    method="POST"
)

with urllib.request.urlopen(request, timeout=180) as response:
    result = json.loads(response.read().decode("utf-8"))

print("\nMODEL OUTPUT (ASCII SAFE):")
print(ascii(result.get("content", "")))

print("\nTIMINGS:")
print(result.get("timings"))
