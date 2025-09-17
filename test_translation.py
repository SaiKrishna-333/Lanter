import requests
import json

def test_translation(text, target_lang='hi'):
    url = 'http://127.0.0.1:5000/translate'
    headers = {'Content-Type': 'application/json'}
    data = {
        'text': text,
        'target_lang': target_lang
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        if response.status_code == 200:
            return response.json()
        else:
            return {'error': f'Request failed with status {response.status_code}', 'details': response.text}
    except Exception as e:
        return {'error': str(e)}

# Test cases
test_cases = [
    ("That party was lit af!", "hi"),
    ("Yeh movie mast hai!", "en"),
    ("Sema weather da!", "en"),
    ("This is just a test", "hi"),
]

for text, lang in test_cases:
    print(f"\nTesting: '{text}' -> {lang}")
    result = test_translation(text, lang)
    print(json.dumps(result, indent=2))
