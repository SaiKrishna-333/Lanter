# Multi-Language Slang & Sentiment Translator

A web application that translates slang/informal language between languages while analyzing sentiment.

## Features

- 🚀 Translate informal/slang text to multiple languages
- 😊 Sentiment analysis (Positive/Negative/Neutral)
- 🔤 Slang normalization
- 🌍 Support for multiple languages
- 🎨 Clean, responsive UI

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd nlp-slang-translator
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Flask application:
   ```bash
   python app.py
   ```

2. Open your web browser and go to `http://localhost:5000`

3. Enter your text, select a target language, and click "Translate & Analyze"

## Supported Languages

- English (en)
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Kannada (kn)
- Malayalam (ml)
- Spanish (es)
- French (fr)
- German (de)

## Adding More Slang

Edit the `SLANG_DICT` in `app.py` to add more slang words and their standard equivalents.

## Dependencies

- Flask
- TextBlob
- Deep Translator
- python-dotenv

## License

MIT
