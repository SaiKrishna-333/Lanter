from flask import Flask, render_template, request, jsonify, send_from_directory
from deep_translator import GoogleTranslator
from langdetect import detect, detect_langs, LangDetectException
from textblob import TextBlob
import emoji
import langcodes
import logging
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
from collections import Counter

# Download required NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize sentiment analyzer
sentiment_analyzer = SentimentIntensityAnalyzer()

app = Flask(__name__)

# Supported languages with their full names and codes
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'hi': 'Hindi',
    'ta': 'Tamil',
    'te': 'Telugu',
    'kn': 'Kannada',
    'ml': 'Malayalam',
    'ur': 'Urdu',
    'bn': 'Bengali',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'zh-cn': 'Chinese (Simplified)',
    'ja': 'Japanese',
    'ko': 'Korean',
    'ar': 'Arabic',
    'el': 'Greek'
}

# Emotion labels mapping to broader categories
EMOTION_CATEGORIES = {
    'joy': ['joy', 'happiness', 'excitement', 'love', 'optimism'],
    'sadness': ['sadness', 'grief', 'suffering', 'disappointment', 'remorse'],
    'anger': ['anger', 'annoyance', 'disgust', 'contempt'],
    'fear': ['fear', 'nervousness', 'anxiety', 'terror'],
    'surprise': ['surprise', 'amazement', 'confusion'],
    'neutral': ['neutral', 'indifference'],
    'disgust': ['disgust', 'dislike', 'aversion'],
    'trust': ['trust', 'acceptance', 'admiration', 'gratitude'],
    'anticipation': ['anticipation', 'interest', 'vigilance']
}

def detect_language(text):
    """Detect the language of the input text with improved accuracy."""
    try:
        # Clean the text
        text = re.sub(r'[^\w\s]', '', text.strip())
        
        # If text is too short, default to English
        if len(text.split()) < 2:
            return 'en'
            
        # Get language probabilities
        lang_probs = detect_langs(text)
        
        # Get the most probable language with confidence
        best_lang = lang_probs[0]
        
        # If confidence is high enough, return the language
        if best_lang.prob > 0.5:
            return best_lang.lang
            
        # For short texts or low confidence, check if it's a mix of scripts
        script_counter = Counter()
        for char in text:
            if '\u0400' <= char <= '\u04FF':  # Cyrillic
                script_counter['cyrillic'] += 1
            elif '\u0900' <= char <= '\u097F':  # Devanagari
                script_counter['devanagari'] += 1
            elif '\u0B80' <= char <= '\u0BFF':  # Tamil
                script_counter['tamil'] += 1
            elif '\u0C00' <= char <= '\u0C7F':  # Telugu
                script_counter['telugu'] += 1
            elif '\u0C80' <= char <= '\u0CFF':  # Kannada
                script_counter['kannada'] += 1
            elif '\u0D00' <= char <= '\u0D7F':  # Malayalam
                script_counter['malayalam'] += 1
                
        # If we have a clear script, return corresponding language
        if script_counter:
            dominant_script = max(script_counter.items(), key=lambda x: x[1])[0]
            script_to_lang = {
                'cyrillic': 'ru',
                'devanagari': 'hi',
                'tamil': 'ta',
                'telugu': 'te',
                'kannada': 'kn',
                'malayalam': 'ml'
            }
            return script_to_lang.get(dominant_script, 'en')
            
        return best_lang.lang if best_lang.prob > 0.3 else 'en'
        
    except (LangDetectException, Exception) as e:
        logging.warning(f"Language detection failed: {str(e)}")
        return 'en'  # Default to English if detection fails

def translate_text(text, target_lang='en'):
    """Translate text to target language using Google Translator."""
    if not text or not text.strip():
        return ""
    
    try:
        # First detect the source language
        source_lang = detect_language(text)
        
        # If source and target are the same, return original text
        if source_lang == target_lang:
            return text
            
        # Translate using deep_translator
        translator = GoogleTranslator(source='auto', target=target_lang)
        translated = translator.translate(text)
        return translated
    except Exception as e:
        logger.error(f"Translation error: {str(e)}")
        return text  # Return original text on translation failure

def analyze_sentiment(text):
    """Analyze sentiment and emotions in the text with simplified emotion detection."""
    try:
        if not text or not text.strip():
            return {
                'sentiment': 'neutral',
                'confidence': 0.5,
                'emotion': 'neutral',
                'emotion_label': 'Neutral',
                'emotion_confidence': 0.5
            }
        
        # Initialize VADER sentiment analyzer
        sia = SentimentIntensityAnalyzer()
        text_lower = text.lower()
        
        # Get sentiment scores
        sentiment_scores = sia.polarity_scores(text)
        compound = sentiment_scores['compound']
        
        # Define emotion word lists with weights
        emotion_mapping = {
            'joy': (['happy', 'joy', 'excited', 'amazing', 'wonderful', 'great', 'love', 'loved', 'like', 'liked', 'enjoy', 'enjoyed'], 1.0),
            'sadness': (['sad', 'sadness', 'unhappy', 'depressed', 'miserable', 'grief', 'heartbroken', 'cry', 'crying'], 1.2),
            'anger': (['angry', 'mad', 'hate', 'hated', 'hateful', 'rage', 'furious', 'annoyed', 'irritated', 'pissed'], 1.3),
            'fear': (['fear', 'scared', 'afraid', 'frightened', 'terrified', 'worried', 'anxious', 'nervous', 'panic'], 1.2),
            'surprise': (['surprise', 'surprised', 'amazed', 'astonished', 'shocked', 'wow', 'whoa', 'unexpected'], 1.1),
            'disgust': (['disgust', 'disgusted', 'revolting', 'sickening', 'nasty', 'gross', 'vile', 'repulsive'], 1.3),
            'trust': (['trust', 'trusted', 'believe', 'believed', 'faith', 'confidence', 'reliable', 'dependable'], 1.0),
            'anticipation': (['anticipate', 'anticipated', 'expect', 'expected', 'hope', 'hoped', 'excited', 'eager', 'waiting'], 1.0)
        }
        
        # Initialize emotion scores
        emotions = {emotion: 0.0 for emotion in emotion_mapping}
        
        # Check for each emotion's keywords
        for emotion, (keywords, weight) in emotion_mapping.items():
            for keyword in keywords:
                if keyword in text_lower:
                    emotions[emotion] += weight
        
        # Boost scores based on punctuation and sentiment
        if '!' in text:
            emotions['surprise'] += 1.0
            if compound > 0.1:
                emotions['joy'] += 0.7
            else:
                emotions['fear'] += 0.7
                
        if '?' in text:
            emotions['anticipation'] += 0.8
        
        # Add sentiment influence
        if compound > 0.1:  # Positive
            emotions['joy'] += 1.0
            emotions['trust'] += 0.5
        elif compound < -0.1:  # Negative
            emotions['sadness'] += 1.0
            emotions['anger'] += 0.7
            
        # Find dominant emotion
        dominant_emotion = max(emotions.items(), key=lambda x: x[1])
        emotion = dominant_emotion[0]
        max_score = dominant_emotion[1]
        
        # Map to sentiment
        if emotion in ['joy', 'trust', 'anticipation']:
            sentiment = 'positive'
        elif emotion in ['sadness', 'anger', 'fear', 'disgust']:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Calculate confidence (0.1 to 0.99)
        confidence = min(0.99, max(0.1, abs(compound) * 1.5))
        emotion_confidence = min(0.99, max(0.1, max_score / 3.0))
        
        # Map emotion to readable label
        emotion_labels = {
            'joy': 'Joyful',
            'sadness': 'Sad',
            'anger': 'Angry',
            'fear': 'Fearful',
            'surprise': 'Surprised',
            'disgust': 'Disgusted',
            'trust': 'Trusting',
            'anticipation': 'Anticipating',
            'neutral': 'Neutral'
        }
        
        emotion_label = emotion_labels.get(emotion, 'Neutral')
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'emotion': emotion,
            'emotion_label': emotion_label,
            'emotion_confidence': emotion_confidence
        }
        
    except Exception as e:
        logging.error(f"Error in sentiment analysis: {str(e)}", exc_info=True)
        # Fallback to neutral with medium confidence
        return {
            'sentiment': 'neutral',
            'confidence': 0.5,
            'emotion': 'neutral',
            'emotion_label': 'Neutral',
            'emotion_confidence': 0.5
        }

@app.route('/')
def home():
    """Render the main page with supported languages."""
    return render_template('index.html', languages=SUPPORTED_LANGUAGES)

@app.route('/translate', methods=['POST'])
def translate():
    """Handle translation and sentiment analysis requests."""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        target_lang = data.get('target_lang', 'en')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
            
        # Validate target language
        if target_lang not in SUPPORTED_LANGUAGES:
            return jsonify({'error': 'Unsupported target language'}), 400
            
        # Detect language
        detected_lang = detect_language(text)
        
        # Translate to English for sentiment analysis if not already in English
        translated_to_en = text
        if detected_lang != 'en':
            translated_to_en = translate_text(text, 'en')
        
        # Analyze sentiment and emotions
        analysis_result = analyze_sentiment(translated_to_en)
        
        # Translate to target language if needed
        final_translation = text
        if target_lang != detected_lang:
            final_translation = translate_text(translated_to_en, target_lang)
        
        # Get emotion emoji
        emotion_emoji = {
            'joy': '😊',
            'sadness': '😢',
            'anger': '😠',
            'fear': '😨',
            'surprise': '😲',
            'neutral': '😐',
            'disgust': '🤢',
            'trust': '🤝',
            'anticipation': '🤔'
        }.get(analysis_result['emotion'], '❓')
        
        return jsonify({
            'original_text': text,
            'detected_language': {
                'code': detected_lang,
                'name': SUPPORTED_LANGUAGES.get(detected_lang, 'Unknown')
            },
            'target_language': {
                'code': target_lang,
                'name': SUPPORTED_LANGUAGES.get(target_lang, 'Unknown')
            },
            'translated_text': final_translation,
            'sentiment': {
                'label': analysis_result['sentiment'],
                'confidence': analysis_result['confidence']
            },
            'emotion': {
                'category': analysis_result['emotion'],
                'label': analysis_result['emotion_label'],
                'confidence': analysis_result['emotion_confidence'],
                'emoji': emotion_emoji
            },
            'analysis': {
                'is_positive': analysis_result['sentiment'] in ['positive', 'joy', 'trust'],
                'is_negative': analysis_result['sentiment'] in ['negative', 'sadness', 'anger', 'fear', 'disgust'],
                'is_neutral': analysis_result['sentiment'] in ['neutral', 'surprise', 'anticipation']
            }
        })
        
    except Exception as e:
        logger.error(f"Error in translate endpoint: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'An error occurred during processing',
            'details': str(e)
        }), 500

@app.route('/favicon.ico')
def favicon():
    return send_from_directory('static', 'favicon.ico', mimetype='image/vnd.microsoft.icon')

if __name__ == '__main__':
    app.run(debug=True)
