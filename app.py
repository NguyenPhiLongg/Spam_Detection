from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
from scipy.special import expit
import json
import os
import hashlib
import pandas as pd
import re
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

lemmatizer = WordNetLemmatizer()
my_stop_words = ENGLISH_STOP_WORDS

def preprocess_input(text):
    """Hàm xử lý văn bản đầu vào cho giống với lúc train model"""
    text = text.lower()
    text = re.sub(r'\d+', ' numbertoken ', text)
    text = re.sub(r'£|\$', ' moneytoken ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in my_stop_words]
    return ' '.join(cleaned_words)

app = Flask(__name__)

# Load mô hình và vectorizer
try:
    svm_model = joblib.load('svm_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
except Exception as e:
    print("Vui lòng chạy file SVM_Spam_Train.ipynb trước để tạo file .pkl!")

def get_top_keywords(text_vector, top_n=5):
    """Lấy top N từ khóa spam từ vector TF-IDF"""
    feature_names = np.array(vectorizer.get_feature_names_out())
    vector_dense = text_vector.toarray()[0]
    
    # Lấy indices của top N giá trị cao nhất
    top_indices = np.argsort(vector_dense)[-top_n:][::-1]
    
    # Lọc ra những từ có giá trị > 0
    keywords = [(feature_names[i], vector_dense[i]) for i in top_indices if vector_dense[i] > 0]
    return keywords

def calculate_confidence(text_vector):
    """Tính toán độ tin cậy của dự đoán (0-100%)"""
    decision = svm_model.decision_function(text_vector)[0]
    # Chuyển đổi decision score thành xác suất sử dụng sigmoid
    confidence = expit(decision) * 100
    return round(confidence, 2) if confidence >= 50 else round(100 - confidence, 2)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    keywords = None
    email_text = ""
    is_spam = False
    
    if request.method == 'POST':
        email_text = request.form.get('email_text', '')
        
        if email_text.strip() != "":
            # Biến văn bản thành ma trận TF-IDF
            text_vector = vectorizer.transform([email_text])
            
            # Dự đoán
            pred_result = svm_model.predict(text_vector)[0]
            is_spam = pred_result == 1
            prediction = "🚨 SPAM" if is_spam else "✅ LEGITIMATE (Ham)"
            
            # Tính độ tin cậy
            confidence = calculate_confidence(text_vector)
            
            # Lấy top 5 keywords chỉ khi là SPAM
            if is_spam:
                keywords = get_top_keywords(text_vector, top_n=5)
            
    return render_template('index.html', 
                         prediction=prediction, 
                         email_text=email_text,
                         confidence=confidence,
                         keywords=keywords,
                         is_spam=is_spam)

@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """Feedback route - disabled in this version"""
    return jsonify({
        'success': False,
        'message': 'Feedback system is disabled'
    }), 400

@app.route('/model-status', methods=['GET'])
def model_status():
    """Model status route - disabled in this version"""
    return jsonify({
        'message': 'Not available'
    }), 400

@app.route('/quarantine', methods=['GET'])
def view_quarantine():
    """Quarantine route - disabled in this version"""
    return jsonify({
        'message': 'Not available'
    }), 400

@app.route('/quarantine/approve', methods=['POST'])
def approve_quarantine():
    """Approve quarantine route - disabled in this version"""
    return jsonify({
        'message': 'Not available'
    }), 400

if __name__ == '__main__':
    app.run(debug=True)