import os
import pandas as pd
from flask import Flask, render_template, request
from sentence_transformers import SentenceTransformer, util, CrossEncoder
import re
import PyPDF2
import docx

# --- 1. INITIALIZE THE FLASK APP AND LOAD MODELS ---
# Models are loaded once when the app starts to be efficient
app = Flask(__name__)
print("Loading models... This might take a moment.")
bi_encoder = SentenceTransformer('models/fine-tuned-bi-encoder')
cross_encoder = CrossEncoder('models/fine-tuned-cross-encoder')
print("✅ Models loaded successfully.")

# --- 2. HELPER FUNCTIONS for Text Extraction and Cleaning ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def extract_text(file_path):
    text = ""
    if file_path.endswith('.pdf'):
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text()
    elif file_path.endswith('.docx'):
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            text += para.text
    elif file_path.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    return text

# --- 3. DEFINE THE MAIN WEB PAGE ROUTE ---
@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    if request.method == 'POST':
        # --- Get data from the form ---
        job_description = request.form['job_description']
        uploaded_files = request.files.getlist('resumes')
        
        # --- Extract text from uploaded resumes ---
        resumes = []
        for file in uploaded_files:
            if file.filename != '':
                # Save temp file to read it
                filepath = os.path.join("temp", file.filename)
                os.makedirs("temp", exist_ok=True)
                file.save(filepath)
                
                resume_text = extract_text(filepath)
                resumes.append({'filename': file.filename, 'text': resume_text})
                
                os.remove(filepath) # Clean up the temp file

        # --- Run the ranking logic ---
        if job_description and resumes:
            # Clean and prepare the texts
            cleaned_jd = clean_text(job_description)
            corpus_resumes = [clean_text(r['text']) for r in resumes]
            
            # STAGE 1: Bi-Encoder Filtering
            query_embedding = bi_encoder.encode(cleaned_jd, convert_to_tensor=True)
            corpus_embeddings = bi_encoder.encode(corpus_resumes, convert_to_tensor=True)
            bi_encoder_hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=len(corpus_resumes))[0]

            # STAGE 2: Cross-Encoder Re-ranking
            cross_inp = [[cleaned_jd, corpus_resumes[hit['corpus_id']]] for hit in bi_encoder_hits]
            cross_scores = cross_encoder.predict(cross_inp)
            
            # Combine scores and sort
            for i in range(len(bi_encoder_hits)):
                bi_encoder_hits[i]['cross-score'] = cross_scores[i]

            ranked_results = sorted(bi_encoder_hits, key=lambda x: x['cross-score'], reverse=True)
            
            # Prepare results for display
            results = []
            for i, hit in enumerate(ranked_results):
                results.append({
                    'Rank': i + 1,
                    'Filename': resumes[hit['corpus_id']]['filename'],
                    'Score': f"{hit['cross-score']:.4f}"
                })

    return render_template('index.html', results=results)

# --- 4. RUN THE APP ---
if __name__ == '__main__':
    app.run(debug=True)