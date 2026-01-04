# SPAMO – AI Spam Message Detector

SPAMO is an AI-powered spam message detection system built using Machine Learning and Django.  
It classifies SMS messages as **Spam** or **Not Spam (Ham)** using trained ML models.

---

## 🚀 Features
- Detects spam and non-spam SMS messages
- Two Machine Learning algorithms:
  - **Algo-1:** Support Vector Machine (SVM) – Recommended
  - **Algo-2:** Random Forest – Comparison model
- Web-based user interface
- REST API for spam detection
- Trained on a **modern SMS & smishing dataset**

---

## 🧠 Machine Learning Details
- Text preprocessing (lowercasing, URL & number normalization)
- TF-IDF vectorization (character & word n-grams)
- Models trained and evaluated using scikit-learn
- Modern dataset containing spam, ham, and smishing messages

---

## 🛠 Tech Stack
- Python
- Django
- Scikit-learn
- Pandas, NumPy
- HTML, CSS, Bootstrap

---

## 📂 Project Structure

spamo/
├── Spam6/
│ ├── Dataset_10191.csv
│ ├── train_models.py
│ ├── algo1_svm.pkl
│ ├── algo2_rf.pkl
├── views.py
├── templates/
├── static/

---

## ▶️ How to Run the Project

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
python manage.py runserver

http://127.0.0.1:8000/

🔌 API Endpoint
POST /api/spam/

Request:
text=Win ₹10000 now click link

Response:
{
  "input_text": "Win ₹10000 now click link",
  "prediction": "spam"
}

| Algorithm              | Accuracy | Notes               |
| ---------------------- | -------- | ------------------- |
| SVM (Algo-1)           | ~99.8%   | Best generalization |
| Random Forest (Algo-2) | ~100%    | Slight overfitting  |

⚠️ Limitations

Some phishing-style messages may be misclassified due to overlapping vocabulary
Accuracy depends on dataset quality

🔮 Future Scope
Confidence score for predictions
Dedicated phishing URL detection
Ensemble model voting
Mobile-friendly UI

👩‍💻 Developed By

Praveena
AI / Machine Learning Project (Django)
