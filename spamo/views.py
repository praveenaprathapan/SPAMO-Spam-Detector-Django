from django.shortcuts import render
from django.views.decorators.cache import cache_control
import os
import joblib
from django.http import JsonResponse
import re
from django.views.decorators.csrf import csrf_exempt

# -------------------------
# Load models ONCE
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model1 = joblib.load(os.path.join(BASE_DIR, "Spam6", "algo1_svm.pkl"))
model2 = joblib.load(os.path.join(BASE_DIR, "Spam6", "algo2_rf.pkl"))

# -------------------------
# Views
# -------------------------

@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def index(request):
    # Always show main page
    return render(request, 'index.html')


@cache_control(no_cache=True, must_revalidate=True, no_store=True)
def checkSpam(request):
    if request.method == "POST":
        algo = request.POST.get("algo")
        rawData = request.POST.get("rawdata")

        if algo == "Algo-1":
            return render(
                request,
                'output.html',
                {"answer": model1.predict([rawData])[0]}
            )

        elif algo == "Algo-2":
            return render(
                request,
                'output.html',
                {"answer": model2.predict([rawData])[0]}
            )

        else:
            return render(
                request,
                'output.html',
                {"answer": "No algorithm selected"}
            )

    else:
        return render(request, 'index.html')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return text
@csrf_exempt
def spam_api(request):
    if request.method == "POST":
        text = request.POST.get("text", "")

        if not text.strip():
            return JsonResponse({"error": "Text is required"}, status=400)

        cleaned = clean_text(text)
        result = model1.predict([cleaned])[0]

        return JsonResponse({
            "input_text": text,
            "cleaned_text": cleaned,
            "prediction": result
        })

    return JsonResponse({
        "message": "Spam Detection API is running"
    })
def api_info(request):
    return render(request, "api_info.html")


