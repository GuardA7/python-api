import os
import joblib

from services.preprocessing import (
    preprocess_text
)

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

NB_MODEL_PATH = os.path.join(
    BASE_DIR,
    'models',
    'nb_model.pkl'
)

SVM_MODEL_PATH = os.path.join(
    BASE_DIR,
    'models',
    'svm_model.pkl'
)

nb_model = None
svm_model = None

if os.path.exists(NB_MODEL_PATH):

    nb_model = joblib.load(
        NB_MODEL_PATH
    )

if os.path.exists(SVM_MODEL_PATH):

    svm_model = joblib.load(
        SVM_MODEL_PATH
    )

# =========================
# PREDICT NB
# =========================
def predict_nb(text):

    if nb_model is None:

        return 'Model NB belum ditraining'

    text = preprocess_text(text)

    prediction = nb_model.predict(
        [text]
    )[0]

    return prediction

# =========================
# PREDICT SVM
# =========================
def predict_svm(text):

    if svm_model is None:

        return 'Model SVM belum ditraining'

    text = preprocess_text(text)

    prediction = svm_model.predict(
        [text]
    )[0]

    return prediction
