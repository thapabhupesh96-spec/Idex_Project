

import os
import joblib
import streamlit as st
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Dataset folder path
DATASET_PATH = BASE_DIR / "mountain"

# Folder to save trained models
MODEL_PATH = BASE_DIR / "models"

MODEL_PATH.mkdir(exist_ok=True)

IMAGE_SIZE = (128, 128)

CLASS_NAMES = ["mountain", "not_mountain"]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

st.set_page_config(
    page_title="Mountain Image Classification",
    page_icon="🏔️",
    layout="wide"
)

st.title("🏔️ Mountain Image Classification")

st.write(
    "Machine Learning Image Classification "
    "using Five Algorithms"
)

st.info(
    "Upload an image to predict whether "
    "it contains a mountain or not."
)


# ==========================================
# 2. IMAGE FEATURE EXTRACTION
# ==========================================

def extract_features(image):

    # Correct image orientation
    image = ImageOps.exif_transpose(image)

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert to grayscale
    gray_image = image.convert("L")

    gray_array = np.array(gray_image)

    # HOG feature extraction
    hog_features = hog(
        gray_array,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # Convert to RGB
    rgb_image = image.convert("RGB")

    rgb_array = np.array(rgb_image)

    # Colour histogram extraction
    color_features = []

    for channel in range(3):

        histogram, _ = np.histogram(
            rgb_array[:, :, channel],
            bins=32,
            range=(0, 256)
        )

        histogram = histogram.astype(float)

        histogram = histogram / histogram.sum()

        color_features.extend(histogram)

    # Combine HOG and colour features
    final_features = np.concatenate([
        hog_features,
        np.array(color_features)
    ])

    return final_features


# ==========================================
# 3. LOAD DATASET
# ==========================================

def load_dataset():

    X = []
    y = []

    image_counts = {}

    for label, class_name in enumerate(CLASS_NAMES):

        folder = DATASET_PATH / class_name

        if not folder.is_dir():

            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        count = 0

        for file_path in folder.iterdir():

            if file_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:

                with Image.open(file_path) as img:

                    image = img.convert("RGB")

                    features = extract_features(image)

                    X.append(features)

                    y.append(label)

                    count += 1

            except Exception as e:

                print(
                    f"Skipping {file_path.name}: {e}"
                )

        image_counts[class_name] = count

    if len(X) == 0:

        raise ValueError(
            "No valid images found in the dataset."
        )

    return (
        np.array(X),
        np.array(y),
        image_counts
    )


# ==========================================
# 4. CREATE FIVE ML MODELS
# ==========================================

def create_models(training_size):

    models = {

        "Logistic Regression": Pipeline([

            ("scaler", StandardScaler()),

            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            ))

        ]),

        "Decision Tree": DecisionTreeClassifier(

            max_depth=20,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42

        ),

        "Random Forest": RandomForestClassifier(

            n_estimators=200,
            max_depth=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1

        ),

        "SVM": Pipeline([

            ("scaler", StandardScaler()),

            ("model", SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=42
            ))

        ]),

        "KNN": Pipeline([

            ("scaler", StandardScaler()),

            ("model", KNeighborsClassifier(
                n_neighbors=min(5, training_size),
                weights="distance"
            ))

        ])

    }

    return models


# ==========================================
# 5. TRAIN ALL MODELS
# ==========================================

def train_models():

    X, y, image_counts = load_dataset()

    # Check number of images
    unique, counts = np.unique(
        y,
        return_counts=True
    )

    if len(unique) != 2:

        raise ValueError(
            "Both mountain and not_mountain "
            "images are required."
        )

    if min(counts) < 5:

        raise ValueError(
            "Please add at least 5 images "
            "to each class."
        )

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    # Create models
    models = create_models(len(X_train))

    trained_models = {}

    results = []

    # Train each algorithm
    for name, model in models.items():

        with st.spinner(f"Training {name}..."):

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            trained_models[name] = model

            results.append({

                "Algorithm": name,

                "Accuracy (%)": round(
                    accuracy * 100,
                    2
                )

            })

    # Save trained models
    joblib.dump(
        trained_models,
        MODEL_PATH / "all_models.pkl"
    )

    return (

        trained_models,

        X_test,

        y_test,

        pd.DataFrame(results),

        image_counts

    )


# ==========================================
# 6. TRAINING SECTION
# ==========================================

st.divider()

st.header("Train Machine Learning Models")

if st.button(
    "Train All Models",
    type="primary"
):

    try:

        with st.spinner(
            "Training all five ML algorithms..."
        ):

            (
                models,
                X_test,
                y_test,
                results,
                image_counts
            ) = train_models()

            st.session_state["models"] = models

            st.session_state["X_test"] = X_test

            st.session_state["y_test"] = y_test

            st.session_state["results"] = results

            st.session_state["trained"] = True

        st.success(
            "All five models trained successfully!"
        )

        st.write("Dataset Information")

        st.dataframe(

            pd.DataFrame({

                "Class": list(image_counts.keys()),

                "Images": list(image_counts.values())

            })

        )

    except Exception as e:

        st.error(str(e))


# ==========================================
# 7. MODEL ACCURACY COMPARISON
# ==========================================

if "results" in st.session_state:

    st.divider()

    st.header("Model Accuracy Comparison")

    results = st.session_state["results"]

    st.dataframe(
        results,
        use_container_width=True
    )

    st.bar_chart(

        results.set_index("Algorithm")[
            "Accuracy (%)"
        ]

    )


# ==========================================
# 8. UPLOAD IMAGE
# ==========================================

st.divider()

st.header("Upload Your Image")

uploaded_file = st.file_uploader(

    "Choose an image",

    type=["jpg", "jpeg", "png", "bmp", "webp"]

)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        st.image(

            image,

            caption="Uploaded Image",

            width=400

        )

        if "models" not in st.session_state:

            st.warning(
                "Please train the models first."
            )

        else:

            if st.button(
                "Predict Image",
                type="primary"
            ):

                features = extract_features(image)

                features = features.reshape(1, -1)

                models = st.session_state["models"]

                predictions = []

                probability_results = []

                st.divider()

                st.header("Individual Model Predictions")

                # Get predictions from all five models
                for name, model in models.items():

                    prediction = int(
                        model.predict(features)[0]
                    )

                    predicted_class = CLASS_NAMES[
                        prediction
                    ]

                    predictions.append(prediction)

                    probabilities = model.predict_proba(
                        features
                    )[0]

                    mountain_probability = probabilities[
                        list(model.classes_).index(0)
                    ]

                    probability_results.append({

                        "Algorithm": name,

                        "Prediction": predicted_class,

                        "Mountain Probability (%)": round(
                            mountain_probability * 100,
                            2
                        )

                    })

                # Display individual predictions
                st.dataframe(

                    pd.DataFrame(probability_results),

                    use_container_width=True

                )

                # ==================================
                # 9. MAJORITY VOTING
                # ==================================

                mountain_votes = predictions.count(0)

                not_mountain_votes = predictions.count(1)

                st.divider()

                st.header("Final Prediction")

                st.write(
                    f"Mountain votes: {mountain_votes}/5"
                )

                st.write(
                    f"Not Mountain votes: "
                    f"{not_mountain_votes}/5"
                )

                if mountain_votes > not_mountain_votes:

                    st.success(
                        "🏔️ This is a Mountain Image!"
                    )

                elif not_mountain_votes > mountain_votes:

                    st.warning(
                        "This is NOT a Mountain Image!"
                    )

                else:

                    st.info(
                        "The models are equally divided. "
                        "The result is uncertain."
                    )

                st.caption(
                    "Majority voting shows model agreement, "
                    "not guaranteed prediction accuracy."
                )

    except Exception as e:

        st.error(
            f"Image processing error: {e}"
        )


# ==========================================
# 10. MODEL EVALUATION
# ==========================================

if "models" in st.session_state:

    st.divider()

    st.header("Model Evaluation")

    selected_model = st.selectbox(

        "Select model for evaluation",

        list(st.session_state["models"].keys()),

        key="evaluation_model"

    )

    model = st.session_state["models"][
        selected_model
    ]

    X_test = st.session_state["X_test"]

    y_test = st.session_state["y_test"]

    predictions = model.predict(X_test)

    # Classification report
    st.subheader("Classification Report")

    report = classification_report(

        y_test,

        predictions,

        labels=[0, 1],

        target_names=CLASS_NAMES,

        output_dict=True,

        zero_division=0

    )

    st.dataframe(

        pd.DataFrame(report).transpose(),

        use_container_width=True

    )

    # Confusion matrix
    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(

        y_test,

        predictions,

        labels=[0, 1]

    )

    st.dataframe(

        pd.DataFrame(

            matrix,

            index=["Actual Mountain", "Actual Not Mountain"],

            columns=["Predicted Mountain", "Predicted Not Mountain"]

        ),

        use_container_width=True

    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    st.metric(
        "Selected Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Mountain Image Classification Project | "
    "Logistic Regression | Decision Tree | "
    "Random Forest | SVM | KNN"
)

