from flask import (
    Flask, render_template, request, redirect, url_for,
    session, jsonify, send_file, flash
)
import mysql.connector
import os
import joblib
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

from config import DB_CONFIG, LOW_RISK_THRESHOLD, HIGH_RISK_THRESHOLD
from email_utils import send_email
from chatbot import generate_chatbot_response
from pdf_utils import generate_report_pdf

# For admin CSV evaluation
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

app = Flask(__name__)
app.secret_key = "change_this_secret_key"

# Load trained stroke model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "stroke_model.pkl")
model = joblib.load(MODEL_PATH)


def get_db_connection():
    return mysql.connector.connect(**DB_CONFIG)


def classify_risk(probability):
    if probability < LOW_RISK_THRESHOLD:
        return "Low"
    elif probability < HIGH_RISK_THRESHOLD:
        return "Medium"
    return "High"


# ------------ Helper: Admin algorithm evaluation on CSV ------------

def evaluate_algorithms_on_df(df):
    """
    Takes a pandas DataFrame, trains multiple algorithms,
    returns metrics per algorithm for admin panel.

    - Assumes target column is 'stroke' if present, otherwise last column.
    - Automatically one-hot encodes categorical features.
    - Automatically converts target to numeric (factorize).
    """
    df = df.copy()

    # Drop id if exists
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Fill BMI if exists
    if "bmi" in df.columns:
        df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    # Choose target column
    target_col = "stroke" if "stroke" in df.columns else df.columns[-1]
    if target_col not in df.columns:
        raise ValueError("Target column not found. Expecting 'stroke' or last column as label.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Convert target to numeric labels (0,1,2,...) if not already numeric
    # Factorize works for both numeric and non-numeric safely
    y, _ = pd.factorize(y)

    # One-hot encode all categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Handle case when dataset has only one class (cannot stratify)
    stratify_y = y if len(set(y)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel="rbf", probability=False, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Deep Neural Net": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42),
    }

    results = {}

    for name, clf in models.items():
        try:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(
                y_test, y_pred, output_dict=True, zero_division=0
            )

            # For binary problems, class "1" is usually positive
            if "1" in report:
                cls = report["1"]
            else:
                # Fallback: macro avg for multi-class
                cls = report.get("macro avg", {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1-score": 0.0,
                    "support": 0,
                })

            results[name] = {
                "accuracy": acc,
                "precision": cls.get("precision", 0.0),
                "recall": cls.get("recall", 0.0),
                "f1": cls.get("f1-score", 0.0),
                "support": int(cls.get("support", 0)),
            }
        except Exception as e:
            # If any model fails, keep it but mark metrics as 0 (and you can log e if you like)
            results[name] = {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
            }

    return results


# ---------------- HOME / AUTH (USER) ----------------

@app.route("/")
def index():
    """
    Home route:
    - If NOT logged in (user) and NOT admin -> show login page
    - If logged in as user -> show user home page
    - If admin -> redirect to admin panel
    """
    if session.get("is_admin"):
        return redirect(url_for("admin_panel"))

    if not session.get("user_email"):
        return render_template("login.html")

    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_email"):
        return redirect(url_for("index"))

    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        password = request.form.get("password")

        if not (name and email and password):
            flash("Please fill all fields", "danger")
            return redirect(url_for("register"))

        conn = get_db_connection()
        cur = conn.cursor()
        try:
            cur.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (%s, %s, %s)",
                (name, email, generate_password_hash(password)),
            )
            conn.commit()
            flash("Registration successful. Please login.", "success")
            return redirect(url_for("index"))
        except mysql.connector.Error as e:
            flash("Error: %s" % e, "danger")
        finally:
            cur.close()
            conn.close()
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    # User login (separate from Admin)
    if session.get("user_email"):
        return redirect(url_for("index"))

    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email")
    password = request.form.get("password")

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT * FROM users WHERE email=%s", (email,))
    user = cur.fetchone()
    cur.close()
    conn.close()

    if user and check_password_hash(user["password_hash"], password):
        session["user_email"] = user["email"]
        session["user_name"] = user["name"]
        flash("Login successful.", "success")
        return redirect(url_for("index"))
    else:
        flash("Invalid credentials.", "danger")
        return redirect(url_for("login"))


@app.route("/logout")
def logout():
    # User logout only (admin separate)
    session.pop("user_email", None)
    session.pop("user_name", None)
    flash("Logged out.", "info")
    return redirect(url_for("index"))


# ---------------- ADMIN LOGIN / PANEL ----------------

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """
    Hardcoded admin login:
    Username: Admin
    Password: Admin
    """
    if session.get("is_admin"):
        return redirect(url_for("admin_panel"))

    if request.method == "GET":
        return render_template("admin_login.html")

    username = request.form.get("username")
    password = request.form.get("password")

    if username == "Admin" and password == "Admin":
        session["is_admin"] = True
        flash("Admin login successful.", "success")
        return redirect(url_for("admin_panel"))
    else:
        flash("Invalid Admin credentials.", "danger")
        return redirect(url_for("admin_login"))


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    flash("Admin logged out.", "info")
    return redirect(url_for("index"))


@app.route("/admin/panel", methods=["GET", "POST"])
def admin_panel():
    if not session.get("is_admin"):
        flash("Unauthorized. Please login as Admin.", "danger")
        return redirect(url_for("admin_login"))

    # Fetch users for display
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    cur.execute("SELECT id, name, email, created_at FROM users ORDER BY created_at DESC")
    users = cur.fetchall()
    cur.close()
    conn.close()

    algo_results = None
    algo_names = []
    algo_accuracy = []
    algo_f1 = []

    if request.method == "POST":
        file = request.files.get("data_file")
        if not file or file.filename == "":
            flash("Please select a CSV file to upload.", "warning")
        else:
            try:
                df = pd.read_csv(file)
                algo_results = evaluate_algorithms_on_df(df)
                algo_names = list(algo_results.keys())
                algo_accuracy = [algo_results[name]["accuracy"] for name in algo_names]
                algo_f1 = [algo_results[name]["f1"] for name in algo_names]
                flash("CSV evaluated successfully.", "success")
            except Exception as e:
                flash("Error processing CSV: %s" % e, "danger")

    return render_template(
        "admin_panel.html",
        users=users,
        algo_results=algo_results,
        algo_names=algo_names,
        algo_accuracy=algo_accuracy,
        algo_f1=algo_f1,
    )


# ---------------- PREDICTION (USER) ----------------

@app.route("/predict_form")
def predict_form():
    """Page with prediction form."""
    if not session.get("user_email"):
        flash("Please login to use prediction.", "warning")
        return redirect(url_for("index"))
    return render_template("predict.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not session.get("user_email"):
        flash("Please login first.", "warning")
        return redirect(url_for("index"))

    form = request.form
    try:
        data = {
            "gender": form.get("gender"),
            "age": float(form.get("age") or 0),
            "hypertension": int(form.get("hypertension") or 0),
            "heart_disease": int(form.get("heart_disease") or 0),
            "ever_married": form.get("ever_married"),
            "work_type": form.get("work_type"),
            "Residence_type": form.get("Residence_type"),
            "avg_glucose_level": float(form.get("avg_glucose_level") or 0),
            "bmi": float(form.get("bmi") or 0),
            "smoking_status": form.get("smoking_status"),
        }
        heart_rate = int(form.get("heart_rate") or 0)
        systolic_bp = int(form.get("systolic_bp") or 0)
        diastolic_bp = int(form.get("diastolic_bp") or 0)
        spo2 = int(form.get("spo2") or 0)
    except ValueError:
        flash("Invalid numeric input.", "danger")
        return redirect(url_for("predict_form"))

    X_input = pd.DataFrame([data])
    probability = float(model.predict_proba(X_input)[0][1])
    risk_label = classify_risk(probability)

    # -------- RULE-BASED CLINICAL OVERRIDE --------
    age = data["age"]
    hypertension = data["hypertension"]
    heart_disease = data["heart_disease"]
    avg_glucose = data["avg_glucose_level"]
    bmi = data["bmi"]

    hr = heart_rate
    sbp = systolic_bp
    dbp = diastolic_bp
    spo2_val = spo2

    critical_flags = []

    if age >= 60 and hypertension == 1:
        critical_flags.append("old_age_hypertension")
    if heart_disease == 1:
        critical_flags.append("heart_disease")
    if avg_glucose >= 200:
        critical_flags.append("very_high_glucose")
    if bmi >= 30:
        critical_flags.append("obesity")
    if sbp >= 160 or dbp >= 100:
        critical_flags.append("very_high_bp")
    if hr >= 110:
        critical_flags.append("tachycardia")
    if spo2_val != 0 and spo2_val <= 93:
        critical_flags.append("low_spo2")

    if len(critical_flags) >= 3:
        risk_label = "High"
    elif len(critical_flags) >= 1 and risk_label == "Low":
        risk_label = "Medium"
    # ----------------------------------------------

    user_email = session.get("user_email")

    # Store prediction in DB
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions (
            user_email, age, hypertension, heart_disease, avg_glucose_level, bmi,
            gender, ever_married, work_type, Residence_type, smoking_status,
            heart_rate, systolic_bp, diastolic_bp, spo2,
            risk_probability, risk_label
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """,
        (
            user_email,
            data["age"],
            data["hypertension"],
            data["heart_disease"],
            data["avg_glucose_level"],
            data["bmi"],
            data["gender"],
            data["ever_married"],
            data["work_type"],
            data["Residence_type"],
            data["smoking_status"],
            heart_rate,
            systolic_bp,
            diastolic_bp,
            spo2,
            probability,
            risk_label,
        ),
    )
    conn.commit()
    cur.close()
    conn.close()

    # High risk email alert
    if risk_label == "High" and user_email:
        body = (
            "Dear %s,\n\nOur system detected a HIGH stroke risk at %s.\n"
            "Risk score: %.1f%%. Please consult a doctor immediately if you feel unwell.\n\n"
            "This is an automated educational alert."
            % (
                session.get("user_name", "User"),
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                probability * 100.0,
            )
        )
        send_email(user_email, subject="High Heart Stroke Risk Alert", body=body)

    # Suggestions
    suggestions = []
    if data["bmi"] and data["bmi"] > 25:
        suggestions.append("Your BMI is above the normal range. Consider regular exercise and a balanced diet.")
    if data["avg_glucose_level"] and data["avg_glucose_level"] > 140:
        suggestions.append("Your average glucose level seems high. Regular check-ups and sugar control are important.")
    if data["smoking_status"] and data["smoking_status"] != "never smoked":
        suggestions.append("Smoking increases stroke risk. Try to reduce or quit smoking.")
    if data["hypertension"] == 1:
        suggestions.append("You reported hypertension. Keeping your blood pressure under control is very important.")

    generic_warning = (
        "This result is for awareness and education only, not a medical diagnosis. "
        "Always consult a qualified doctor for clinical decisions."
    )

    return render_template(
        "result.html",
        probability=probability,
        risk_label=risk_label,
        suggestions=suggestions,
        generic_warning=generic_warning,
    )


# ---------------- DASHBOARD + ALGO CHARTS (USER) ----------------

@app.route("/dashboard")
def dashboard():
    user_email = session.get("user_email")
    if not user_email:
        flash("Please login to view your dashboard.", "warning")
        return redirect(url_for("index"))

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    cur.execute(
        "SELECT * FROM predictions WHERE user_email=%s ORDER BY created_at DESC LIMIT 50",
        (user_email,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    dates = []
    probs = []
    labels = []
    for r in rows:
        if r.get("created_at"):
            dates.append(r["created_at"].strftime("%Y-%m-%d %H:%M"))
        else:
            dates.append("")
        probs.append(float(r.get("risk_probability", 0.0)))
        labels.append(r.get("risk_label", ""))

    # Example algorithm comparison values (for UI only; admin has real values)
    algo_names = ["Logistic Regression", "Random Forest", "SVM", "KNN", "Deep Neural Net"]
    algo_accuracy = [0.84, 0.89, 0.86, 0.82, 0.91]
    algo_f1 = [0.80, 0.88, 0.85, 0.79, 0.90]

    return render_template(
        "dashboard.html",
        dates=dates[::-1],
        probs=probs[::-1],
        labels=labels[::-1],
        rows=rows,
        algo_names=algo_names,
        algo_accuracy=algo_accuracy,
        algo_f1=algo_f1,
    )


# ---------------- CHATBOT ----------------

@app.route("/chat")
def chat():
    user_email = session.get("user_email")
    if not user_email:
        flash("Please login to use chatbot.", "warning")
        return redirect(url_for("index"))

    latest_context = None
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    cur.execute(
        "SELECT * FROM predictions WHERE user_email=%s ORDER BY created_at DESC LIMIT 1",
        (user_email,),
    )
    row = cur.fetchone()
    cur.close()
    conn.close()
    latest_context = row

    return render_template("chat.html", latest_context=latest_context)


@app.route("/chatbot", methods=["POST"])
def chatbot_api():
    user_message = request.json.get("message", "")
    user_email = session.get("user_email")
    latest_context = None

    if user_email:
        conn = get_db_connection()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT * FROM predictions WHERE user_email=%s ORDER BY created_at DESC LIMIT 1",
            (user_email,),
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        latest_context = row

    reply = generate_chatbot_response(user_message, latest_context)
    return jsonify({"reply": reply})


# ---------------- PDF REPORT ----------------

@app.route("/report")
def report():
    user_email = session.get("user_email")
    user_name = session.get("user_name")
    if not user_email:
        flash("Please login to download your report.", "warning")
        return redirect(url_for("index"))

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    cur.execute(
        "SELECT * FROM predictions WHERE user_email=%s ORDER BY created_at DESC LIMIT 50",
        (user_email,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    from pathlib import Path
    reports_dir = Path(os.path.dirname(__file__)) / "reports"
    reports_dir.mkdir(exist_ok=True)
    file_path = reports_dir / ("report_%s.pdf" % user_email.replace("@", "_"))

    for r in rows:
        if isinstance(r.get("created_at"), datetime):
            r["created_at"] = r["created_at"].strftime("%Y-%m-%d %H:%M")

    generate_report_pdf(str(file_path), user_name, user_email, rows)
    return send_file(str(file_path), as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
