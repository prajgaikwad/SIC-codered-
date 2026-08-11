from typing import List, Optional

from fastapi import FastAPI, Form, Request, File, UploadFile
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
import mysql.connector
import pandas as pd
from pandas.errors import EmptyDataError
import pickle
import os
import re
import math
import json
import csv
import tempfile
from urllib.parse import quote
from sklearn.linear_model import LinearRegression

from feature_column_pca import append_new_feature_using_pca

app = FastAPI()

SESSION_SECRET = os.environ.get("SESSION_SECRET", "dev-session-secret-change-in-production")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
FEATURE_CONFIG_PATH = os.path.join(BASE_DIR, "feature_config.json")

# Compulsory: always used for training (numeric only; exclude Student_ID, Final_CGPA)
COMPULSORY_FEATURES = [
    "Total_Lectures",
    "Lectures_Attended",
    "Attendance_Percentage",
    "Internal_Test_1",
    "Internal_Test_2",
    "Assignment_Score",
    "Previous_CGPA",
    "Lab_Marks",
]

# Optional: admin can select which to include
OPTIONAL_FEATURES = [
    "Study_Hours",
    "Lab_Score",
    "Viva_Score",
    "Project_Marks",
    "Extra_Curricular",
    "Voluntary_Score",
]

DEFAULT_FEATURE_CONFIG = {
    "features": COMPULSORY_FEATURES + OPTIONAL_FEATURES,
    "optional_features": OPTIONAL_FEATURES,
}

model = None
selected_feature_names: List[str] = []

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------- FEATURE CONFIG & MODEL ----------------

def save_feature_config(optional_selected: List[str], full_features: Optional[List[str]] = None):
    """Persist selected optional features; full_features = compulsory + optional for model."""
    optional_selected = optional_selected or []
    if full_features is None:
        full_features = COMPULSORY_FEATURES + [
            f for f in OPTIONAL_FEATURES if f in optional_selected
        ]
    config = {"optional_features": optional_selected, "features": full_features}
    with open(FEATURE_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)
    return config


def load_feature_config():
    """Load config; create default if missing."""
    if not os.path.exists(FEATURE_CONFIG_PATH):
        return save_feature_config(
            OPTIONAL_FEATURES,
            COMPULSORY_FEATURES + OPTIONAL_FEATURES,
        )
    with open(FEATURE_CONFIG_PATH, "r") as f:
        return json.load(f)


def get_dataset_columns() -> List[str]:
    """
    Optional features only (admin can select these).
    Compulsory features are always included and not shown as checkboxes.
    """
    if not os.path.exists(DATASET_PATH):
        return []

    try:
        df = pd.read_csv(DATASET_PATH)
    except EmptyDataError:
        return []

    numeric_cols = set(df.select_dtypes(include=["number"]).columns)

    # Start with built-in optional features that are numeric
    candidates = {c for c in OPTIONAL_FEATURES if c in numeric_cols}

    # Also include any optional_features persisted in feature_config.json (e.g. newly added derived features)
    try:
        config = load_feature_config()
        configured = config.get("optional_features", [])
        for c in configured:
            if c in numeric_cols:
                candidates.add(c)
    except Exception:
        # If config cannot be read, fall back to built-in OPTIONAL_FEATURES only
        pass

    return sorted(candidates)


def get_all_dataset_columns() -> List[str]:
    """Return ALL column names from dataset.csv (for Add Derived Feature form)."""
    if not os.path.exists(DATASET_PATH):
        return []
    try:
        df = pd.read_csv(DATASET_PATH, nrows=1)
        return list(df.columns)
    except EmptyDataError:
        return []


def retrain_model():
    """
    Retrain using compulsory features + admin-selected optional features.
    """
    global model, selected_feature_names

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"dataset.csv not found at {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    if "Final_CGPA" not in df.columns:
        raise ValueError("dataset.csv must contain a 'Final_CGPA' target column")

    numeric_df = df.select_dtypes(include=["number"])
    config = load_feature_config()
    optional_selected = config.get("optional_features", [])

    # Compulsory (only those present and numeric)
    compulsory = [f for f in COMPULSORY_FEATURES if f in numeric_df.columns]
    # Optional (only those selected and present)
    optional = [f for f in optional_selected if f in numeric_df.columns and f in OPTIONAL_FEATURES]

    candidate_features = compulsory + optional
    if not candidate_features:
        optional_selected = OPTIONAL_FEATURES
        optional = [f for f in OPTIONAL_FEATURES if f in numeric_df.columns]
        candidate_features = compulsory + optional
        save_feature_config(optional_selected, candidate_features)

    X = numeric_df[candidate_features]
    y = df["Final_CGPA"]

    lr = LinearRegression()
    lr.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(lr, f)

    model = lr
    selected_feature_names = candidate_features
    save_feature_config(optional_selected, candidate_features)
    return lr


def load_or_initialize_model():
    """Load existing model.pkl or train a new one if missing."""
    global model, selected_feature_names

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        config = load_feature_config()
        selected_feature_names = config.get("features", COMPULSORY_FEATURES + OPTIONAL_FEATURES)
    else:
        retrain_model()


# Initialize model on startup
load_or_initialize_model()


# ---------------- DATABASE CONFIG ----------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "Shivani#2006",   # 🔴 change this
}

DATABASE_NAME = "student_db"

# ---------------- CREATE DATABASE + TABLE ----------------
def initialize_database():
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()

    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DATABASE_NAME}")
    cursor.execute(f"USE {DATABASE_NAME}")

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS student_performance (
        enroll_no VARCHAR(20) PRIMARY KEY,
        name VARCHAR(100),
        password VARCHAR(50),
        sem1_attendance DECIMAL(5,2),
        sem1_sgpa DECIMAL(3,2),
        sem2_attendance DECIMAL(5,2),
        sem2_sgpa DECIMAL(3,2),
        sem3_attendance DECIMAL(5,2),
        sem3_sgpa DECIMAL(3,2),
        sem4_attendance DECIMAL(5,2),
        sem4_sgpa DECIMAL(3,2),
        sem5_attendance DECIMAL(5,2),
        sem5_sgpa DECIMAL(3,2),
        sem6_total_lectures INT,
        sem6_attended_lectures INT,
        internal_1 INT,
        internal_2 INT,
        assignment_score INT,
        lab_marks INT DEFAULT 0,
        study_hours INT DEFAULT 0,
        lab_score INT DEFAULT 0,
        viva_score INT DEFAULT 0,
        project_marks INT DEFAULT 0,
        extra_curricular INT DEFAULT 0,
        voluntary_score INT DEFAULT 0
    )
    """)

    # Ensure new columns exist (for existing DBs)
    for col, dtype in [
        ("lab_marks", "INT DEFAULT 0"),
        ("study_hours", "INT DEFAULT 0"),
        ("lab_score", "INT DEFAULT 0"),
        ("viva_score", "INT DEFAULT 0"),
        ("project_marks", "INT DEFAULT 0"),
        ("extra_curricular", "INT DEFAULT 0"),
        ("voluntary_score", "INT DEFAULT 0"),
    ]:
        try:
            cursor.execute(f"ALTER TABLE student_performance ADD COLUMN {col} {dtype}")
        except mysql.connector.Error:
            pass  # column already exists

    cursor.execute("SELECT COUNT(*) FROM student_performance")
    count = cursor.fetchone()[0]

    if count == 0:
        cursor.executemany("""
        INSERT INTO student_performance (
            enroll_no, name, password,
            sem1_attendance, sem1_sgpa, sem2_attendance, sem2_sgpa, sem3_attendance, sem3_sgpa,
            sem4_attendance, sem4_sgpa, sem5_attendance, sem5_sgpa,
            sem6_total_lectures, sem6_attended_lectures, internal_1, internal_2, assignment_score,
            lab_marks, study_hours, lab_score, viva_score, project_marks, extra_curricular, voluntary_score
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, [
            ('SOE001','Om Lokhande','123',82,7.8,80,7.5,85,8,78,7.2,81,7.6,60,48,15,14,8, 18,8,9,9,45,8,7),
            ('SOE002','Shivani Saraswat','123',95,9.2,94,9.4,96,9.5,92,9.1,98,9.8,60,58,19,20,10, 17,7,8,8,42,7,7),
            ('SOE003','Soumya Pandey','123',70,6.5,65,6,68,6.2,60,5.8,62,5.5,60,38,11,9,6, 16,6,7,7,38,6,6),
            ('SOE004','Pragati Attarkar','123',88,8.1,85,7.9,82,7.7,86,8,84,7.8,60,51,16,15,9, 17,7,8,8,41,7,6),
            ('SOE005','Prajwal Gaikwad','123',60,5.5,68,6.4,75,7.2,82,8.1,88,8.5,60,54,17,18,9, 15,6,7,7,40,6,6)
        ])

    # Table for "Add Derived Feature" CSV uploads (testing data)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS derived_feature_test_data (
        id INT AUTO_INCREMENT PRIMARY KEY,
        feature_name VARCHAR(100),
        total_marks INT,
        value_1 DOUBLE,
        value_2 DOUBLE,
        value_3 DOUBLE
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS admins (
        admin_id VARCHAR(50) PRIMARY KEY,
        password VARCHAR(100) NOT NULL
    )
    """)
    cursor.execute("SELECT COUNT(*) FROM admins")
    if cursor.fetchone()[0] == 0:
        cursor.execute(
            "INSERT INTO admins (admin_id, password) VALUES (%s, %s)",
            ("admin", "admin123"),
        )

    conn.commit()
    cursor.close()
    conn.close()

initialize_database()

# ---------------- HELPER FUNCTIONS ----------------

def calculate_risk(attendance, predicted_cgpa):
    risk = 100 - ((attendance * 0.5) + (predicted_cgpa * 5))
    return round(max(min(risk, 100), 0), 2)

def classify(cgpa):
    if cgpa >= 8:
        return "High Performer"
    elif cgpa >= 6:
        return "Average Performer"
    else:
        return "Low Performer"


def require_admin_session(request: Request):
    if not request.session.get("is_admin"):
        return RedirectResponse(url="/", status_code=303)
    return None


# ---------------- ROUTES ----------------

@app.get("/admin")
def admin_page(request: Request):
    """
    Admin panel: compulsory features always included; optional features as checkboxes.
    """
    redir = require_admin_session(request)
    if redir:
        return redir
    optional_columns = get_dataset_columns()
    config = load_feature_config()
    selected_optional = config.get("optional_features", [])
    success = request.query_params.get("success") == "1"
    add_feature_success = request.query_params.get("add_feature_success") == "1"
    all_dataset_columns = get_all_dataset_columns()

    return templates.TemplateResponse(
        "admin.html",
        {
            "request": request,
            "compulsory_features": COMPULSORY_FEATURES,
            "optional_columns": optional_columns,
            "selected_optional": selected_optional,
            "success": success,
            "add_feature_success": add_feature_success,
            "all_dataset_columns": all_dataset_columns,
        },
    )


@app.post("/admin")
def admin_update(
    request: Request,
    features: Optional[List[str]] = Form(default=None),
):
    """
    Save selected optional features, retrain the model, redirect with success.
    """
    redir = require_admin_session(request)
    if redir:
        return redir
    selected_optional = features or []
    save_feature_config(selected_optional)
    retrain_model()

    base_url = str(request.url_for("admin_page"))
    url = f"{base_url}?success=1"
    return RedirectResponse(url=url, status_code=303)


# =====================================================
# ADD NEW DERIVED FEATURE (admin only)
# =====================================================

NEW_FEATURE_CSV_PATH = os.path.join(BASE_DIR, "new_feature.csv")


@app.post("/add-feature")
async def add_derived_feature(
    request: Request,
    feature_name: str = Form(...),
    total_marks: int = Form(...),
    selected_features: Optional[List[str]] = Form(default=None),
    csv_file: UploadFile = File(...),
):
    """
    Add a new derived feature: upload any CSV, create dynamic table from feature_name,
    insert all rows, write new_feature.csv, redirect to admin. No fixed column validation.
    """
    redir = require_admin_session(request)
    if redir:
        return redir
    selected = selected_features or []

    if len(selected) != 3:
        base_url = str(request.url_for("admin_page"))
        return RedirectResponse(
            url=f"{base_url}?add_feature_error=1&msg=Exactly+3+features+must+be+selected",
            status_code=303,
        )

    temp_path = None
    try:
        suffix = os.path.splitext(csv_file.filename or "")[1] or ".csv"
        fd, temp_path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                content = await csv_file.read()
                f.write(content)
        except Exception:
            os.close(fd)
            raise

        df = pd.read_csv(temp_path)
        if df.empty or len(df.columns) == 0:
            base_url = str(request.url_for("admin_page"))
            return RedirectResponse(
                url=f"{base_url}?add_feature_error=1&msg=CSV+is+empty+or+has+no+columns",
                status_code=303,
            )
        # Normalize column names (strip BOM/whitespace) so "enroll_no" and value column match
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]

        # Table name from feature_name: e.g. "Performance_Index" -> performance_index_data
        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", feature_name.strip()).strip("_")
        table_name = (safe_name.lower() + "_data") if safe_name else "derived_feature_data"

        def sql_identifier(s: str) -> str:
            return "`" + re.sub(r"`", "", str(s).strip()) + "`"

        conn = None
        try:
            conn = mysql.connector.connect(**DB_CONFIG, database=DATABASE_NAME)
            cursor = conn.cursor()

            # Drop and recreate table so schema always matches current CSV (enroll_no + value column)
            cursor.execute(f"DROP TABLE IF EXISTS {table_name}")

            # Infer column types from CSV (numeric -> DOUBLE, else VARCHAR)
            col_defs = ["id INT AUTO_INCREMENT PRIMARY KEY"]
            for col in df.columns:
                c = str(col).strip()
                if not c:
                    continue
                try:
                    if pd.api.types.is_numeric_dtype(df[c]):
                        col_defs.append(f"{sql_identifier(c)} DOUBLE")
                    else:
                        col_defs.append(f"{sql_identifier(c)} VARCHAR(255)")
                except Exception:
                    col_defs.append(f"{sql_identifier(c)} VARCHAR(255)")

            create_sql = f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(col_defs)})"
            cursor.execute(create_sql)

            cols = [str(c).strip() for c in df.columns if str(c).strip()]
            placeholders = ", ".join(["%s"] * len(cols))
            cols_sql = ", ".join(sql_identifier(c) for c in cols)
            insert_sql = f"INSERT INTO {table_name} ({cols_sql}) VALUES ({placeholders})"

            for _, row in df.iterrows():
                vals = []
                for c in cols:
                    v = row.get(c)
                    if pd.isna(v):
                        vals.append(None)
                    elif isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals.append(float(v))
                    else:
                        vals.append(str(v)[:255] if v is not None else None)
                cursor.execute(insert_sql, tuple(vals))

            conn.commit()

            # Add derived feature column to student_performance and fill from CSV
            derived_col = re.sub(r"[^a-zA-Z0-9]+", "_", feature_name.strip()).strip("_").lower()
            if derived_col:
                try:
                    cursor.execute(f"ALTER TABLE student_performance ADD COLUMN `{derived_col}` DOUBLE DEFAULT NULL")
                except mysql.connector.Error:
                    pass  # column already exists

                # Pick value column: same name as feature, or first numeric, or first column
                value_col = None
                for c in cols:
                    if re.sub(r"[^a-zA-Z0-9]+", "_", str(c).strip()).lower() == derived_col:
                        value_col = c
                        break
                if value_col is None:
                    for c in cols:
                        try:
                            if pd.api.types.is_numeric_dtype(df[c]):
                                value_col = c
                                break
                        except Exception:
                            pass
                if value_col is None and cols:
                    value_col = cols[0]

                # Match rows to students by enroll_no (CSV format: enroll_no, value_column)
                id_col = None
                for c in cols:
                    if re.sub(r"[^a-zA-Z0-9]+", "_", str(c).strip()).lower() == "enroll_no":
                        id_col = c
                        break

                if id_col and value_col:
                    for _, row in df.iterrows():
                        key = row.get(id_col)
                        val = row.get(value_col)
                        if pd.isna(key) or pd.isna(val):
                            continue
                        key = str(key).strip()
                        try:
                            num_val = float(val)
                        except (TypeError, ValueError):
                            continue
                        cursor.execute(
                            f"UPDATE student_performance SET `{derived_col}` = %s WHERE enroll_no = %s",
                            (num_val, key),
                        )
                elif value_col and len(df) > 0:
                    cursor.execute("SELECT enroll_no FROM student_performance ORDER BY enroll_no")
                    student_ids = [r[0] for r in cursor.fetchall()]
                    for i, enroll in enumerate(student_ids):
                        if i >= len(df):
                            break
                        val = df.iloc[i].get(value_col)
                        if pd.isna(val):
                            continue
                        try:
                            num_val = float(val)
                        except (TypeError, ValueError):
                            continue
                        cursor.execute(
                            f"UPDATE student_performance SET `{derived_col}` = %s WHERE enroll_no = %s",
                            (num_val, enroll),
                        )

            conn.commit()
            cursor.close()
        except Exception:
            if conn:
                conn.rollback()
                try:
                    conn.close()
                except Exception:
                    pass
            base_url = str(request.url_for("admin_page"))
            return RedirectResponse(
                url=f"{base_url}?add_feature_error=1&msg=Database+error",
                status_code=303,
            )
        finally:
            if conn and conn.is_connected():
                conn.close()

        with open(NEW_FEATURE_CSV_PATH, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["feature_name", "total_marks", "selected_feature_1", "selected_feature_2", "selected_feature_3"])
            w.writerow([feature_name.strip(), total_marks, selected[0], selected[1], selected[2]])

        # Run PCA to append derived feature column to dataset.csv (all 70 values)
        try:
            append_new_feature_using_pca()

            # On success, append the new feature name to feature_config.json optional_features
            try:
                if os.path.exists(FEATURE_CONFIG_PATH):
                    with open(FEATURE_CONFIG_PATH, "r") as cfg_f:
                        cfg = json.load(cfg_f)
                else:
                    cfg = {"optional_features": [], "features": []}

                optional = cfg.get("optional_features", [])
                features = cfg.get("features", [])
                name = feature_name.strip()

                if name and name not in optional:
                    optional.append(name)
                if name and name not in features:
                    features.append(name)

                cfg["optional_features"] = optional
                cfg["features"] = features

                with open(FEATURE_CONFIG_PATH, "w") as cfg_f:
                    json.dump(cfg, cfg_f, indent=4)
            except Exception:
                # If config update fails, still consider the feature add successful
                pass

        except ValueError as e:
            base_url = str(request.url_for("admin_page"))
            return RedirectResponse(
                url=f"{base_url}?add_feature_error=1&msg={quote(str(e), safe='')}",
                status_code=303,
            )

        base_url = str(request.url_for("admin_page"))
        return RedirectResponse(url=f"{base_url}?add_feature_success=1", status_code=303)

    except Exception:
        base_url = str(request.url_for("admin_page"))
        return RedirectResponse(
            url=f"{base_url}?add_feature_error=1&msg=Upload+or+parse+error",
            status_code=303,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


@app.get("/")
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/", status_code=303)


@app.post("/login")
def login(
    request: Request,
    role: str = Form(...),
    password: str = Form(...),
    enrolment: Optional[str] = Form(None),
    admin_id: Optional[str] = Form(None),
):
    if role == "admin":
        aid = (admin_id or "").strip()
        if not aid:
            return templates.TemplateResponse(
                "login.html",
                {"request": request, "error": "Admin ID is required"},
            )
        conn = mysql.connector.connect(**DB_CONFIG, database=DATABASE_NAME)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM admins WHERE admin_id=%s", (aid,))
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        if not row:
            return templates.TemplateResponse(
                "login.html",
                {"request": request, "error": "Admin ID not found"},
            )
        if row["password"] != password:
            return templates.TemplateResponse(
                "login.html",
                {"request": request, "error": "Incorrect password"},
            )
        request.session["is_admin"] = True
        return RedirectResponse(url="/admin", status_code=303)

    if role != "student":
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Invalid login role"},
        )

    request.session.pop("is_admin", None)

    enrolment = (enrolment or "").strip()

    # 🔹 Validate Enrolment Format
    if not re.match(r"^SOE\d{3}$", enrolment):
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Invalid Enrolment Format (SOE123)"
        })

    conn = mysql.connector.connect(**DB_CONFIG, database=DATABASE_NAME)
    cursor = conn.cursor(dictionary=True)

    cursor.execute(
        "SELECT * FROM student_performance WHERE enroll_no=%s",
        (enrolment,)
    )

    user = cursor.fetchone()
    cursor.close()
    conn.close()

    if not user:
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Enrolment Number Not Found"
        })

    if user["password"] != password:
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Incorrect Password"
        })

    total_lectures = user["sem6_total_lectures"]
    attended_lectures = user["sem6_attended_lectures"]

    # 🔹 Compute Attendance %
    attendance = round(
        (attended_lectures / total_lectures) * 100, 2
    ) if total_lectures else 0.0

    # 🔹 Compute Previous CGPA from Sem 1–5 (ensure plain floats, not Decimals)
    previous_cgpa = (
        float(user["sem1_sgpa"])
        + float(user["sem2_sgpa"])
        + float(user["sem3_sgpa"])
        + float(user["sem4_sgpa"])
        + float(user["sem5_sgpa"])
    ) / 5.0

    def _num(key, default=0):
        v = user.get(key, default)
        return float(v) if v is not None else default

    # 🔹 Map all compulsory + optional features (from DB or 0)
    feature_values = {
        "Total_Lectures": float(total_lectures),
        "Lectures_Attended": float(attended_lectures),
        "Attendance_Percentage": float(attendance),
        "Internal_Test_1": _num("internal_1"),
        "Internal_Test_2": _num("internal_2"),
        "Assignment_Score": _num("assignment_score"),
        "Previous_CGPA": float(previous_cgpa),
        "Lab_Marks": _num("lab_marks"),
        "Study_Hours": _num("study_hours"),
        "Lab_Score": _num("lab_score"),
        "Viva_Score": _num("viva_score"),
        "Project_Marks": _num("project_marks"),
        "Extra_Curricular": _num("extra_curricular"),
        "Voluntary_Score": _num("voluntary_score"),
    }

    # 🔹 Use the same feature order the model was trained with
    active_features = selected_feature_names or (COMPULSORY_FEATURES + OPTIONAL_FEATURES)

    # 🔹 Build feature vector in model order
    feature_vector = [feature_values[name] for name in active_features if name in feature_values]

    # 🔹 Predict CGPA using model.pkl with dynamic features
    prediction = model.predict([feature_vector])

    predicted_cgpa = round(float(prediction[0]), 2)

    predicted_cgpa = max(0, min(predicted_cgpa, 10))

    risk_score = calculate_risk(attendance, predicted_cgpa)
    classification = classify(predicted_cgpa)

    # 🔹 Lectures needed to reach 75% attendance (if below threshold)
    lectures_needed_for_75 = 0
    if attendance < 75 and total_lectures:
        required_fraction = 0.75
        # Solve (A + x) / (L + x) >= 0.75 for x
        x = ((required_fraction * total_lectures) - attended_lectures) / (1 - required_fraction)
        lectures_needed_for_75 = max(0, math.ceil(x))

    # 🔹 Personalized suggestion text
    if attendance < 75:
        suggestion = (
            "Your attendance is below 75%. Prioritize attending upcoming lectures and avoid unnecessary absences "
            "to avoid academic penalties."
        )
    elif classification == "High Performer":
        suggestion = (
            "You are performing very well. Maintain your consistency and consider taking on advanced projects or "
            "competitive exams."
        )
    elif classification == "Average Performer":
        suggestion = (
            "You are on a stable track. Focus on strengthening weak subjects, improving internal marks, and "
            "submitting high‑quality assignments."
        )
    else:
        suggestion = (
            "Focus on core concepts, attend doubt‑clearing sessions, and create a structured weekly study plan. "
            "Improving internal scores and assignments will boost your CGPA."
        )

    # 🔹 Build semester-wise data for charts (plain floats for JSON)
    semesters = [
        {
            "name": "Sem 1",
            "attendance": float(user["sem1_attendance"]),
            "cgpa": float(user["sem1_sgpa"]),
        },
        {
            "name": "Sem 2",
            "attendance": float(user["sem2_attendance"]),
            "cgpa": float(user["sem2_sgpa"]),
        },
        {
            "name": "Sem 3",
            "attendance": float(user["sem3_attendance"]),
            "cgpa": float(user["sem3_sgpa"]),
        },
        {
            "name": "Sem 4",
            "attendance": float(user["sem4_attendance"]),
            "cgpa": float(user["sem4_sgpa"]),
        },
        {
            "name": "Sem 5",
            "attendance": float(user["sem5_attendance"]),
            "cgpa": float(user["sem5_sgpa"]),
        },
        {
            "name": "Sem 6",
            "attendance": float(attendance),
            "cgpa": float(predicted_cgpa),
        },
    ]

    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "name": user["name"],
        "enrolment": enrolment,
        "attendance": attendance,
        "total_classes": total_lectures,
        "attended_classes": attended_lectures,
        "predicted_cgpa": predicted_cgpa,
        "risk_score": risk_score,
        "classification": classification,
        "lectures_needed_for_75": lectures_needed_for_75,
        "suggestion": suggestion,
        "semesters": semesters,
    })