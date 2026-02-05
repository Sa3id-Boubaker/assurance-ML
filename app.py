from datetime import datetime

from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    request,
    flash,
    jsonify,
)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    logout_user,
    login_required,
    current_user,
)
from werkzeug.security import generate_password_hash, check_password_hash
import os
import joblib
import pandas as pd


app = Flask(__name__)
# ---------------------- ML MODEL ----------------------
MODEL_PATH = os.path.join("models", "catboost_raw_pipeline.pkl")
try:
    ml_model = joblib.load(MODEL_PATH)
    print("CatBoost RAW pipeline loaded from:", MODEL_PATH)

except Exception as e:
    print(f"Warning: Could not load CatBoost model: {e}")

    ml_model = None


# ---------------------- CONFIG ----------------------
app.config["SECRET_KEY"] = "change-me-amine-healthml"  # tu peux changer la valeur
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///healthml.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"


# ---------------------- MODELS ----------------------
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default="client")  # "client" ou "admin"
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

class Profile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)

    age = db.Column(db.Integer)
    sex = db.Column(db.String(10))
    bmi = db.Column(db.Float)
    smoker = db.Column(db.Boolean)
    children = db.Column(db.Integer)
    region = db.Column(db.String(50))

    # Relation Python vers User
    user = db.relationship("User", backref=db.backref("profile", uselist=False))
class Simulation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    age = db.Column(db.Integer)
    sex = db.Column(db.String(10))
    bmi = db.Column(db.Float)
    smoker = db.Column(db.Boolean)
    children = db.Column(db.Integer)
    region = db.Column(db.String(50))

    predicted_charges = db.Column(db.Float)

    user = db.relationship("User", backref=db.backref("simulations", lazy=True))

class Plan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    base_price = db.Column(db.Float)
    coverage_level = db.Column(db.String(20))   # basic / standard / premium
    target_risk_level = db.Column(db.String(20))  # low / medium / high
    is_active = db.Column(db.Boolean, default=True)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ---------------------- ML DUMMY PREDICTOR ----------------------
REGION_FACTORS = {
    "southeast": 400,
    "southwest": 300,
    "northwest": 250,
    "northeast": 350,
}

def mock_predict_charges(age: int, bmi: float, smoker: bool, children: int, region: str) -> float:
    """
    Petit modèle factice pour ton projet de matière.
    Plus tard, on remplacera ça par ton vrai modèle ML.
    """
    base = 2000
    prediction = base + age * 25 + bmi * 50 + children * 200 + REGION_FACTORS.get(region, 300)
    if smoker:
        prediction += 4000
    return round(prediction, 2)


# ---------------------- ROUTES PUBLIQUES ----------------------
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        # déjà connecté → redirection
        if current_user.role == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("client_dashboard"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")
        confirm = request.form.get("confirm")

        if not email or not password:
            flash("Veuillez remplir tous les champs.", "danger")
        elif password != confirm:
            flash("Les mots de passe ne correspondent pas.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("Cet email est déjà utilisé.", "danger")
        else:
            user = User(email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash("Compte créé, vous pouvez vous connecter.", "success")
            return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        if current_user.role == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("client_dashboard"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            flash("Connexion réussie.", "success")
            next_page = request.args.get("next")
            return redirect(next_page or (url_for("admin_dashboard") if user.role == "admin" else url_for("client_dashboard")))
        else:
            flash("Email ou mot de passe incorrect.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Vous avez été déconnecté.", "info")
    return redirect(url_for("home"))


# ---------------------- ESPACE CLIENT ----------------------
@app.route("/client/dashboard")
@login_required
def client_dashboard():
    if current_user.role != "client":
        return redirect(url_for("admin_dashboard"))
    return render_template("client/dashboard.html")

@app.route("/client/profile", methods=["GET", "POST"])
@login_required
def client_profile():
    if current_user.role != "client":
        return redirect(url_for("admin_dashboard"))

    profile = current_user.profile  # peut être None au début

    if request.method == "POST":
        age = request.form.get("age")
        sex = request.form.get("sex")
        bmi = request.form.get("bmi")
        smoker = request.form.get("smoker")
        children = request.form.get("children")
        region = request.form.get("region")

        if profile is None:
            profile = Profile(
                user_id=current_user.id,
                age=int(age) if age else None,
                sex=sex,
                bmi=float(bmi) if bmi else None,
                smoker=(smoker == "yes"),
                children=int(children) if children else None,
                region=region,
            )
            db.session.add(profile)
        else:
            profile.age = int(age) if age else None
            profile.sex = sex
            profile.bmi = float(bmi) if bmi else None
            profile.smoker = (smoker == "yes")
            profile.children = int(children) if children else None
            profile.region = region

        db.session.commit()
        flash("Profil santé mis à jour avec succès.", "success")
        return redirect(url_for("client_profile"))

    return render_template("client/profile.html", profile=profile)

@app.route("/client/simulate", methods=["GET", "POST"])
@login_required
def client_simulate():
    if current_user.role != "client":
        return redirect(url_for("admin_dashboard"))

    prediction = None
    form_data = {}

    if request.method == "POST":
        age = int(request.form["age"])
        sex = request.form["sex"]
        bmi = float(request.form["bmi"])
        smoker = request.form["smoker"]      # "yes" / "no"
        children = int(request.form["children"])
        region = request.form["region"]

        form_data = {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "smoker": smoker,
            "children": children,
            "region": region,
        }

        # 🔥 Appel direct au modèle ML
        df = pd.DataFrame([form_data])
        if ml_model:
            prediction = float(ml_model.predict(df)[0])
        else:
            # Fallback to mock model if real model not loaded
            prediction = mock_predict_charges(age, bmi, (smoker == "yes"), children, region)


        # (optionnel) sauvegarder en base dans Simulation
        sim = Simulation(
            user_id=current_user.id,
            age=age,
            sex=sex,
            bmi=bmi,
            smoker=(smoker == "yes"),
            children=children,
            region=region,
            predicted_charges=prediction,
        )
        db.session.add(sim)
        db.session.commit()

    return render_template(
        "client/simulate.html",
        prediction=prediction,
        form_data=form_data,
    )



@app.route("/client/simulations")
@login_required
def client_simulations():
    if current_user.role != "client":
        return redirect(url_for("admin_dashboard"))

    sims = (
        Simulation.query
        .filter_by(user_id=current_user.id)
        .order_by(Simulation.created_at.desc())
        .all()
    )
    return render_template("client/simulations.html", simulations=sims)


# ---------------------- ESPACE ADMIN ----------------------
@app.route("/admin/dashboard")
@login_required
def admin_dashboard():
    if current_user.role != "admin":
        return redirect(url_for("client_dashboard"))

    users_count = User.query.count()
    clients_count = User.query.filter_by(role="client").count()
    admins_count = User.query.filter_by(role="admin").count()
    profiles_count = Profile.query.count()
    sims_count = Simulation.query.count()
    plans_count = Plan.query.count()

    return render_template(
        "admin/dashboard.html",
        users_count=users_count,
        clients_count=clients_count,
        admins_count=admins_count,
        profiles_count=profiles_count,
        sims_count=sims_count,
        plans_count=plans_count,
    )
def admin_required():
    if not current_user.is_authenticated or current_user.role != "admin":
        return False
    return True


@app.route("/admin/plans")
@login_required
def admin_plans_list():
    if not admin_required():
        return redirect(url_for("client_dashboard"))
    plans = Plan.query.order_by(Plan.is_active.desc(), Plan.name).all()
    return render_template("admin/plans_list.html", plans=plans)


@app.route("/admin/plans/new", methods=["GET", "POST"])
@login_required
def admin_plan_create():
    if not admin_required():
        return redirect(url_for("client_dashboard"))

    if request.method == "POST":
        name = request.form.get("name")
        description = request.form.get("description")
        base_price = request.form.get("base_price")
        coverage_level = request.form.get("coverage_level")
        target_risk_level = request.form.get("target_risk_level")
        is_active = request.form.get("is_active") == "on"

        if not name:
            flash("Le nom du plan est obligatoire.", "danger")
        else:
            plan = Plan(
                name=name,
                description=description,
                base_price=float(base_price) if base_price else None,
                coverage_level=coverage_level,
                target_risk_level=target_risk_level,
                is_active=is_active,
            )
            db.session.add(plan)
            db.session.commit()
            flash("Plan créé avec succès.", "success")
            return redirect(url_for("admin_plans_list"))

    return render_template("admin/plan_form.html", plan=None)


@app.route("/admin/plans/<int:plan_id>/edit", methods=["GET", "POST"])
@login_required
def admin_plan_edit(plan_id):
    if not admin_required():
        return redirect(url_for("client_dashboard"))

    plan = Plan.query.get_or_404(plan_id)

    if request.method == "POST":
        plan.name = request.form.get("name")
        plan.description = request.form.get("description")
        base_price = request.form.get("base_price")
        plan.base_price = float(base_price) if base_price else None
        plan.coverage_level = request.form.get("coverage_level")
        plan.target_risk_level = request.form.get("target_risk_level")
        plan.is_active = request.form.get("is_active") == "on"

        if not plan.name:
            flash("Le nom du plan est obligatoire.", "danger")
        else:
            db.session.commit()
            flash("Plan mis à jour avec succès.", "success")
            return redirect(url_for("admin_plans_list"))

    return render_template("admin/plan_form.html", plan=plan)


@app.route("/admin/plans/<int:plan_id>/delete", methods=["POST"])
@login_required
def admin_plan_delete(plan_id):
    if not admin_required():
        return redirect(url_for("client_dashboard"))

    plan = Plan.query.get_or_404(plan_id)
    db.session.delete(plan)
    db.session.commit()
    flash("Plan supprimé.", "info")
    return redirect(url_for("admin_plans_list"))

# ---------------------- API ML ----------------------
@app.route("/api/predict/charges", methods=["POST"])
def api_predict_charges():
    data = request.get_json(silent=True)

    if data is None:
        return jsonify({"success": False, "error": "Request body must be JSON"}), 400

    required_fields = ["age", "sex", "bmi", "smoker", "children", "region"]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({
            "success": False,
            "error": f"Missing fields: {', '.join(missing)}"
        }), 400

    df = pd.DataFrame([{
        "age": data["age"],
        "sex": data["sex"],
        "bmi": data["bmi"],
        "smoker": data["smoker"],
        "children": data["children"],
        "region": data["region"],
    }])

    try:
        if ml_model:
            prediction = float(ml_model.predict(df)[0])
        else:
            # Fallback to mock model
            smoker_bool = (data["smoker"] == "yes") if isinstance(data["smoker"], str) else bool(data["smoker"])
            prediction = mock_predict_charges(data["age"], data["bmi"], smoker_bool, data["children"], data["region"])

    except Exception as e:
        return jsonify({"success": False, "error": f"Model error: {e}"}), 500

    return jsonify({
        "success": True,
        "model": "catboost_raw_pipeline",
        "input": data,
        "prediction": {
            "charges": prediction,
            "currency": "USD"
        }
    }), 200


# ---------------------- MAIN ----------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()  # crée la base et la table User si pas présentes
    app.run(debug=True)
