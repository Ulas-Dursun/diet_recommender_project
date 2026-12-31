import gradio as gr
import joblib, pandas as pd, warnings
from sklearn.metrics import accuracy_score, confusion_matrix
from src.feature_engineering import add_feats
from src.data_preprocessing import load_raw, split
from src.config import MODEL_PATH
from src.train import main as train_model
warnings.filterwarnings("ignore", category=FutureWarning)

# ── model load / train ─────────────────────────────────────
try:
    saved = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(">> Model file missing – training now …")
    train_model()
    saved = joblib.load(MODEL_PATH)

model, class_map = saved["model"], saved["map"]

# ── accuracy + confusion matrix (console) ─────────────────
df = add_feats(load_raw())
_, X_test, _, y_test = split(df, test=0.20)
y_pred = [class_map[c] for c in model.predict(X_test)]
acc    = accuracy_score(y_test, y_pred)

print(f"Model test accuracy : {acc:.4f}")
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", pd.DataFrame(
        cm,
        index=[f"T_{l}" for l in class_map.values()],
        columns=[f"P_{l}" for l in class_map.values()]
).to_string())

acc_banner = f"**Model test accuracy : {acc:.4f}**"

# ── recipe library (Breakfast / Lunch / Dinner) ───────────
RECIPES = {
    "Balanced": {
        "Breakfast": "Oatmeal with berries & Greek yogurt",
        "Lunch": "Grilled chicken + quinoa & mixed-greens salad",
        "Dinner": "Mediterranean veggie bowl with hummus & whole-grain pita"
    },
    "Low_Carb": {
        "Breakfast": "Cheese & spinach omelette, avocado slices",
        "Lunch": "Zucchini-noodle turkey Bolognese",
        "Dinner": "Salmon fillet with roasted broccoli & almond slivers"
    },
    "Low_Sodium": {
        "Breakfast": "Unsalted peanut-butter banana overnight oats",
        "Lunch": "No-salt lentil & vegetable soup",
        "Dinner": "Herb-roasted chicken, steamed sweet-potato mash"
    }
}

# ── field names ───────────────────────────────────────────
FIELD_NAMES = [
    "Age","Gender","Weight_kg","Height_cm","Disease_Type","Severity",
    "Cholesterol_mg/dL","Blood_Pressure_mmHg","Glucose_mg/dL",
    "Physical_Activity_Level","Weekly_Exercise_Hours",
    "Dietary_Restrictions","Allergies","Preferred_Cuisine",
    "Daily_Caloric_Intake","Adherence_to_Diet_Plan"
]

# ── dietary & allergy safety filtering ────────────────────
ALLERGEN_KEYWORDS = {
    "Dairy": ("cheese", "yogurt", "milk", "butter", "cream"),
    "Eggs": ("omelette", "egg"),
    "Fish": ("salmon", "tuna", "fish"),
    "Gluten": ("oatmeal", "oats", "pita", "whole-grain", "bread", "pasta"),
    "Peanuts": ("peanut",),
    "Shellfish": ("shrimp", "prawn", "crab", "lobster", "shellfish"),
    "Soy": ("soy", "tofu", "edamame"),
    "Tree_Nuts": ("almond", "walnut", "cashew", "hazelnut", "pistachio", "pecan"),
}

RESTRICTION_KEYWORDS = {
    "Vegetarian": ("chicken", "turkey", "beef", "lamb", "salmon", "tuna", "fish", "shrimp"),
    "Vegan": ("chicken", "turkey", "beef", "lamb", "salmon", "tuna", "fish", "shrimp", "cheese", "yogurt", "milk", "butter", "omelette", "egg"),
    "Gluten_Free": ALLERGEN_KEYWORDS["Gluten"],
}


def filter_safe_recipes(recipes: dict, dietary_restriction: str, allergies: list[str] | str) -> dict:
    """Exclude meal suggestions that conflict with user allergies or dietary restrictions."""
    if isinstance(allergies, str):
        selected_allergies = [a.strip() for a in allergies.split(",") if a.strip() and a.strip() != "None"]
    else:
        selected_allergies = [a for a in (allergies or []) if a and a != "None"]

    blocked = set()
    for allergen in selected_allergies:
        blocked.update(ALLERGEN_KEYWORDS.get(allergen, ()))
    if dietary_restriction in RESTRICTION_KEYWORDS:
        blocked.update(RESTRICTION_KEYWORDS[dietary_restriction])

    safe = {}
    for meal, desc in recipes.items():
        low = desc.lower()
        if any(kw in low for kw in blocked):
            safe[meal] = "No safe preset recipe matched your restrictions/allergies — substitute with a compliant meal."
        else:
            safe[meal] = desc
    return safe


# ── predict (returns diet + nicely formatted recipes) ─────
def predict(*vals):
    inp = dict(zip(FIELD_NAMES, vals))
    selected_allergies = inp["Allergies"] if isinstance(inp["Allergies"], list) else []
    if isinstance(inp["Allergies"], list):
        inp["Allergies"] = ",".join(sorted(inp["Allergies"])) or "None"

    diet = class_map[model.predict(add_feats(pd.DataFrame([inp])))[0]]
    r = filter_safe_recipes(RECIPES[diet], inp.get("Dietary_Restrictions", "None"), selected_allergies)
    recipe_md = (
        f"### Breakfast\n- {r['Breakfast']}\n\n"
        f"### Lunch\n- {r['Lunch']}\n\n"
        f"### Dinner\n- {r['Dinner']}"
    )
    return diet, recipe_md

# ── UI components ─────────────────────────────────────────
inputs = [
    gr.Slider(18, 90, label="Age"),
    gr.Dropdown(["Male","Female"], label="Gender"),
    gr.Number(label="Weight (kg)"),
    gr.Number(label="Height (cm)"),
    gr.Dropdown(["None","Diabetes","Hypertension","Cardiac"], label="Disease Type"),
    gr.Dropdown(["Low","Moderate","High"], label="Severity"),
    gr.Number(label="Cholesterol (mg/dL)"),
    gr.Number(label="Blood Pressure (mmHg)"),
    gr.Number(label="Glucose (mg/dL)"),
    gr.Dropdown(["Low","Medium","High"], label="Physical Activity Level"),
    gr.Number(label="Weekly Exercise Hours"),
    gr.Dropdown(["None","Vegetarian","Vegan","Gluten_Free"], label="Dietary Restrictions"),
    gr.CheckboxGroup(
        ["Dairy","Eggs","Fish","Gluten","Peanuts","Shellfish","Soy","Tree_Nuts"],
        label="Allergies (select all that apply)"
    ),
    gr.Dropdown(["Turkish","Asian","Mediterranean","Other"], label="Preferred Cuisine"),
    gr.Number(label="Daily Caloric Intake"),
    gr.Slider(1, 10, label="Adherence to Diet Plan")
]

outputs = [
    gr.Textbox(label="Recommended Diet Plan"),
    gr.Markdown(label="Suggested Recipes")
]

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=outputs,
    title="Personalized Diet Recommender",
    description=acc_banner
)

if __name__ == "__main__":
    demo.launch()
