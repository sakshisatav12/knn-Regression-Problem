import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Load once at startup. Only unpickle files you trust.
with open(Path(__file__).parent / "knnregression.pkl", "rb") as f:
    model = pickle.load(f)

# name: (label, min, max, step, default), with ranges taken from the training data
FIELDS = {
    "Square_Footage": ("Square footage", 503, 4999, 1, 2000),
    "Num_Bedrooms": ("Bedrooms", 1, 5, 1, 3),
    "Num_Bathrooms": ("Bathrooms", 1, 3, 1, 2),
    "Year_Built": ("Year built", 1950, 2022, 1, 2000),
    "Lot_Size": ("Lot size", 0.5, 5, "any", 2.5),
    "Garage_Size": ("Garage size (cars)", 0, 2, 1, 1),
    "Neighborhood_Quality": ("Neighborhood quality (1 to 10)", 1, 10, 1, 6),
}


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House price estimator</title>
  <style>
:root { color-scheme: light dark; --bg:#e9eef0; --card:#fff; --ink:#17303a; --line:#a9bcc4; --accent:#0f6b6e; --on:#fff; --err:#a32626; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f1c22; --card:#172a32; --ink:#e4eef0; --line:#3d5964; --accent:#6fc9c4; --on:#0f1c22; --err:#ff9d94; } }
* { box-sizing: border-box; }
body { margin:0; padding:2rem 1rem; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, sans-serif; }
main { max-width:44rem; margin:auto; background:var(--card); border-top:6px solid var(--accent); padding:2rem; }
h1 { margin:0; font:700 2rem/1.2 Georgia, serif; }
form { display:grid; grid-template-columns:repeat(auto-fit, minmax(15rem, 1fr)); gap:1rem; margin-top:1.5rem; }
label { display:flex; flex-direction:column; justify-content:flex-end; gap:.3rem; }
input { padding:.65rem; font:inherit; color:inherit; background:transparent; border:1px solid var(--line); border-radius:4px; }
button { grid-column:1 / -1; padding:.8rem; font:inherit; font-weight:600; color:var(--on); background:var(--accent); border:0; border-radius:4px; cursor:pointer; }
input:focus-visible, button:focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
section { margin-top:1.5rem; border-top:1px solid var(--line); text-align:center; }
section strong { font:700 2.75rem Georgia, serif; }
.error { color:var(--err); }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>House price estimator</h1>
      <p>Enter the home’s details to get an estimate from similar homes.</p>
    </header>

    <form method="post">
      {% for name, f in fields.items() %}
      <label>
        <span>{{ f[0] }}</span>
        <input type="number" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}"
               step="{{ f[3] }}" value="{{ values[name] }}" required>
      </label>
      {% endfor %}
      <button type="submit">Estimate price</button>
    </form>

    <section aria-live="polite">
      {% if error %}
        <p class="error">{{ error }}</p>
      {% elif price %}
        <p>Estimated price</p>
        <strong>{{ price }}</strong>
      {% else %}
        <p>Your estimate will appear here.</p>
      {% endif %}
    </section>
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    values = {name: spec[4] for name, spec in FIELDS.items()}
    price = error = None

    if request.method == "POST":
        try:
            for name, (label, low, high, step, _) in FIELDS.items():
                values[name] = request.form.get(name, "")
                number = float(values[name])
                if not math.isfinite(number) or not low <= number <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                if step == 1 and not number.is_integer():
                    raise ValueError(f"{label} must be a whole number.")
                values[name] = int(number) if step == 1 else number
            row = pd.DataFrame([values], columns=model.feature_names_in_)
            price = f"{model.predict(row)[0]:,.0f}"
        except ValueError as exc:
            error = str(exc)
            if "could not convert" in error:
                error = "Enter a number in every field."

    return render_template_string(
        PAGE, fields=FIELDS, values=values, price=price, error=error
    )


if __name__ == "__main__":
    app.run(debug=False)
